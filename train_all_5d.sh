#!/usr/bin/env bash
# From the cluster login node (never submit two copies concurrently).
set -Eeuo pipefail

CODE_ROOT="${CODE_ROOT:-/home/aosipova/Ocean_Components}"
DATA_ROOT="${DATA_ROOT:-/home/aosipova/OceanFull}"
cd "$CODE_ROOT"
FEATURE_SET=flux
TARGET_MODE="${TARGET_MODE:-raw}"
CALENDAR_FEATURES="${CALENDAR_FEATURES:-1}"
LOSS_WEIGHTING="${LOSS_WEIGHTING:-normalized}"
SAMPLES_PER_DAY=24
PERIOD=1979-2027
HISTORY=$((14 * SAMPLES_PER_DAY))
HORIZON=$((5 * SAMPLES_PER_DAY))
TRAIN_STRIDE=6
EVAL_STRIDE=24
VAL_DAYS=730
TEST_DAYS=365
CLIMATOLOGY_RADIUS=15
SEED=42
EPOCHS=50
TRAIN_BATCH_SIZE=128
TEST_BATCH_SIZE=128
LEARNING_RATE=0.0003
PATIENCE=10

# An optional first argument selects the new matched data/decoder experiment.
# No argument (or a model name) retains the original raw_calendar workflow.
SEASONAL_MODE=none
case "${1:-}" in
    climatology|sar|control) SEASONAL_MODE="$1"; shift ;;
esac
SEASONAL_WARMUP_YEARS=5


# Models are submitted in groups of up to three; one train job + one
# dependent evaluation job per model (val and test inside the SAME job).
MODELS=(
    mlp
    tcn
    nbeats
)
# Next: MODELS=(nhits patchtst dlinear)
# Last: MODELS=(tide)
# Or pass model names as arguments; then no edit to this file is required.

suffix=""
case "$LOSS_WEIGHTING" in
    normalized) ;;
    physical) suffix="_physical_loss" ;;
    *) echo "Invalid LOSS_WEIGHTING=$LOSS_WEIGHTING" >&2; exit 1 ;;
esac
if [[ "$SEASONAL_MODE" != none ]]; then
    [[ "$TARGET_MODE" == raw && "$CALENDAR_FEATURES" == 1 ]] || {
        echo "Seasonal inputs require raw targets and calendar features." >&2; exit 1;
    }
    suffix="_seasonal_features$suffix"
fi
BUNDLE_DIR="${BUNDLE_DIR:-$DATA_ROOT/Forecast/experiments/hourly_h336_o120_seed42$suffix}"
LOG_DIR="$BUNDLE_DIR/logs"
DATASET_DIR="$DATA_ROOT/DATA/Forecast_1d/atlantic15_native_${PERIOD}_hourly"
COMMON=(
    --dataset-dir "$DATASET_DIR"
    --feature-set "$FEATURE_SET"
    --target-mode "$TARGET_MODE"
    --samples-per-day "$SAMPLES_PER_DAY"
    --period "$PERIOD"
    --in-len "$HISTORY"
    --out-len "$HORIZON"
    --train-stride "$TRAIN_STRIDE"
    --eval-stride "$EVAL_STRIDE"
    --val-days "$VAL_DAYS"
    --test-days "$TEST_DAYS"
    --climatology-radius "$CLIMATOLOGY_RADIUS"
    --seed "$SEED"
    --experiment-dir "$BUNDLE_DIR"
)
if [[ "$SEASONAL_MODE" != none ]]; then
    COMMON+=(--future-seasonal "$SEASONAL_MODE" --seasonal-warmup-years "$SEASONAL_WARMUP_YEARS")
fi
case "$CALENDAR_FEATURES" in
    1) COMMON+=(--calendar-features) ;;
    0) ;;
    *) echo "CALENDAR_FEATURES must be 0 or 1" >&2; exit 1 ;;
esac
[[ "$TARGET_MODE" == raw || "$TARGET_MODE" == anomaly ]] || { echo "Invalid TARGET_MODE" >&2; exit 1; }

action="${1:-submit}"
if [[ "$action" == archive || "$action" == archive-metrics ]]; then
    [[ -s "$BUNDLE_DIR/summary.csv" && -s "$BUNDLE_DIR/summary_by_channel_day.csv" ]] || {
        echo "Run summary after all evaluations finish first." >&2; exit 1;
    }
    # Keep uploaded results together, leaving large trained checkpoints on cluster.
    items=(experiment_config.json bundle_manifest.json summary.csv summary.json summary_by_channel_day.csv evaluations)
    for audit in data_audit.json data_audit_climatology.json data_audit_sar.json data_audit_control.json; do
        [[ ! -f "$BUNDLE_DIR/$audit" ]] || items+=("$audit")
    done
    dest="${BUNDLE_DIR}_evaluations.tar.gz"
    options=()
    if [[ "$action" == archive-metrics ]]; then
        options+=(--exclude=predictions.npz)
        dest="${BUNDLE_DIR}_metrics.tar.gz"
    fi
    tar -czf "$dest.tmp" "${options[@]}" -C "$BUNDLE_DIR" "${items[@]}"
    mv "$dest.tmp" "$dest"
    echo "Archive: $dest"
    exit 0
fi

if [[ "$action" == dry-run ]]; then
    shift
    (($# == 0)) || MODELS=("$@")
    printf 'Bundle: %s\nFuture seasonal: %s\nModels: %s\n' "$BUNDLE_DIR" "$SEASONAL_MODE" "${MODELS[*]}"
    printf 'Common arguments: '; printf '%q ' "${COMMON[@]}"; printf '\n'
    printf 'Train: epochs=%s batch_size=%s lr=%s patience=%s loss=%s\n' "$EPOCHS" "$TRAIN_BATCH_SIZE" "$LEARNING_RATE" "$PATIENCE" "$LOSS_WEIGHTING"
    printf 'Evaluation: --split both, batch_size=%s\n' "$TEST_BATCH_SIZE"
    exit 0
fi

for cmd in sbatch squeue flock; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd. Run on cluster login node." >&2; exit 1; }
done
mkdir -p "$LOG_DIR"
# One submitting process per user on the shared home filesystem.
exec 9>"$HOME/.ocean_forecast_submit.lock"
flock -n 9 || { echo "Another launcher is submitting jobs." >&2; exit 1; }

queue_states() {
    squeue -h -r -u "$(id -un)" -o '%T'
}
active="$(queue_states)"
if [[ -n "$active" ]]; then
    echo "Wait for ALL your previous jobs (including dependent evaluations) to finish. Current states:" >&2
    printf '%s\n' "$active" >&2
    exit 1
fi

# During congestion a training job can remain pending. Do not put a fourth
# pending job into Slurm even if it has an afterok dependency.
wait_pending_slot() {
    local states pending
    while true; do
        states="$(queue_states)"
        pending=$(awk '$1 == "PENDING" {n++} END {print n+0}' <<< "$states")
        if ((pending < 3)); then return; fi
        echo "3 jobs pending; waiting for a slot before submitting the next job..." >&2
        sleep 30
    done
}

if [[ "$action" == preflight ]]; then
    sbatch --output="$LOG_DIR/%x_%j.out" --error="$LOG_DIR/%x_%j.err" \
        Forecast_1d/jobs/train_features.sbatch "${COMMON[@]}" --model tcn --preflight
    exit 0
fi
if [[ "$action" == summary ]]; then
    sbatch --output="$LOG_DIR/%x_%j.out" --error="$LOG_DIR/%x_%j.err" \
        Forecast_1d/jobs/test_features.sbatch --experiment-dir "$BUNDLE_DIR" --summarize
    exit 0
fi
if [[ "$action" == submit && $# -gt 0 ]]; then shift; fi
(($# == 0)) || MODELS=("$@")
if (( ${#MODELS[@]} < 1 || ${#MODELS[@]} > 3 )); then
    echo "Select 1–3 models." >&2; exit 1
fi
declare -A seen=()
for model in "${MODELS[@]}"; do
    case "$model" in
        mlp|tcn|nbeats|nhits|patchtst|dlinear|tide) ;;
        *) echo "Unknown model: $model" >&2; exit 1 ;;
    esac
    [[ ! -v "seen[$model]" ]] || { echo "Duplicate model: $model" >&2; exit 1; }
    seen["$model"]=1
done

printf 'Bundle: %s\nHistory: %s hours; forecast: %s hours\nVariant: %s; calendar: %s; future seasonal: %s\n' "$BUNDLE_DIR" "$HISTORY" "$HORIZON" "$TARGET_MODE" "$CALENDAR_FEATURES" "$SEASONAL_MODE"
for model in "${MODELS[@]}"; do
    wait_pending_slot
    train_jobid=$(sbatch --parsable --output="$LOG_DIR/%x_%j.out" --error="$LOG_DIR/%x_%j.err" \
        Forecast_1d/jobs/train_features.sbatch "${COMMON[@]}" --model "$model" \
        --device cuda --amp --epochs "$EPOCHS" --batch-size "$TRAIN_BATCH_SIZE" \
        --learning-rate "$LEARNING_RATE" --patience "$PATIENCE" --loss-weighting "$LOSS_WEIGHTING")
    train_jobid="${train_jobid%%;*}"
    [[ "$train_jobid" =~ ^[0-9]+$ ]] || { echo "Invalid training job ID: $train_jobid" >&2; exit 1; }
    printf 'Training: %s job=%s\n' "$model" "$train_jobid"
    wait_pending_slot
    test_jobid=$(sbatch --parsable --dependency="afterok:$train_jobid" --kill-on-invalid-dep=yes \
        --output="$LOG_DIR/%x_%j.out" --error="$LOG_DIR/%x_%j.err" \
        Forecast_1d/jobs/test_features.sbatch "${COMMON[@]}" --model "$model" \
        --device cuda --amp --batch-size "$TEST_BATCH_SIZE" --split both)
    printf 'Validation+test: %s job=%s afterok=%s\n' "$model" "${test_jobid%%;*}" "$train_jobid"
done
echo "Wait for ALL jobs to finish before starting the next batch."
