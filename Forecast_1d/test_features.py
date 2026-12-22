"""Evaluate multivariate-history point forecasts on unchanged original calendar splits.

Only targets sensible/latent enter future scoring; future ERA5 data never enter
model inputs. Also evaluates persistence and train-only Seasonal AR(1) on EXACTLY
identical origins/targets (same sample mask) for meaningful forecast skill.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from .experiment import select_points
from .feature_experiment import (FEATURE_SETS, MODEL_NAMES, TARGET_MODES,
                                  FeatureExperiment, PointTransform, base_folder,
                                  experiment_variant, prepare_experiment_bundle,
                                  CALENDAR_FEATURE_NAMES, save_json, torch_device,
                                  add_window_arguments, resolve_window_lengths,
                                  add_seasonal_feature_arguments, validate_seasonal_args,
                                  seasonal_metadata, seasonal_bundle_config, future_input_provider)
from .metrics import score_predictions
from Forecast_1d.models.baselines import fit_seasonal, forecast_seasonal


def build_parser():
    """Construct the command-line argument parser."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODEL_NAMES, default="gru")
    p.add_argument("--split", choices=("val", "test", "both"), default="val")
    p.add_argument("--points", nargs="+", default=None)
    p.add_argument("--feature-set", choices=FEATURE_SETS, default="all")
    p.add_argument("--target-mode", choices=TARGET_MODES, default="anomaly")
    p.add_argument("--features-dir", type=Path, default=None)
    p.add_argument("--dataset-dir", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples-per-day", type=int, choices=(1, 24), default=1)
    p.add_argument("--period", default="1979-2026")
    p.add_argument("--train-stride", type=int, default=1)
    p.add_argument("--eval-stride", type=int, default=1)
    add_window_arguments(p)
    add_seasonal_feature_arguments(p)
    p.add_argument("--val-days", type=int, default=730)
    p.add_argument("--test-days", type=int, default=365)
    p.add_argument("--climatology-radius", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--calendar-features", action="store_true")
    p.add_argument("--experiment-dir", type=Path, default=None,
                   help="Shared output directory containing every experiment variant/model")
    p.add_argument("--summarize", action="store_true",
                   help="Build summary.csv and summary.json from all metrics in --experiment-dir")
    p.add_argument("--overwrite", action="store_true")
    return p


def _load_forecast(exp, args, point_id, origins, model_folder, device):
    """Load and evaluate one point checkpoint, with optional known-future calendar."""
    import torch
    from .models.neural import build_model

    point_idx = exp.point_ids.index(point_id)
    folder = model_folder / point_id
    path = folder / "best.pt"
    meta_file = folder / "train_metadata.json"
    if not path.is_file() or not meta_file.is_file():
        raise FileNotFoundError(f"Missing best.pt or train_metadata.json in {folder}; train it first")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if meta.get("format_version") not in (1, 2):
        raise ValueError(f"Unsupported checkpoint format in {meta_file}")
    tr = PointTransform(
        exp, point_idx, args.feature_set, args.target_mode,
        args.climatology_radius, use_calendar_features=args.calendar_features,
    )
    expected = {
        "model": args.model, "point_id": point_id,
        "feature_set": args.feature_set, "target_mode": args.target_mode,
        "features_sha256": exp.hash, "input_length": args.in_len,
        "horizon": args.out_len, "train_end": exp.split.train_end,
        "val_start": exp.split.val_start, "val_end": exp.split.val_end,
        "test_start": exp.split.test_start, "test_end": exp.split.test_end,
        "val_days": args.val_days, "test_days": args.test_days,
        "point_order": list(exp.point_ids),
        "feature_names": list(exp.selected_names(args.feature_set)),
        "n_input_channels": len(tr.input_feature_names),
    }
    if bool(meta.get("calendar_features", False)) != bool(args.calendar_features):
        raise ValueError(
            f"Checkpoint calendar_features={meta.get('calendar_features', False)!r}, "
            f"but evaluation requested {args.calendar_features!r}"
        )
    if args.calendar_features and meta.get("calendar_feature_names") != list(CALENDAR_FEATURE_NAMES):
        raise ValueError("Checkpoint calendar feature definition differs from current code")
    if exp.samples_per_day == 24:
        expected.update(samples_per_day=24, train_stride=exp.split.train_stride,
                        eval_stride=exp.split.eval_stride)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Checkpoint mismatch {folder}: {key}={meta.get(key)!r}, expected {value!r}")
    if meta.get("optimizer", {}).get("seed", args.seed + point_idx) != args.seed + point_idx:
        raise ValueError(f"Checkpoint seed differs in {folder}")
    requested = seasonal_metadata(exp, args.future_seasonal, args.seasonal_warmup_years,
                                  args.calendar_features, args.climatology_radius)
    if meta.get("future_seasonal", "none") != args.future_seasonal:
        raise ValueError("Checkpoint future seasonal mode differs from evaluation")
    if args.future_seasonal != "none":
        for key, value in requested.items():
            if meta.get(key) != value:
                raise ValueError(f"Checkpoint future feature mismatch: {key}")
        if (meta["model_config"].get("future_fusion") != "joint_future_v1"
                or meta["model_config"].get("future_channels") != 8):
            raise ValueError("Checkpoint is missing joint future decoder config")
    tr.validate_metadata(meta["transform"])
    provider = future_input_provider(tr, args)
    model = build_model(
        args.model, args.in_len, args.out_len, meta["model_config"],
        input_channels=len(tr.input_feature_names),
        calendar_channels=len(CALENDAR_FEATURE_NAMES) if args.calendar_features else 0,
    ).to(device)
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if "best_epoch" in meta and checkpoint.get("epoch") != meta["best_epoch"]:
        raise ValueError(f"Checkpoint epoch differs from training metadata: {folder}")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    pieces = []
    with torch.inference_mode():
        for begin in range(0, len(origins), args.batch_size):
            batch_origins = origins[begin:begin+args.batch_size]
            x, _ = tr.windows(batch_origins, args.in_len, args.out_len)
            batch = torch.from_numpy(x).to(device)
            calendar = (provider.inputs(batch_origins, args.out_len) if provider is not None
                        else tr.future_calendar(batch_origins, args.out_len))
            calendar_batch = (torch.from_numpy(calendar).to(device)
                              if calendar is not None else None)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=args.amp and device.type == "cuda"):
                y = (model(batch, calendar_batch) if calendar_batch is not None else model(batch))
            if y.shape != (len(batch_origins), args.out_len, 2):
                raise ValueError(f"Incorrect forecast shape {y.shape}")
            pieces.append(y.float().cpu().numpy())
    predicted = tr.unscale(np.concatenate(pieces, axis=0), origins)
    return predicted.transpose(0, 2, 1)  # [origins, 2, horizon]


def _aggregate_rmses(pred, target, persistence, sar, climatology):
    """Compute paired RMSE and MSE skill on identical targets and observation support."""
    good = (np.isfinite(pred) & np.isfinite(target) &
            np.isfinite(persistence) & np.isfinite(sar) & np.isfinite(climatology))
    if not good.all():
        raise ValueError("Nonfinite forecast or baseline; cannot compare unequal supports")
    mse = {
        name: float(np.mean((arr - target)**2))
        for name, arr in (
            ("model", pred), ("persistence", persistence),
            ("sar", sar), ("climatology", climatology),
        )
    }
    def skill(name):
        return 1.0 - mse["model"] / mse[name] if mse[name] > 0 else None
    return {
        "rmse_model": float(np.sqrt(mse["model"])),
        "rmse_persistence": float(np.sqrt(mse["persistence"])),
        "rmse_sar": float(np.sqrt(mse["sar"])),
        "rmse_seasonal_climatology": float(np.sqrt(mse["climatology"])),
        "mse_skill_vs_persistence": skill("persistence"),
        "mse_skill_vs_seasonal_ar1": skill("sar"),
        "mse_skill_vs_seasonal_climatology": skill("climatology"),
    }


def _rename_skill(obj, new_name):
    """Rename score_predictions' generic persistence skill key for a named baseline."""
    if isinstance(obj, dict):
        return {(new_name if key == "persistence_mse_skill" else key):
                _rename_skill(value, new_name) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_rename_skill(value, new_name) for value in obj]
    return obj


def _rename_sar_skill(obj):
    return _rename_skill(obj, "seasonal_ar1_mse_skill")


def summarize_experiment_bundle(directory):
    """Aggregate every saved evaluation into one portable CSV/JSON summary."""
    root = Path(directory).expanduser().resolve()
    evaluations = root / "evaluations"
    if not evaluations.is_dir():
        raise FileNotFoundError(f"Bundle has no evaluations directory: {evaluations}")
    files = sorted(evaluations.rglob("metrics.json"))
    if not files:
        raise FileNotFoundError(f"No metrics.json files found under {evaluations}")
    rows = []
    runs = []
    detail_rows = []
    for path in files:
        if not (path.parent / "predictions.npz").is_file():
            raise FileNotFoundError(f"Incomplete evaluation: {path.parent}")
        result = json.loads(path.read_text(encoding="utf-8"))
        relative = path.relative_to(evaluations)
        parts = relative.parts
        variant = parts[0] if len(parts) > 0 else "unknown"
        model_name = parts[1] if len(parts) > 1 else result.get("model", "unknown")
        split_name = parts[2] if len(parts) > 2 else result.get("split", "unknown")
        point_group = parts[3] if len(parts) > 3 else "_".join(result.get("points", []))
        common = {"variant": variant, "model": model_name, "split": split_name,
                  "points": point_group, "n_origins": result.get("n_origins")}
        overall = result.get("summary", {})
        rows.append({
            **common, "lead": "all",
            "rmse_model": overall.get("rmse_model"),
            "rmse_persistence": overall.get("rmse_persistence"),
            "rmse_sar": overall.get("rmse_sar"),
            "rmse_seasonal_climatology": overall.get("rmse_seasonal_climatology"),
            "skill_vs_persistence": overall.get("mse_skill_vs_persistence"),
            "skill_vs_sar": overall.get("mse_skill_vs_seasonal_ar1"),
            "skill_vs_climatology": overall.get("mse_skill_vs_seasonal_climatology"),
        })
        for lead, score in result.get("per_lead", {}).items():
            rows.append({
                **common, "lead": lead,
                "rmse_model": score.get("rmse_model"),
                "rmse_persistence": score.get("rmse_persistence"),
                "rmse_sar": score.get("rmse_sar"),
                "rmse_seasonal_climatology": score.get("rmse_seasonal_climatology"),
                "skill_vs_persistence": score.get("mse_skill_vs_persistence"),
                "skill_vs_sar": score.get("mse_skill_vs_seasonal_ar1"),
                "skill_vs_climatology": score.get("mse_skill_vs_seasonal_climatology"),
            })
        for channel, sections in result.get("by_channel_day", {}).items():
            for day, score in sections.items():
                detail_rows.append({
                    **common, "channel": channel, "day": day,
                    **{k: score.get(k) for k in ("rmse_model", "rmse_persistence",
                                                 "rmse_sar", "rmse_seasonal_climatology")},
                    "skill_vs_persistence": score.get("mse_skill_vs_persistence"),
                    "skill_vs_sar": score.get("mse_skill_vs_seasonal_ar1"),
                    "skill_vs_climatology": score.get("mse_skill_vs_seasonal_climatology"),
                })
        runs.append({
            "metrics_file": str(path.relative_to(root)),
            "variant": variant, "model": model_name, "split": split_name,
            "calendar_features": result.get("calendar_features", False),
            "target_mode": result.get("target_mode"), "summary": overall,
        })
    columns = (
        "variant", "model", "split", "points", "n_origins", "lead",
        "rmse_model", "rmse_persistence", "rmse_sar",
        "rmse_seasonal_climatology", "skill_vs_persistence",
        "skill_vs_sar", "skill_vs_climatology",
    )
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary_by_channel_day.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns[:5] + ("channel", "day") + columns[6:])
        writer.writeheader()
        writer.writerows(detail_rows)
    save_json(root / "summary.json", {"n_evaluations": len(runs), "runs": runs})
    print(f"[summary] {len(runs)} evaluation(s) -> {root / 'summary.csv'}", flush=True)
    return {"n_evaluations": len(runs), "summary_csv": str(root / "summary.csv"),
            "summary_json": str(root / "summary.json")}


def run(args):
    """Run one evaluation, or summarize all completed evaluations in a bundle."""
    if args.summarize:
        if args.experiment_dir is None:
            raise ValueError("--summarize requires --experiment-dir")
        return summarize_experiment_bundle(args.experiment_dir)
    validate_seasonal_args(args)
    args.in_len, args.out_len = resolve_window_lengths(args.samples_per_day, args.in_len, args.out_len)
    if args.split == "both":
        # One Slurm evaluation job, two separate persisted sets of forecasts.
        from copy import copy
        results = {}
        for split in ("val", "test"):
            selected = copy(args)
            selected.split = split
            results[split] = run(selected)
        return results
    if args.batch_size < 1:
        raise ValueError("batch_size must be >=1")
    exp = FeatureExperiment(features_directory=args.features_dir,
                            flux_directory=args.dataset_dir,
                            in_len=args.in_len, out_len=args.out_len,
                            val_days=args.val_days, test_days=args.test_days,
                            samples_per_day=getattr(args, "samples_per_day", 1),
                            period_label=getattr(args, "period", "1979-2026"),
                            train_stride=getattr(args, "train_stride", 1),
                            eval_stride=getattr(args, "eval_stride", 1))
    ids = select_points(exp.point_ids, args.points)
    point_indices = np.asarray([exp.point_ids.index(p) for p in ids])
    origins = exp.split.origins(args.split)
    if not len(origins):
        raise ValueError("Empty forecast-origin set")
    if args.experiment_dir is not None:
        bundle_config = {
            "format_version": 1,
            "features_sha256": exp.hash,
            "features_dir": str(exp.features.path),
            "flux_dataset_dir": str(exp.flux.path),
            "feature_set": args.feature_set,
            "samples_per_day": exp.samples_per_day,
            "period": getattr(args, "period", "1979-2026"),
            "dates_start": str(exp.features.dates[0]),
            "dates_end": str(exp.features.dates[-1]),
            "n_dates": int(exp.n_dates),
            "point_ids": list(exp.point_ids),
            "input_length": args.in_len,
            "horizon": args.out_len,
            "val_days": args.val_days,
            "test_days": args.test_days,
            "train_stride": exp.split.train_stride,
            "eval_stride": exp.split.eval_stride,
            "climatology_radius": args.climatology_radius,
            "seed": args.seed,
            "split": {
                "train_end": exp.split.train_end,
                "val_start": exp.split.val_start,
                "val_end": exp.split.val_end,
                "test_start": exp.split.test_start,
                "test_end": exp.split.test_end,
            },
        }
        bundle_config.update(seasonal_bundle_config(exp, args))
        bundle = prepare_experiment_bundle(args.experiment_dir, bundle_config)
        variant = experiment_variant(args.target_mode, args.calendar_features, args.future_seasonal)
        model_folder = bundle / "models" / variant / args.model
        dest = bundle / "evaluations" / variant / args.model / args.split / "_".join(ids)
    else:
        root = base_folder(results_override=args.results_dir, target_mode=args.target_mode,
                           feature_set=args.feature_set, run_id=args.run_id or f"seed{args.seed}",
                           out_len=args.out_len, samples_per_day=exp.samples_per_day,
                           period_label=getattr(args, "period", "1979-2026"))
        model_folder = root / args.model
        dest = root / "evaluations" / args.model / args.split / "_".join(ids)
    if (dest / "metrics.json").exists() and not args.overwrite:
        raise FileExistsError(f"{dest}/metrics.json already exists; specify --overwrite")
    device = torch_device(args.device)
    forecasts = []
    print(f"[setup] data={exp.features.path}, split={args.split}, "
          f"origins={len(origins)}, dates {exp.features.dates[origins[0]+1]}"
          f"..{exp.features.dates[origins[-1]+args.out_len]}", flush=True)
    for point_id in ids:
        pred = _load_forecast(exp, args, point_id, origins, model_folder, device)
        forecasts.append(pred)
        print(f"[predict] {point_id} shape={pred.shape}", flush=True)
    model = np.stack(forecasts, axis=1)  # [origin, point, channel, horizon]
    observed = np.asarray(exp.features.targets, dtype=np.float64)
    target = np.stack([observed[origins+h][:, point_indices, :]
                       for h in range(1, args.out_len+1)], axis=-1)
    persistence = np.repeat(observed[origins][:, point_indices, :, None],
                            args.out_len, axis=-1)
    # All seasonal baselines are fit on training observations only.
    climate, phi = fit_seasonal(observed, exp.features.dates,
                                exp.split.train_end, radius=args.climatology_radius)
    sar_full = forecast_seasonal(observed, exp.features.dates,
                                 origins, args.out_len, climate, phi)
    climatology_full = forecast_seasonal(observed, exp.features.dates,
                                         origins, args.out_len, climate, phi=None)
    sar = sar_full[:, point_indices, :, :]
    climatology = climatology_full[:, point_indices, :, :]
    if any(arr.shape != target.shape for arr in (model, persistence, sar, climatology)):
        raise AssertionError("Predictions/baselines use different target shapes")
    scores = _aggregate_rmses(model, target, persistence, sar, climatology)
    per_lead = {
        str(h+1): _aggregate_rmses(
            model[..., h], target[..., h], persistence[..., h], sar[..., h], climatology[..., h]
        )
        for h in range(args.out_len)
    }
    # RMSE of hourly errors within days, not RMSE of daily averaged fluxes.
    from .data import CHANNELS
    by_channel_day = {}
    for name, channel in [("joint", slice(None))] + [(n, slice(i, i+1)) for i, n in enumerate(CHANNELS)]:
        arrays = [a[:, :, channel, :] for a in (model, target, persistence, sar, climatology)]
        sections = {"all": _aggregate_rmses(*arrays)}
        for start in range(0, args.out_len, exp.samples_per_day):
            day = start // exp.samples_per_day + 1
            end = min(start + exp.samples_per_day, args.out_len)
            sections[str(day)] = _aggregate_rmses(*(a[..., start:end] for a in arrays))
        by_channel_day[name] = sections
    detailed = score_predictions(model, target, baseline=persistence, point_ids=ids)
    detailed_sar = _rename_sar_skill(
        score_predictions(model, target, baseline=sar, point_ids=ids)
    )
    detailed_climatology = _rename_skill(
        score_predictions(model, target, baseline=climatology, point_ids=ids),
        "seasonal_climatology_mse_skill",
    )
    result = {
        "model": args.model, "feature_set": args.feature_set,
        "feature_names": list(exp.selected_names(args.feature_set)),
        "target_mode": args.target_mode,
        "calendar_features": bool(args.calendar_features),
        "calendar_feature_names": list(CALENDAR_FEATURE_NAMES) if args.calendar_features else [],
        "split": args.split,
        "points": list(ids), "n_origins": int(len(origins)),
        "n_features": len(exp.selected_names(args.feature_set)),
        "n_input_channels": len(exp.selected_names(args.feature_set)) +
                            (len(CALENDAR_FEATURE_NAMES) if args.calendar_features else 0),
        "input_length": args.in_len, "horizon": args.out_len,
        "samples_per_day": exp.samples_per_day,
        "lead_unit": "hour" if exp.samples_per_day == 24 else "day",
        "eval_stride": exp.split.eval_stride,
        "first_forecast_date": str(exp.features.dates[origins[0]+1]),
        "last_forecast_date": str(exp.features.dates[origins[-1]+args.out_len]),
        "feature_dataset_fingerprint": exp.hash,
        "train_last_date": str(exp.features.dates[exp.split.train_end-1]),
        "summary": scores, "per_lead": per_lead, "by_channel_day": by_channel_day,
        "seasonal_ar1_phi": phi[point_indices].tolist(),
        "by_point_channel_horizon_vs_persistence": detailed,
        "by_point_channel_horizon_vs_seasonal_ar1": detailed_sar,
        "by_point_channel_horizon_vs_seasonal_climatology": detailed_climatology,
        "seasonal_ar1_climatology_radius": args.climatology_radius,
        "comparison_support": "Identical target dates/origins for model, persistence, seasonal climatology and seasonal AR(1); full horizons only",
    }
    result.update(seasonal_metadata(exp, args.future_seasonal, args.seasonal_warmup_years,
                                    args.calendar_features, args.climatology_radius))
    dest.mkdir(parents=True, exist_ok=True)
    # Publish metrics only after predictions are complete.
    (dest / "metrics.json").unlink(missing_ok=True)
    temp = dest / f"predictions.{os.getpid()}.tmp.npz"
    np.savez_compressed(
        temp,
        prediction=model.astype(np.float32), target=target.astype(np.float32),
        persistence=persistence.astype(np.float32), seasonal_ar1=sar.astype(np.float32),
        seasonal_climatology=climatology.astype(np.float32), origins=origins,
        dates=exp.features.dates[origins+1],
        origin_dates=exp.features.dates[origins],
        target_dates=exp.features.dates[origins[:, None] + np.arange(1, args.out_len+1)],
    )
    temp.replace(dest / "predictions.npz")
    save_json(dest / "metrics.json", result)
    sar_skill = scores["mse_skill_vs_seasonal_ar1"]
    skill_text = f"{sar_skill:+.3%}" if sar_skill is not None else "undefined"
    print(f"[result] RMSE model={scores['rmse_model']:.4f}, "
          f"SAR={scores['rmse_sar']:.4f}, climatology={scores['rmse_seasonal_climatology']:.4f}, "
          f"persistence={scores['rmse_persistence']:.4f}, "
          f"skill_vs_SAR={skill_text}", flush=True)
    print(f"[saved] {dest / 'metrics.json'}", flush=True)
    return result


def main(argv=None):
    """Run the test features workflow using its configured options."""
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
