"""Shared, strictly causal multivariate Forecast_1d experiment helpers.

Does not modify legacy PointDataset or its checkpoints.  Both train_features and
 test_features use the same original *calendar* split boundaries, even if the
ERA5-augmented data was trimmed by one or more final days.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import PointDataset, dataset_dir, results_dir
from .feature_data import PointHistoryFeatures, resolve_window_lengths
from Forecast_1d.models.baselines import calendar_index, fit_seasonal
from .experiment import DEFAULT_HORIZON

MODEL_NAMES = ("mlp", "tcn", "gru", "nbeats", "nhits", "patchtst", "dlinear", "tide")
FEATURE_SETS = ("flux", "era5", "all")
TARGET_MODES = ("anomaly", "raw")
CALENDAR_FEATURE_NAMES = (
    "hour_sin", "hour_cos",
    "year_sin", "year_cos",
    "year_sin2", "year_cos2",
)



# New feature experiment modes; "none" preserves the 5-day legacy path.
SEASONAL_FEATURE_MODES = ("none", "climatology", "sar", "control")
SEASONAL_FIT_POLICY = "expanding_year_start_train_frozen_eval_v1"


def add_seasonal_feature_arguments(parser):
    parser.add_argument("--future-seasonal", choices=SEASONAL_FEATURE_MODES, default="none",
                        help="Feed climatology or SAR trajectory as known future features (raw target)")
    parser.add_argument("--seasonal-warmup-years", type=int, default=5,
                        help="Complete calendar years reserved for initial seasonal calibration")


def validate_seasonal_args(args):
    # For older programmatic callers without the new arguments.
    args.future_seasonal = getattr(args, "future_seasonal", "none")
    args.seasonal_warmup_years = getattr(args, "seasonal_warmup_years", 5)
    if args.future_seasonal not in SEASONAL_FEATURE_MODES:
        raise ValueError("Invalid future seasonal mode")
    if args.future_seasonal != "none":
        if (args.target_mode != "raw" or not args.calendar_features or args.samples_per_day != 24
                or args.experiment_dir is None):
            raise ValueError("Seasonal inputs require hourly raw + calendar + --experiment-dir")
        if args.seasonal_warmup_years < 1:
            raise ValueError("Reserve at least one full year for seasonal calibration")


def seasonal_warmup_end(exp, years):
    dates = exp.features.dates
    first = dates[0].astype("datetime64[Y]")
    if dates[0] != first:
        first += np.timedelta64(1, "Y")
    return int(np.searchsorted(dates, first + np.timedelta64(years, "Y")))


def seasonal_training_origins(exp, mode, years):
    origins = exp.split.origins("train")
    if mode != "none":
        origins = origins[origins + 1 >= seasonal_warmup_end(exp, years)]
        if not len(origins):
            raise ValueError("No complete training forecasts after seasonal calibration warmup")
    return origins


def future_feature_names(calendar, mode):
    names = list(CALENDAR_FEATURE_NAMES) if calendar else []
    if mode != "none":
        names += [mode + "_sensible", mode + "_latent"]
    return names


def seasonal_metadata(exp, mode, years, calendar=True, radius=15):
    info = {"future_seasonal": mode,
            "future_feature_names": future_feature_names(calendar, mode)}
    if mode != "none":
        origins = seasonal_training_origins(exp, mode, years)
        info.update(seasonal_fit_policy=SEASONAL_FIT_POLICY,
                    seasonal_warmup_years=years, seasonal_climatology_radius=radius,
                    seasonal_first_train_origin=str(exp.features.dates[origins[0]]),
                    n_train_origins=int(len(origins)),
                    future_fusion="joint_future_v1")
    return info


def seasonal_bundle_config(exp, args):
    if args.future_seasonal == "none":
        return {}
    # Common across both variants: prevents incompatible data or warmup reuse.
    return {"seasonal_fit_policy": SEASONAL_FIT_POLICY,
            "seasonal_warmup_years": args.seasonal_warmup_years,
            "n_train_origins": len(seasonal_training_origins(
                exp, args.future_seasonal, args.seasonal_warmup_years)),
            "future_fusion": "joint_future_v1"}


class SeasonalFutureInputs:
    """Causally generated future climatology/SAR, not observed future flux.

    Train: expanding calibration ending before Jan 1 of the first target's
    calendar year. Evaluate: freeze calibration at train_end, use only observed
    origin value for SAR. Raw values are normalized on the same train-only
    target scale as the raw NN targets.
    """
    def __init__(self, transform, mode, years):
        if mode not in ("climatology", "sar", "control") or transform.mode != "raw":
            raise ValueError("Seasonal features require raw targets and an explicit mode")
        if not transform.use_calendar_features:
            raise ValueError("Seasonal features require calendar channels")
        self.tr, self.mode, self.years = transform, mode, years
        self.exp = transform.exp
        self.dates = self.exp.features.dates
        self.train_end = self.exp.split.train_end
        self.warmup_end = seasonal_warmup_end(self.exp, years)
        self._fits = {}

    def fit_ends(self, origins, horizon):
        origins = np.asarray(origins, dtype=np.int64)
        if (origins.ndim != 1 or not origins.size or origins.min() < 0
                or horizon < 1 or origins.max() + horizon >= len(self.dates)):
            raise ValueError("Invalid seasonal feature origins")
        train = origins + 1 < self.train_end
        if np.any(train & (origins + horizon >= self.train_end)):
            raise ValueError("Training horizon crosses train boundary")
        ends = np.full(len(origins), self.train_end, dtype=np.int64)
        years = self.dates[origins[train]+1].astype("datetime64[Y]")
        ends[train] = np.searchsorted(self.dates, years)
        if np.any(ends > origins+1) or np.any(ends[train] < self.warmup_end):
            raise ValueError("Seasonal calibration would use unavailable observations or insufficient warmup")
        return ends

    def _fit(self, end):
        end = int(end)
        if end not in self._fits:
            # fit_seasonal's prefix slice is strictly exclusive at end.
            climate, phi = fit_seasonal(self.tr.y_raw, self.dates, end,
                                       radius=self.tr.climatology_radius)
            self._fits[end] = (climate, phi)
        return self._fits[end]

    def _physical_chunk(self, origins, horizon, ends):
        lead = np.arange(1, horizon+1)
        ix = origins[:, None] + lead[None, :]
        if self.mode == "control":
            return np.broadcast_to(self.tr.y_mean, (*ix.shape, 2)).copy()
        out = np.empty((*ix.shape, 2), dtype=np.float64)
        for end in np.unique(ends):
            mask = ends == end
            climate, phi = self._fit(end)
            pred = climate[self.tr.doy[ix[mask]]]
            if self.mode == "sar":
                now = origins[mask]
                last = self.tr.y_raw[now] - climate[self.tr.doy[now]]
                pred += last[:, None, :] * phi[None, None, :] ** lead[None, :, None]
            out[mask] = pred
        return out

    def physical(self, origins, horizon):
        origins = np.asarray(origins, dtype=np.int64)
        return self._physical_chunk(origins, horizon, self.fit_ends(origins, horizon))

    def inputs(self, origins, horizon, chunk=2048):
        """[batch, horizon, 8], built in bounded chunks once per point."""
        origins = np.asarray(origins, dtype=np.int64)
        ends = self.fit_ends(origins, horizon)
        output = np.empty((len(origins), horizon, 8), dtype=np.float32)
        for start in range(0, len(origins), chunk):
            sl = slice(start, start+chunk)
            raw = self._physical_chunk(origins[sl], horizon, ends[sl])
            output[sl, :, :6] = self.tr.future_calendar(origins[sl], horizon)
            output[sl, :, 6:] = (raw-self.tr.y_mean)/self.tr.y_scale
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite future seasonal features")
        return output

    def audit(self, origins, horizon):
        ends = self.fit_ends(origins, horizon)
        return {"n_origins": len(origins), "min_fit_end": int(ends.min()),
                "max_fit_end": int(ends.max()),
                "n_fit_periods": int(len(np.unique(ends))),
                "first_fit_last_date": str(self.dates[ends[0]-1]),
                "last_fit_last_date": str(self.dates[ends[-1]-1]),
                "all_fit_ends_at_or_before_origin": bool(np.all(ends <= origins+1))}


def future_input_provider(transform, args):
    return (None if args.future_seasonal == "none" else
            SeasonalFutureInputs(transform, args.future_seasonal, args.seasonal_warmup_years))


def model_future_config(config, args):
    if args.future_seasonal != "none":
        config = {**config, "future_fusion": "joint_future_v1", "future_channels": 8}
    return config


def add_window_arguments(parser):
    parser.add_argument("--in-len", type=int, default=None,
                        help="History in observations; hourly default 336 (14 days), daily 60")
    parser.add_argument("--out-len", type=int, default=None,
                        help="Horizon in observations; hourly default 120 (5 days), daily 14")


def audit_windows(exp, train_origins=None):
    """Check all origin sets and describe the exact date intervals, without fitting models."""
    s = exp.split
    dates = exp.features.dates
    report = {"samples_per_day": exp.samples_per_day,
              "history": s.in_len, "horizon": s.out_len,
              "history_days": s.in_len / exp.samples_per_day,
              "horizon_days": s.out_len / exp.samples_per_day,
              "train_stride": s.train_stride, "eval_stride": s.eval_stride,
              "date_start": str(dates[0]), "date_end": str(dates[-1]),
              "n_dates": exp.n_dates, "points": list(exp.point_ids),
              "features_sha256": exp.hash, "splits": {}}
    flux_manifest = exp.flux.path / "manifest.json"
    if flux_manifest.is_file():
        source = json.loads(flux_manifest.read_text(encoding="utf-8"))
        report["flux_value_units"] = source.get("value_units")
        report["flux_value_processing"] = source.get("value_processing")
        if source.get("samples_per_day", exp.samples_per_day) != exp.samples_per_day:
            raise ValueError("Flux manifest resolution mismatch")
        if exp.samples_per_day == 24 and source.get("value_units") is not None:
            units = source["value_units"]
            if any(units.get(channel) != "W m-2" for channel in ("sensible", "latent")):
                raise ValueError(f"Unexpected hourly flux units in manifest: {units}")
    else:
        report["flux_value_units"] = None
    for name, lo, hi in (("train", 0, s.train_end),
                         ("val", s.val_start, s.val_end),
                         ("test", s.test_start, s.test_end)):
        origins = (train_origins if name == "train" and train_origins is not None else s.origins(name))
        if not len(origins) or origins[0] - s.in_len + 1 < 0:
            raise ValueError(f"{name}: no valid historical windows")
        if origins[0] + 1 < lo or origins[-1] + s.out_len >= hi:
            raise ValueError(f"{name}: forecast labels cross the split boundaries")
        report["splits"][name] = {
            "n_origins": len(origins), "split_start": str(dates[lo]),
            "split_end": str(dates[hi-1]),
            "first_history_start": str(dates[origins[0]-s.in_len+1]),
            "first_history_end": str(dates[origins[0]]),
            "first_target_start": str(dates[origins[0]+1]),
            "first_target_end": str(dates[origins[0]+s.out_len]),
            "last_origin": str(dates[origins[-1]]),
            "last_target_end": str(dates[origins[-1]+s.out_len]),
        }
    return report


def contiguous_window_views(transform, origins, in_len, out_len, stride):
    """Memory-efficient train/validation windows, checked against indexed semantics."""
    import torch

    if not len(origins) or (len(origins) > 1 and not np.all(np.diff(origins) == stride)):
        raise ValueError("Unfold requires nonempty, regularly spaced origins")
    if origins[0] < in_len - 1 or origins[-1] + out_len >= transform.exp.n_dates:
        raise ValueError("Unfold origins exceed data bounds")
    def views(array, length, first, last):
        return torch.from_numpy(array).unfold(0, length, 1).transpose(1, 2)[first:last+1:stride]
    x = views(transform.x_norm, in_len, origins[0]-in_len+1, origins[-1]-in_len+1)
    y = views(transform.y_norm, out_len, origins[0]+1, origins[-1]+1)
    c = (views(transform.calendar_features, out_len, origins[0]+1, origins[-1]+1)
         if transform.use_calendar_features else None)
    if x.shape != (len(origins), in_len, transform.x_norm.shape[1]) or y.shape != (len(origins), out_len, 2):
        raise AssertionError("Unexpected unfold window shape")
    # Compare both edges of each split against evaluation's indexed path.
    edge = np.array([0, len(origins)-1])
    xe, ye = transform.windows(origins[edge], in_len, out_len)
    np.testing.assert_array_equal(x[edge.tolist()].numpy(), xe)
    np.testing.assert_array_equal(y[edge.tolist()].numpy(), ye)
    if c is not None:
        np.testing.assert_array_equal(c[edge.tolist()].numpy(), transform.future_calendar(origins[edge], out_len))
    return x, y, c



def make_calendar_features(dates: np.ndarray) -> np.ndarray:
    """Encode hour-of-day and annual phase as continuous cyclic covariates."""
    dates = np.asarray(dates)
    index = calendar_index(dates)
    if dates.dtype == np.dtype("datetime64[h]"):
        day_index = index // 24
        hour = index % 24
    else:
        day_index = index
        hour = np.zeros_like(day_index)
    hour_phase = 2.0 * np.pi * hour / 24.0
    year_position = day_index.astype(np.float64) + hour / 24.0
    year_phase = 2.0 * np.pi * year_position / 366.0
    return np.column_stack((
        np.sin(hour_phase), np.cos(hour_phase),
        np.sin(year_phase), np.cos(year_phase),
        np.sin(2.0 * year_phase), np.cos(2.0 * year_phase),
    )).astype(np.float32)


def experiment_variant(target_mode: str, use_calendar_features: bool, future_seasonal="none") -> str:
    """Return a stable folder name for one target/calendar experiment variant."""
    if target_mode not in TARGET_MODES:
        raise ValueError(f"Unsupported target mode: {target_mode}")
    base = f"{target_mode}_{'calendar' if use_calendar_features else 'no_calendar'}"
    if future_seasonal not in SEASONAL_FEATURE_MODES:
        raise ValueError("Invalid future seasonal mode")
    return base if future_seasonal == "none" else f"{base}_{future_seasonal}"


def prepare_experiment_bundle(directory, config: dict) -> Path:
    """Create or validate the shared, self-contained experiment output directory."""
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "experiment_config.json"
    if not config_path.exists():
        # Publish a fully written file, without replacing an already-published config.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                         prefix=".config-", delete=False) as handle:
            temp = Path(handle.name)
            json.dump(config, handle, indent=2, ensure_ascii=False)
        try:
            os.link(temp, config_path)
        except FileExistsError:
            pass
        finally:
            temp.unlink(missing_ok=True)
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    mismatches = [key for key, value in config.items() if saved.get(key) != value]
    if mismatches:
        raise ValueError("Experiment bundle configuration mismatch for: " + ", ".join(mismatches)
                         + ". Use a new --experiment-dir for a different dataset or split.")

    manifest_path = root / "bundle_manifest.json"
    if not manifest_path.exists():
        manifest = {
            "format_version": 1,
            "config_file": "experiment_config.json",
            "models_directory": "models",
            "evaluations_directory": "evaluations",
            "summary_files": ["summary.csv", "summary.json", "summary_by_channel_day.csv"],
            "variants": ["anomaly_no_calendar", "raw_calendar", "anomaly_calendar",
                         "raw_calendar_climatology", "raw_calendar_sar", "raw_calendar_control"],
            "note": "Archive this directory to preserve checkpoints, predictions, metrics and metadata.",
        }
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                         prefix=".manifest-", delete=False) as handle:
            temp = Path(handle.name)
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
        try:
            os.link(temp, manifest_path)
        except FileExistsError:
            pass
        finally:
            temp.unlink(missing_ok=True)
    return root


def features_dir(override=None, flux_dir=None) -> Path:
    """Compute features dir for feature experiment from ``override``, ``flux_dir``."""
    return (Path(override).expanduser().resolve() if override is not None
            else (dataset_dir(flux_dir) / "features_era5"))


def checksum_features(folder: Path) -> str:
    """Hash feature content, date index, ordered sites and feature metadata."""
    digest = hashlib.sha256()
    for name in ("features.npy", "targets.npy", "dates.npy", "points.json", "manifest.json"):
        path = folder / name
        digest.update(name.encode("utf-8"))
        with path.open("rb") as stream:
            while True:
                block = stream.read(2 ** 20)
                if not block:
                    break
                digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class TimeSplits:
    """Container for time splits state and associated operations."""
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int
    in_len: int
    out_len: int
    train_stride: int = 1
    eval_stride: int = 1

    def origins(self, split: str) -> np.ndarray:
        """Return eligible forecast origins within the selected split."""
        if split == "train":
            first, last = self.in_len - 1, self.train_end
        elif split == "val":
            first, last = max(self.in_len - 1, self.val_start - 1), self.val_end
        elif split == "test":
            first, last = max(self.in_len - 1, self.test_start - 1), self.test_end
        else:
            raise ValueError(f"Unknown split {split!r}")
        # Forecast dates origin+1..origin+out_len must all lie in split.
        stride = self.train_stride if split == "train" else self.eval_stride
        return np.arange(first, last - self.out_len, stride, dtype=np.int64)


class FeatureExperiment:
    """Ensure original flux and ERA5 augmented values share the same daily index."""
    def __init__(self, *, features_directory=None, flux_directory=None,
                 in_len=None, out_len=None, val_days=730, test_days=365,
                 samples_per_day=1, period_label="1979-2026", train_stride=1, eval_stride=1):
        """Initialize Feature Experiment with ``features_directory``, ``flux_directory``, ``in_len``, ``out_len``, ``val_days``, ``test_days``."""
        if samples_per_day not in (1, 24) or min(train_stride, eval_stride) < 1:
            raise ValueError("Invalid resolution or origin stride")
        in_len, out_len = resolve_window_lengths(samples_per_day, in_len, out_len)
        self.samples_per_day = samples_per_day
        self.flux = PointDataset(dataset_dir(flux_directory, samples_per_day=samples_per_day, period_label=period_label),
                                 samples_per_day=samples_per_day)
        self.features = PointHistoryFeatures(features_dir(features_directory, self.flux.path),
                                             samples_per_day=samples_per_day)
        f, b = self.features, self.flux
        if f.n_points != b.n_points or f.point_ids != b.point_ids:
            raise ValueError("Feature point IDs/order differ from original flux dataset")
        feature_sites = json.loads((f.path / "points.json").read_text(encoding="utf-8"))["points"]
        for site_new, site_old in zip(feature_sites, b.points):
            for field in ("id", "grid_y", "grid_x", "lat_deg", "lon_deg"):
                if field in site_new or field in site_old:
                    if site_new.get(field) != site_old.get(field):
                        raise ValueError(f"Feature site mismatch for {site_new.get('id')}: {field}")
        if f.n_dates > b.n_dates or not np.array_equal(f.dates, b.dates[:f.n_dates]):
            raise ValueError("ERA5 feature dates are not an exact prefix of the original flux timestamps")
        if not np.array_equal(f.targets, b.values[:f.n_dates], equal_nan=True):
            raise ValueError("ERA5 targets differ from original flux centers. Refuse to train on shifted data")
        expected_prefix = ("sensible", "latent", "sst", "sp", "u10", "v10", "t2m", "d2m")
        if f.n_features not in (2, 8, 20) or f.feature_names[:min(f.n_features, 8)] != expected_prefix[:min(f.n_features, 8)]:
            raise ValueError("Expected 2, 8 or 20 ordered feature channels")
        s = b.get_splits(val_days=val_days, test_days=test_days,
                         in_len=in_len, out_len=out_len)
        if f.n_dates < s.val_end:
            raise ValueError("ERA5 history ends before the original validation period")
        self.split = TimeSplits(s.train_end, s.val_start, s.val_end,
                                s.test_start, min(s.test_end, f.n_dates), in_len, out_len,
                                train_stride, eval_stride)
        if len(self.split.origins("test")) == 0:
            raise ValueError("ERA5 history is too short for any full test forecast")
        if any(len(self.split.origins(name)) == 0 for name in ("train", "val", "test")):
            raise ValueError("A split has no full forecast windows")
        self.hash = checksum_features(f.path)
        self.n_dates = f.n_dates
        self.point_ids = f.point_ids

    def selected_names(self, feature_set: str):
        """Return the names of selected features."""
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {feature_set}")
        n = {"flux": 2, "era5": 8, "all": 20}[feature_set]
        if n > self.features.n_features:
            raise ValueError(f"{feature_set} requires {n} channels, dataset has {self.features.n_features}")
        return tuple(self.features.feature_names[:n])

    def selected_indices(self, feature_set: str):
        """Return the indices of selected features."""
        return np.arange(len(self.selected_names(feature_set)), dtype=np.int64)


def base_folder(*, results_override, target_mode, feature_set, run_id, out_len,
                samples_per_day=1, period_label="1979-2026"):
    """Compute base folder for feature experiment from ``results_override``, ``target_mode``, ``feature_set``, ``run_id``, ``out_len``."""
    if any(ch in run_id for ch in ("/", "\\", "..")) or not run_id.strip():
        raise ValueError("run-id must be a simple nonempty directory name")
    if target_mode not in TARGET_MODES or feature_set not in FEATURE_SETS:
        raise ValueError("Invalid target-mode or feature-set")
    root = results_dir(results_override)
    if samples_per_day == 24:
        if len(period_label) != 9 or period_label[4] != "-" or not period_label.replace("-", "").isdigit():
            raise ValueError("period_label must be YYYY-YYYY")
        root = root / "hourly" / period_label
    return root / f"h{out_len}" / target_mode / "multivar" / feature_set / run_id


def set_seed(seed):
    """Seed the random number generators used by the experiment."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_device(choice):
    """Resolve the PyTorch device requested for the experiment."""
    import torch
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot find a GPU")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PointTransform:
    """Training-only climatology and separate x/y normalization per location."""
    def __init__(self, exp: FeatureExperiment, point_idx: int, feature_set: str,
                 target_mode: str, climatology_radius: int,
                 use_calendar_features: bool = False):
        """Initialize Point Transform with ``exp``, ``point_idx``, ``feature_set``, ``target_mode``, ``climatology_radius``."""
        self.exp = exp
        self.point_idx = int(point_idx)
        self.feature_names = exp.selected_names(feature_set)
        indices = exp.selected_indices(feature_set)
        split = exp.split
        # First choose the point, then the ordered channel subset.
        self.x_raw = np.asarray(exp.features.features[:, point_idx, :][:, indices], dtype=np.float64)
        self.y_raw = np.asarray(exp.features.targets[:, point_idx, :], dtype=np.float64)
        if self.x_raw.shape != (exp.n_dates, len(indices)):
            raise ValueError("Invalid feature orientation")
        self.mode = target_mode
        self.climatology_radius = climatology_radius
        self.use_calendar_features = bool(use_calendar_features)
        self.calendar_features = (
            make_calendar_features(exp.features.dates) if self.use_calendar_features else None
        )
        self.input_feature_names = list(self.feature_names) + (
            list(CALENDAR_FEATURE_NAMES) if self.use_calendar_features else []
        )
        self.climatology = None
        self.doy = calendar_index(exp.features.dates)
        self.x_work = self.x_raw.copy()
        self.y_work = self.y_raw.copy()
        if target_mode == "anomaly":
            if not 0 <= climatology_radius < 183:
                raise ValueError("climatology_radius must be in [0,182]")
            climate, _ = fit_seasonal(exp.features.targets[:, point_idx:point_idx+1, :],
                                      exp.features.dates, split.train_end,
                                      radius=climatology_radius)
            self.climatology = climate[:, 0, :]
            daily = self.climatology[self.doy]
            self.x_work[:, :2] -= daily
            self.y_work -= daily
        elif target_mode != "raw":
            raise ValueError("Unsupported target mode")
        if not np.isfinite(self.x_work).all() or not np.isfinite(self.y_work).all():
            raise ValueError(f"Nonfinite values at {exp.point_ids[point_idx]}; no silent imputation")
        self.x_mean = self.x_work[:split.train_end].mean(axis=0)
        self.x_scale = self.x_work[:split.train_end].std(axis=0)
        self.y_mean = self.y_work[:split.train_end].mean(axis=0)
        self.y_scale = self.y_work[:split.train_end].std(axis=0)
        self.x_scale = np.where(self.x_scale < 1e-8, 1., self.x_scale)
        self.y_scale = np.where(self.y_scale < 1e-8, 1., self.y_scale)
        self.x_norm = ((self.x_work - self.x_mean) / self.x_scale).astype(np.float32)
        self.y_norm = ((self.y_work - self.y_mean) / self.y_scale).astype(np.float32)
        if not np.isfinite(self.x_norm).all() or not np.isfinite(self.y_norm).all():
            raise ValueError("Nonfinite normalized features or targets")
        if self.use_calendar_features:
            # Calendar covariates are already bounded to [-1, 1]; do not standardize them.
            self.x_norm = np.concatenate((self.x_norm, self.calendar_features), axis=1)

    def windows(self, origins: np.ndarray, in_len: int, out_len: int):
        """Construct history and target windows for the supplied forecast origins."""
        origins = np.asarray(origins, dtype=np.int64)
        if origins.size == 0 or origins.min() < in_len-1 or origins.max()+out_len >= self.exp.n_dates:
            raise ValueError("Invalid forecast origins for feature history")
        x_ind = origins[:, None] - np.arange(in_len-1, -1, -1, dtype=np.int64)[None, :]
        y_ind = origins[:, None] + np.arange(1, out_len+1, dtype=np.int64)[None, :]
        return self.x_norm[x_ind], self.y_norm[y_ind]

    def future_calendar(self, origins: np.ndarray, out_len: int) -> np.ndarray | None:
        """Return known calendar covariates for origin+1..origin+out_len."""
        if not self.use_calendar_features:
            return None
        origins = np.asarray(origins, dtype=np.int64)
        future = origins[:, None] + np.arange(1, out_len + 1, dtype=np.int64)[None, :]
        if future.size == 0 or future.min() < 0 or future.max() >= self.exp.n_dates:
            raise ValueError("Invalid future calendar indices")
        return self.calendar_features[future]

    def unscale(self, normalized_predictions: np.ndarray, origins: np.ndarray):
        """Predictions: [n_origins,horizon,2], return original flux units."""
        pred = np.asarray(normalized_predictions, dtype=np.float64)
        y = pred * self.y_scale[None, None, :] + self.y_mean[None, None, :]
        if self.mode == "anomaly":
            future = np.asarray(origins)[:, None] + np.arange(1, y.shape[1]+1)[None, :]
            y += self.climatology[self.doy[future]]
        return y

    def metadata(self):
        """Return metadata describing the current dataset or experiment."""
        return {
            "feature_names": list(self.feature_names),
            "input_feature_names": list(self.input_feature_names),
            "calendar_features": self.use_calendar_features,
            "calendar_feature_names": list(CALENDAR_FEATURE_NAMES) if self.use_calendar_features else [],
            "target_mode": self.mode,
            "climatology_radius": self.climatology_radius if self.mode == "anomaly" else None,
            "x_mean": self.x_mean.tolist(), "x_scale": self.x_scale.tolist(),
            "y_mean": self.y_mean.tolist(), "y_scale": self.y_scale.tolist(),
        }

    def validate_metadata(self, saved):
        """Validate saved metadata against the current configuration."""
        a = self.metadata()
        for key in ("feature_names", "target_mode", "climatology_radius"):
            if saved[key] != a[key]:
                raise ValueError(f"Transform mismatch: {key}")
        if bool(saved.get("calendar_features", False)) != a["calendar_features"]:
            raise ValueError("Transform mismatch: calendar_features")
        if saved.get("calendar_feature_names", []) != a["calendar_feature_names"]:
            raise ValueError("Transform mismatch: calendar_feature_names")
        if saved.get("input_feature_names", list(self.feature_names)) != a["input_feature_names"]:
            raise ValueError("Transform mismatch: input_feature_names")
        for key in ("x_mean", "x_scale", "y_mean", "y_scale"):
            if not np.allclose(saved[key], a[key], rtol=1e-8, atol=1e-8):
                raise ValueError(f"Training-only normalization mismatch: {key}")


def save_json(path, obj):
    """Serialize the supplied result to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)
