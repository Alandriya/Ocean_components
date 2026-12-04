"""Validated access to the extracted daily flux dataset.

All forecast splits are chronological. Evaluation origins may use past observed
values as inputs, but every forecast target lies inside its requested split.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .experiment import DEFAULT_HORIZON, DEFAULT_SUBDIR, DEFAULT_RESULTS_SUBDIR
CHANNELS = ("sensible", "latent")


def data_root(override=None) -> Path:
    """Resolve the configured root for external data."""
    if override is not None:
        return Path(override).expanduser().resolve()
    from project_paths import DATA_ROOT
    return Path(DATA_ROOT).expanduser().resolve()


def dataset_dir(override=None, root_override=None, *, samples_per_day=1, period_label="1979-2026") -> Path:
    """Construct the point-series dataset directory."""
    if override is not None:
        return Path(override).expanduser().resolve()
    if samples_per_day not in (1, 24):
        raise ValueError("samples_per_day must be 1 or 24")
    if samples_per_day == 24 and (len(period_label) != 9 or not period_label.replace("-", "").isdigit() or period_label[4] != "-"):
        raise ValueError("period_label must be YYYY-YYYY")
    subdir = DEFAULT_SUBDIR if samples_per_day == 1 else f"atlantic15_native_{period_label}_hourly"
    return data_root(root_override) / "DATA" / "Forecast_1d" / subdir


def results_dir(override=None, root_override=None) -> Path:
    """Construct the forecast result directory."""
    if override is not None:
        return Path(override).expanduser().resolve()
    return data_root(root_override) / "Forecast" / "Results" / "Forecast_1d" / DEFAULT_RESULTS_SUBDIR


@dataclass(frozen=True)
class Splits:
    """Container for splits state and associated operations."""
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int
    in_len: int
    out_len: int

    def slice_for(self, split: str):
        """Return the slice corresponding to the selected split."""
        if split == "val":
            return self.val_start, self.val_end
        if split == "test":
            return self.test_start, self.test_end
        raise ValueError(f"Unsupported split: {split}")

    def origins(self, split: str) -> np.ndarray:
        """Return eligible forecast origins within the selected split."""
        start, end = self.slice_for(split)
        # Every horizon target must be inside this split.
        first_origin = max(start - 1, self.in_len - 1)
        return np.arange(first_origin, end - self.out_len, dtype=np.int64)


def split_dates(n_dates: int, *, val_days: int = 730, test_days: int = 365,
                in_len: int = 30, out_len: int = DEFAULT_HORIZON) -> Splits:
    """Calculate chronological training, validation and test boundaries."""
    if min(val_days, test_days, in_len, out_len) < 1:
        raise ValueError("Split lengths and history/horizon must be positive")
    train_end = n_dates - val_days - test_days
    if train_end <= in_len + out_len + 10:
        raise ValueError(f"Not enough train observations: {train_end}")
    if min(val_days, test_days) < out_len:
        raise ValueError("Evaluation splits must be at least as long as the horizon")
    return Splits(train_end, train_end, n_dates - test_days,
                  n_dates - test_days, n_dates, in_len, out_len)


class PointDataset:
    """Container for point dataset state and associated operations."""
    def __init__(self, path, *, samples_per_day=1):
        """Initialize Point Dataset with ``path``."""
        self.path = Path(path).expanduser().resolve()
        centers_path = self.path / "centers.npy"
        dates_path = self.path / "dates.npy"
        if not centers_path.is_file() or not dates_path.is_file():
            raise FileNotFoundError(f"Expected centers.npy and dates.npy in {self.path}")
        self.values = np.load(centers_path, mmap_mode="r", allow_pickle=False)
        self.dates = np.load(dates_path, allow_pickle=False)
        if self.values.ndim != 3 or self.values.shape[1] < 1 or self.values.shape[2] != 2:
            raise ValueError(f"Expected centers [T,P,2]; got {self.values.shape}")
        if self.values.dtype.kind not in "fi":
            raise TypeError("centers must contain numeric values")
        if self.dates.shape != (self.values.shape[0],):
            raise ValueError("Date count does not match center series length")
        if self.dates.dtype.kind != "M":
            raise TypeError("dates.npy must contain numpy datetime64 values")
        if samples_per_day not in (1, 24):
            raise ValueError("samples_per_day must be 1 or 24")
        self.samples_per_day = samples_per_day
        unit = "h" if samples_per_day == 24 else "D"
        if samples_per_day == 24 and self.dates.dtype != np.dtype("datetime64[h]"):
            raise ValueError("Expected hourly timestamps, not daily dates")
        self.dates = self.dates.astype(f"datetime64[{unit}]")
        if np.isnat(self.dates).any() or not np.all(np.diff(self.dates) == np.timedelta64(1, unit)):
            raise ValueError("Expected consecutive timestamps with no gaps")
        points_file = self.path / "points.json"
        if not points_file.is_file():
            raise FileNotFoundError(f"Missing points.json in {self.path}")
        metadata = json.loads(points_file.read_text(encoding="utf-8"))
        self.points = metadata.get("points", [])
        self.point_ids = tuple(p["id"] for p in self.points)
        self.n_points = self.values.shape[1]
        if self.point_ids != tuple(f"P{i}" for i in range(1, self.n_points + 1)):
            raise ValueError("Point IDs/order must match P1..Pn and centers.npy")
        self.n_dates = self.values.shape[0]

    def fingerprint(self) -> str:
        """Bind checkpoints to exact extracted center values and dates."""
        hasher = hashlib.sha256()
        for item in (self.values, self.dates):
            hasher.update(str(item.shape).encode("utf-8"))
            hasher.update(np.asarray(item).tobytes(order="C"))
        hasher.update(json.dumps(self.points, sort_keys=True).encode("utf-8"))
        return hasher.hexdigest()

    def get_splits(self, val_days=730, test_days=365, in_len=30, out_len=DEFAULT_HORIZON):
        """Return splits for the data workflow."""
        return split_dates(self.n_dates, val_days=val_days * self.samples_per_day, test_days=test_days * self.samples_per_day,
                           in_len=in_len, out_len=out_len)
