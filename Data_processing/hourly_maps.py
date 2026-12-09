"""Resolve hourly map sources without joining large annual NPY arrays."""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import re

import numpy as np

from Data_processing.io import BASE_DATE, field_candidates, read_field_timestamps, start_label
from Coefficients.common import coerce_series


def hour_bounds(start_year, end_year, start=None, stop=None):
    """Return absolute half-open hourly label bounds for period-relative offsets."""
    if not isinstance(start_year, int) or not isinstance(end_year, int) or end_year <= start_year:
        raise ValueError("Specify start_year < end_year for hourly maps")
    first = start_label(start_year, 24)
    length = start_label(end_year, 24) - first
    start = 0 if start is None else start
    stop = length if stop is None else stop
    if not isinstance(start, (int, np.integer)) or not isinstance(stop, (int, np.integer)) or not 0 <= start < stop <= length:
        raise ValueError(f"Expected 0 <= first_hour < last_hour <= {length}; got {start}:{stop}")
    return first + int(start), first + int(stop)


def hour_timestamp(label):
    """Convert a one-based absolute UTC hourly observation label to datetime."""
    return datetime.combine(BASE_DATE, datetime.min.time()) + timedelta(hours=int(label) - 1)


def coefficient_directory(root, names, n_bins_2d, method, start_year, end_year):
    """Locate the hourly aggregate folder; never fall back to daily outputs."""
    if method not in ("np", "sp") or len(names) != 2:
        raise ValueError("Expected two variable names and method np or sp")
    folder = "Nonparametric_2d" if method == "np" else "Semiparametric_2d"
    return (Path(root) / "Coefficients" / f"{start_year}-{end_year}_hourly" /
            f"2d_bins_{n_bins_2d}" / f"{names[0]}_{names[1]}" / folder)


def coefficient_source(root, names, n_bins_2d, method, coefficient,
                       start_year, end_year, *, start=None, stop=None):
    """Select an unambiguous collected series overlapping the requested hours.

    Return the path, memory map, first absolute label, and selected local slice.
    Edge clipping permits the first missing transition and rolling-window warmup.
    Multiple overlapping collections are rejected instead of silently mixing runs.
    """
    lo, hi = hour_bounds(start_year, end_year, start, stop)
    parent = coefficient_directory(root, names, n_bins_2d, method, start_year, end_year)
    matches = []
    for path in sorted(parent.glob("*.npy")):
        match = re.fullmatch(re.escape(coefficient) + r"_(\d+)-(\d+)\.npy", path.name)
        if not match:
            continue
        first, last = map(int, match.groups())
        if first <= last and first < hi and last >= lo:
            matches.append((path, first, last))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one collected hourly {coefficient} array overlapping labels "
                                f"{lo}-{hi-1} under {parent}; found {[p.name for p, _, _ in matches]}. "
                                "Select a smaller interval or collect one unambiguous series.")
    path, first, last = matches[0]
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.ndim not in (3, 4) or len(data) != last - first + 1:
        raise ValueError(f"Invalid hourly coefficient shape/labels: {path}, {data.shape}")
    period_lo, period_hi = hour_bounds(start_year, end_year)
    if not period_lo <= first <= last < period_hi:
        raise ValueError(f"Hourly coefficient labels outside the declared period: {path}")
    left, right = max(lo, first) - first, min(hi, last + 1) - first
    if first + left != lo or first + right != hi:
        print(f"Hourly {coefficient}: available endpoints {hour_timestamp(first+left)} .. "
              f"{hour_timestamp(first+right-1)} UTC (requested range clipped at collection edges)", flush=True)
    return path, data, first, left, right


def frame_parts(start_year, end_year, n_bins_2d=None):
    """Separate hourly output frames from daily and different calculation periods."""
    hour_bounds(start_year, end_year)
    parts = ("hourly", f"{start_year}-{end_year}")
    return parts if n_bins_2d is None else (*parts, f"2d_bins_{n_bins_2d}")


def _find(root, name, first, last):
    """Find one NPY using the project's supported filenames."""
    return next((p for p in field_candidates(root, name, first, last, samples_per_day=24)
                 if p.is_file()), None)


def _flux_units(root, path):
    """Find the output units declared by the unique ERA5 timestamp manifest."""
    units = []
    for meta in (Path(root) / "DATA" / "ERA5_metadata").glob("ERA5_*_hourly_metadata.json"):
        report = json.loads(meta.read_text(encoding="utf-8"))
        for entry in report.get("variables", {}).values():
            declared = str(entry.get("path", "")).replace("\\", "/").split("/")[-1]
            if declared == path.name:
                units.append(entry.get("output_units"))
    if len(units) != 1 or not units[0]:
        raise ValueError(f"Expected declared output units for hourly flux {path.name}")
    return units[0]


def hourly_flux_blocks(root, start_year, end_year, *, start=None, stop=None):
    """Yield aligned annual slices of sensible and latent fields and actual labels.

    Validate metadata and time coverage before plotting. The input maps remain
    memory mapped; only timestamp vectors and per-frame fields are materialized.
    """
    lo, hi = hour_bounds(start_year, end_year, start, stop)
    left_year = hour_timestamp(lo).year
    right_year = hour_timestamp(hi - 1).year
    blocks = []
    names = ("sensible", "latent")
    cursor = lo
    reference_units = None
    for year in range(left_year, right_year + 1):
        paths = [_find(root, name, year, year + 1) for name in names]
        if any(p is None for p in paths):
            raise FileNotFoundError(f"Missing hourly sensible/latent annual NPY for {year}: {paths}")
        units = [_flux_units(root, p) for p in paths]
        if units[0] != units[1] or (reference_units is not None and units[0] != reference_units):
            raise ValueError(f"Incompatible hourly flux output units for {year}: {units}; "
                             "convert all selected flux fields to the same units first")
        reference_units = units[0]
        dates = [read_field_timestamps(root, p) for p in paths]
        if not np.array_equal(*dates):
            raise ValueError(f"Hourly flux timestamps do not match for {year}")
        dates = dates[0]
        labels = (dates - np.datetime64(BASE_DATE, "h")).astype("timedelta64[h]").astype(np.int64) + 1
        annual_lo, annual_hi = hour_bounds(year, year + 1)
        if labels[0] < annual_lo or labels[-1] >= annual_hi:
            raise ValueError(f"Hourly timestamps outside annual file period: {paths}")
        arrays = [coerce_series(np.load(p, mmap_mode="r", allow_pickle=False)) for p in paths]
        if arrays[0].shape != arrays[1].shape or len(arrays[0]) != len(labels):
            raise ValueError(f"Hourly flux data/timestamp shape mismatch: {paths}")
        a, b = map(int, np.searchsorted(labels, [lo, hi]))
        if a == b or labels[a] != cursor:
            raise ValueError(f"Missing hourly flux coverage at {hour_timestamp(cursor)} UTC")
        blocks.append((int(labels[a]), arrays[0][a:b], arrays[1][a:b]))
        cursor = int(labels[b-1]) + 1
    if cursor != hi:
        raise ValueError(f"Hourly flux coverage ends before {hour_timestamp(hi-1)} UTC; "
                         "reduce last_hour to the last available observation plus one")
    return blocks
