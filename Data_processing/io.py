"""Load time-aligned ocean fields and masks from supported historical layouts."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

GRID_SHAPE = (161, 181)
BASE_DATE = date(1979, 1, 1)
VARIABLE_DIRS = {
    "sensible": "Fluxes", "latent": "Fluxes", "Flux": "Fluxes",
    "SST": "SST", "Pressure": "Pressure",
}


def read_ocean_mask(files_path_prefix, spatial_shape=GRID_SHAPE):
    """Read a binary ocean mask, where True denotes an ocean grid cell.

    Parameters
    ----------
    files_path_prefix : str or Path
        Root directory containing DATA/mask or mask.
    spatial_shape : tuple of int
        Spatial grid dimensions (height, width).

    Returns
    -------
    numpy.ndarray
        Boolean mask with shape ``spatial_shape``.
    """
    root = Path(files_path_prefix)
    path = next((p for p in (root / "DATA" / "mask", root / "mask") if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing ocean mask under {root}")
    size = int(np.prod(spatial_shape))
    raw = path.read_bytes()
    if len(raw) < size:
        raise ValueError(f"Mask is shorter than {size} bytes: {path}")
    return np.frombuffer(raw[:size], dtype=np.bool_).reshape(spatial_shape).copy()


def field_candidates(root, name, start_year, end_year, *, samples_per_day=1):
    """Return supported input paths without assuming a single naming convention.

    Parameters
    ----------
    root : str or Path
        Root directory of the oceanographic data.
    name : str
        Variable name: sensible, latent, Flux, SST, or Pressure.
    start_year, end_year : int
        Half-open period identifiers used in input filenames.

    Returns
    -------
    list of Path
        Candidate paths in priority order.
    """
    if samples_per_day not in (1, 24):
        raise ValueError("samples_per_day must be 1 or 24")
    if name not in VARIABLE_DIRS:
        raise ValueError(f"Unknown variable: {name}")
    folder = VARIABLE_DIRS[name]
    period = f"{start_year}-{end_year}"
    aliases = ("PRESS", "Pressure") if name == "Pressure" else (name,)
    suffix = "hourly" if samples_per_day == 24 else "grouped"
    return [Path(root) / base / folder / pattern.format(name=alias, period=period, suffix=suffix)
            for base in ("DATA", "") for alias in aliases
            for pattern in ("{name}_{period}_{suffix}.npy", "{name}_{suffix}_{period}.npy")]


def hourly_field_paths(root, name, start_year, end_year, *, first_date=None, last_date=None):
    """Resolve annual hourly NPY files in chronological order, or a legacy period file.

    ``start_year`` and ``end_year`` define a half-open calendar-year interval.
    Optional inclusive endpoint dates restrict the required input years. When
    the first requested day is January 1 inside the period, also include the
    previous annual file if available for the one-hour boundary transition.
    Annual files take priority; missing years are never silently skipped or
    filled using a mixture of annual and legacy files for one variable.
    """
    begin, end = date(start_year, 1, 1), date(end_year, 1, 1)
    left = date.fromisoformat(str(first_date)) if first_date is not None else begin
    right = date.fromisoformat(str(last_date)) if last_date is not None else end - timedelta(days=1)
    if not begin <= left <= right < end:
        raise ValueError(f"Hourly coefficient dates {left}..{right} outside {begin}..{end} (exclusive)")

    def find_year(year):
        """Find the existing annual file in the supported naming layouts."""
        candidates = field_candidates(root, name, year, year + 1, samples_per_day=24)
        return next((p.resolve() for p in candidates if p.is_file()), None)

    years = range(left.year, right.year + 1)
    annual = {year: find_year(year) for year in years}
    if not any(annual.values()):
        legacy = next((p.resolve() for p in field_candidates(
            root, name, start_year, end_year, samples_per_day=24) if p.is_file()), None)
        if legacy is not None:
            return (legacy,)
    missing = [year for year, path in annual.items() if path is None]
    if missing:
        raise FileNotFoundError(f"Missing annual hourly NPY for {name}: years {missing}. "
                                "Convert these years or restrict coefficient_first_date/last_date.")
    paths = list(annual.values())
    if left.year > start_year and left.month == 1 and left.day == 1:
        previous = find_year(left.year - 1)
        if previous is not None:
            paths.insert(0, previous)
    return tuple(paths)


def read_field_timestamps(root, path, *, samples_per_day=24, return_metadata=False):
    """Read the actual timestamp index of a converted hourly array; never infer it."""
    if samples_per_day != 24:
        raise ValueError("Explicit hourly metadata is required here")
    path = Path(path)
    metadata_root = Path(root) / "DATA" / "ERA5_metadata"
    matches = []
    for meta in metadata_root.glob("ERA5_*_hourly_metadata.json"):
        report = json.loads(meta.read_text(encoding="utf-8"))
        declared = [v.get("path", "") for v in report.get("variables", {}).values()]
        declared.append(report.get("flux_sum") or "")
        if path.name not in [str(v).replace("\\", "/").split("/")[-1] for v in declared]:
            continue
        label = meta.name.removesuffix("_metadata.json")
        raw = np.load(metadata_root / f"{label}_dates.npy", allow_pickle=False)
        if (raw.dtype != np.dtype("datetime64[h]") or raw.ndim != 1 or len(raw) < 2 or
                np.isnat(raw).any() or np.any(np.diff(raw) != np.timedelta64(1, "h")) or
                report.get("output_samples_per_day") != 24 or report.get("n_observations") != len(raw) or
                report.get("actual_first_timestamp") != str(raw[0]) or report.get("actual_last_timestamp") != str(raw[-1])):
            raise ValueError(f"Invalid hourly timestamp metadata: {meta}")
        lat = np.load(metadata_root / f"{label}_latitudes.npy", allow_pickle=False)
        lon = np.load(metadata_root / f"{label}_longitudes.npy", allow_pickle=False)
        expected_lat = 80.0 - 0.5 * np.arange(GRID_SHAPE[0])[:, None]
        expected_lon = -90.0 + 0.5 * np.arange(GRID_SHAPE[1])[None, :]
        if (lat.shape != GRID_SHAPE or lon.shape != GRID_SHAPE or
                not np.allclose(lat, expected_lat, atol=1e-5, rtol=0) or
                not np.allclose((lon - expected_lon + 180) % 360 - 180, 0, atol=1e-5, rtol=0)):
            raise ValueError(f"Hourly grid does not match project mask: {meta}")
        matches.append((raw, report))
    if len(matches) != 1:
        raise ValueError(f"Expected one hourly metadata manifest for {path.name}, got {len(matches)}")
    return matches[0] if return_metadata else matches[0][0]


def load_field(files_path_prefix, name, start_year, end_year, spatial_shape=GRID_SHAPE, *, samples_per_day=1):
    """Return a named field as (time, height, width) without copying unnecessarily.

    Parameters
    ----------
    files_path_prefix : str or Path
        Data root directory.
    name : str
        Variable identifier.
    start_year, end_year : int
        Period used by existing array filenames.
    spatial_shape : tuple of int
        Expected spatial grid size.

    Returns
    -------
    numpy.ndarray
        Chronologically ordered field with shape (T, H, W).
    """
    from Coefficients.common import coerce_series

    candidates = field_candidates(files_path_prefix, name, start_year, end_year, samples_per_day=samples_per_day)
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError("Missing %s (%s-%s); checked %s" %
                                (name, start_year, end_year, ", ".join(map(str, candidates))))
    # print("Loading:", path.resolve())
    # print("File size:", path.stat().st_size)
    #
    # with open(path, "rb") as f:
    #     print("Header:", f.read(16))
    return coerce_series(np.load(path, mmap_mode="r", allow_pickle=False), spatial_shape)


def load_spectral_field(files_path_prefix, name, start_year, end_year, spatial_shape=GRID_SHAPE):
    """Load a field as (space, time) for the existing spectral estimators.

    Parameters
    ----------
    files_path_prefix : str or Path
        Data root directory.
    name : str
        Variable identifier.
    start_year, end_year : int
        Requested period.
    spatial_shape : tuple of int
        Grid shape.

    Returns
    -------
    numpy.ndarray
        Field with shape (H * W, T).
    """
    return load_field(files_path_prefix, name, start_year, end_year, spatial_shape).reshape(
        -1, *spatial_shape).reshape((-1, int(np.prod(spatial_shape)))).T


def start_label(start_year, samples_per_day=1):
    """Return the one-based observation index of January 1 in start_year.

    Parameters
    ----------
    start_year : int
        Calendar year.

    Returns
    -------
    int
        One-based index relative to 1979-01-01.
    """
    if samples_per_day not in (1, 24):
        raise ValueError("samples_per_day must be 1 or 24")
    return (date(start_year, 1, 1) - BASE_DATE).days * samples_per_day + 1


def dates_from_labels(first_label, count, convention="end"):
    """Generate calendar dates for coefficient or spectral transition labels.

    Parameters
    ----------
    first_label : int
        First absolute one-based transition label.
    count : int
        Number of consecutive transitions.
    convention : {'end', 'start'}
        The A/B estimator uses the endpoint; spectra use the start point.

    Returns
    -------
    list of datetime.date
        One date per transition.
    """
    if convention not in ("end", "start") or first_label < 1 or count < 0:
        raise ValueError("Invalid labeling convention, label, or count")
    return [BASE_DATE + timedelta(days=first_label + i - 1) for i in range(count)]
