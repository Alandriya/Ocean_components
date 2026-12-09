"""Regression tests for annual hourly coefficient sources and year boundaries."""

import json
from pathlib import Path

import numpy as np
import pytest

from Coefficients import parallel
from Data_processing.io import GRID_SHAPE, hourly_field_paths

NAMES = ("sensible", "latent")
GRIB_NAMES = ("avg_ishf", "avg_slhtf")


def _write_fields(root, period, stamps, arrays):
    """Write converter-compatible Fortran-order maps and hourly metadata."""
    folder = root / "DATA" / "Fluxes"
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for name, array in zip(NAMES, arrays):
        path = folder / f"{name}_{period}_hourly.npy"
        np.save(path, np.asfortranarray(array.reshape(len(stamps), -1).T))
        files.append(path)
    directory = root / "DATA" / "ERA5_metadata"
    directory.mkdir(parents=True, exist_ok=True)
    label = f"ERA5_{period}_avg_ishf_avg_slhtf_hourly"
    np.save(directory / f"{label}_dates.npy", stamps)
    np.save(directory / f"{label}_latitudes.npy", np.broadcast_to(
        80 - .5 * np.arange(GRID_SHAPE[0])[:, None], GRID_SHAPE))
    np.save(directory / f"{label}_longitudes.npy", np.broadcast_to(
        -90 + .5 * np.arange(GRID_SHAPE[1])[None, :], GRID_SHAPE))
    report = {"variables": {name: {"path": str(path), "output_units": "W m-2"}
                            for name, path in zip(GRIB_NAMES, files)},
              "output_samples_per_day": 24, "n_observations": len(stamps),
              "actual_first_timestamp": str(stamps[0]), "actual_last_timestamp": str(stamps[-1])}
    (directory / f"{label}_metadata.json").write_text(json.dumps(report), encoding="utf-8")
    return files


def _sample_arrays(n=4):
    """Construct distinct deterministic hourly maps with a small ocean mask."""
    rng = np.random.default_rng(42)
    values = tuple(rng.normal(size=(n, *GRID_SHAPE)).astype(np.float32) for _ in NAMES)
    mask = np.zeros(GRID_SHAPE, dtype=bool)
    mask[:3, :4] = True
    return values, mask


def _run(root, files, mask, **kwargs):
    """Run the actual parallel coefficient entry point on the small fixture."""
    options = dict(files_path_prefix=root, source_files=files, mask=mask, names=NAMES,
                   start_year=1979, end_year=1981, start_index=1,
                   samples_per_day=24, methods=("np", "sp"), n_bins=1,
                   n_bins_2d=1, n_components=1, n_init=1, parallel_workers=1,
                   chunk_transitions=2, run_1d=True, run_2d=True,
                   delete_daily_after_collect=True)
    options.update(kwargs)
    return parallel.run_parallel_period(**options)


@pytest.mark.parametrize("workers", [1, 2])
def test_annual_coefficients_equal_legacy(tmp_path, workers):
    """NP/SP scalar and bivariate results include exactly one cross-year increment."""
    stamps = np.arange(np.datetime64("1979-12-31T22", "h"),
                       np.datetime64("1980-01-01T02", "h"))
    arrays, mask = _sample_arrays()
    annual, legacy = tmp_path / "annual", tmp_path / "legacy"
    _write_fields(annual, "1979-1980", stamps[:2], [a[:2] for a in arrays])
    _write_fields(annual, "1980-1981", stamps[2:], [a[2:] for a in arrays])
    single = _write_fields(legacy, "1979-1981", stamps, arrays)
    series = [hourly_field_paths(annual, name, 1979, 1981) for name in NAMES]
    actual = _run(annual, series, mask, parallel_workers=workers)
    expected = _run(legacy, single, mask)
    assert len(actual) == 6 and actual.keys() == expected.keys()
    first = int((stamps[1] - np.datetime64("1979-01-01T00", "h")) / np.timedelta64(1, "h")) + 1
    for key in actual:
        for field in actual[key]:
            path = actual[key][field]
            assert path.name == f"{field}_{first}-{first+2}.npy"
            assert "1979-1981_hourly" in path.parts
            np.testing.assert_allclose(np.load(path), np.load(expected[key][field]),
                                       rtol=0, atol=0, equal_nan=True)
    # The second run must reuse the collected outputs without recreating daily files.
    mtimes = {path: path.stat().st_mtime_ns for fields in actual.values() for path in fields.values()}
    assert _run(annual, series, mask, parallel_workers=workers) == actual
    assert all(path.stat().st_mtime_ns == stamp for path, stamp in mtimes.items())


def test_selected_january_first_retains_previous_hour(tmp_path):
    """A selected January day uses 31 December 23 UTC as its initial observation."""
    stamps = np.arange(np.datetime64("1979-12-31T22", "h"),
                       np.datetime64("1980-01-02T00", "h"))
    arrays, mask = _sample_arrays(len(stamps))
    _write_fields(tmp_path, "1979-1980", stamps[:2], [a[:2] for a in arrays])
    _write_fields(tmp_path, "1980-1981", stamps[2:], [a[2:] for a in arrays])
    series = [hourly_field_paths(tmp_path, n, 1979, 1989, first_date="1980-01-01",
                                 last_date="1980-01-01") for n in NAMES]
    assert all(len(s) == 2 for s in series)
    result = _run(tmp_path, series, mask, end_year=1989, methods=("np",),
                  first_date="1980-01-01", last_date="1980-01-01", run_1d=False)
    a = result["2d/np"]["A"]
    assert a.name == "A_8761-8784.npy"
    got = np.load(a, mmap_mode="r")
    assert got.shape == (24, 2, *GRID_SHAPE)
    for j in range(2):
        expected = np.mean((arrays[j][2] - arrays[j][1])[mask].astype(np.float64)) * 24
        np.testing.assert_allclose(got[0, j][mask], expected, atol=2e-6)


@pytest.mark.parametrize("shift", [-1, 1])
def test_gap_or_overlap_is_rejected(tmp_path, shift):
    """Do not estimate transitions across missing or duplicated boundary timestamps."""
    stamps = np.arange(np.datetime64("1979-12-31T22", "h"),
                       np.datetime64("1980-01-01T02", "h"))
    arrays, mask = _sample_arrays()
    _write_fields(tmp_path, "1979-1980", stamps[:2], [a[:2] for a in arrays])
    _write_fields(tmp_path, "1980-1981", stamps[2:] + np.timedelta64(shift, "h"),
                  [a[2:] for a in arrays])
    series = [hourly_field_paths(tmp_path, n, 1979, 1981) for n in NAMES]
    with pytest.raises(ValueError, match="gap or overlap"):
        _run(tmp_path, series, mask)
    assert not (tmp_path / "Coefficients").exists()


def test_missing_year_and_legacy_discovery(tmp_path):
    """Annual discovery is chronological, rejects missing years and retains legacy fallback."""
    folder = tmp_path / "DATA" / "Fluxes"
    folder.mkdir(parents=True)
    annual = folder / "sensible_1979-1980_hourly.npy"
    legacy = folder / "sensible_1979-1989_hourly.npy"
    legacy.touch()
    assert hourly_field_paths(tmp_path, "sensible", 1979, 1989) == (legacy,)
    annual.touch()
    with pytest.raises(FileNotFoundError, match="1980"):
        hourly_field_paths(tmp_path, "sensible", 1979, 1989)
    assert hourly_field_paths(tmp_path, "sensible", 1979, 1989,
                              last_date="1979-12-31") == (annual,)


def test_segmented_views_do_not_join_whole_years():
    """Only a two-observation array is copied at an isolated file boundary."""
    a = np.arange(60).reshape(10, 2, 3)
    b = a + 100
    series = parallel._SegmentedSeries([a, b]).view(3, 18)
    assert series.shape == (15, 2, 3)
    assert np.shares_memory(series[:7], a)
    blocks = list(parallel._transition_blocks(1, len(series), series))
    assert blocks == [(1, 7), (7, 8), (8, 15)]
    np.testing.assert_array_equal(series[6:8], np.stack([a[-1], b[0]]))


def test_main_discovers_selected_years(tmp_path, monkeypatch):
    """The actual coefficients task resolves annual paths without requesting unused years."""
    import main

    folder = tmp_path / "DATA" / "Fluxes"
    folder.mkdir(parents=True)
    for name in NAMES:
        (folder / f"{name}_1980-1981_hourly.npy").touch()
    captured = {}

    def collect_settings(**kwargs):
        """Capture the arguments passed to the actual parallel coefficient entry point."""
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(main, "run_parallel_period", collect_settings)
    result = main.run_selected_task(
        "coefficients", files_path_prefix=tmp_path, names=NAMES,
        start_year=1979, end_year=1989, samples_per_day=24,
        coefficient_first_date="1980-02-29", coefficient_last_date="1980-02-29",
        diagnostic_only=False, mask=np.ones(GRID_SHAPE, bool),
        n_bins=1, n_bins_2d=1, n_components=1, n_init=1, chunk_transitions=2,
        run_1d=True, run_2d=True, overwrite=False, dt=1.0,
    )
    assert result == captured
    assert captured["source_files"] == [(str(folder / f"{n}_1980-1981_hourly.npy"),) for n in NAMES]
    assert captured["dt"] == 1 / 24
    assert captured["first_date"] == captured["last_date"] == "1980-02-29"


def test_daily_single_file_inputs_still_run(tmp_path):
    """Daily NP/SP scalar and pair workflows continue to use their existing paths."""
    arrays, mask = _sample_arrays()
    files = []
    for name, array in zip(NAMES, arrays):
        path = tmp_path / f"{name}_grouped.npy"
        np.save(path, array)
        files.append(path)
    result = _run(tmp_path, files, mask, samples_per_day=1)
    assert len(result) == 6
    for fields in result.values():
        for field, path in fields.items():
            assert path.name == f"{field}_2-4.npy"
            assert "1979-1981" in path.parts
            assert np.load(path, mmap_mode="r").shape[0] == 3
