"""Hourly map regression tests for annual sources, labels, derived maps and video."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from PIL import Image

from Data_processing.io import start_label
from Data_processing.hourly_maps import coefficient_directory, hourly_flux_blocks
from Plotting import map_workflows as maps, workflows
from Coefficients import derived_workflows as dw
from Coefficients.coefficients_cf import compute_c, compute_f, compute_fs

NAMES = ("sensible", "latent")


def _save_capture(records):
    """Build a figure-saving stub that records titles, paths, maps and color limits."""
    def capture(fig, path, **kwargs):
        """Capture rendered figure attributes instead of writing a PNG."""
        axes = [ax for ax in fig.axes if ax.images]
        records.append((fig._suptitle.get_text() if fig._suptitle else None,
                        Path(path), [np.asarray(ax.images[0].get_array()).copy() for ax in axes],
                        [(ax.images[0].norm.vmin, ax.images[0].norm.vmax) for ax in axes]))
        return Path(path)
    return capture


def _coefficient(root, name, first, data, *, begin=2026, end=2027):
    """Write a synthetic collected coefficient array with absolute endpoint labels."""
    parent = coefficient_directory(root, NAMES, 12, "sp", begin, end)
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / f"{name}_{first}-{first+len(data)-1}.npy"
    np.save(path, data)
    return path


@pytest.mark.parametrize("name,channels", [("A", 2), ("B", 4), ("B_with_reg", 4), ("C", 2), ("F", 0), ("FS", 2)])
def test_coefficient_hourly_title_and_path(tmp_path, monkeypatch, name, channels):
    """Verify hourly endpoint titles, output paths and fixed channel scales."""
    first = start_label(2026, 24) + 1
    shape = (4, channels, 3, 4) if channels else (4, 3, 4)
    _coefficient(tmp_path, name, first, np.arange(np.prod(shape)).reshape(shape) + 1.)
    if name == "B":
        _coefficient(tmp_path, "B_with_reg", first, np.full(shape, 999.))
    records = []
    monkeypatch.setattr(maps, "save_figure", _save_capture(records))
    maps.coefficient_frames(tmp_path, NAMES, 12, "sp", name, start=0, stop=5,
                            samples_per_day=24, start_year=2026, end_year=2027,
                            video_frames=True, style="original", step=2)
    assert [r[0] for r in records] == ["01.01.2026 02:00 UTC", "01.01.2026 04:00 UTC"]
    assert [r[1].name for r in records] == ["frame_2026-2027_bins12_00002.png", "frame_2026-2027_bins12_00004.png"]
    assert records[0][1].parent == tmp_path / f"Plots/Coefficients/{name}/sensible-latent/sp/hourly"
    assert records[0][3] == records[1][3]
    if name == "B":
        assert np.max(records[0][2]) < 999


def _annual_flux(root, year, dates, sensible, latent):
    """Write paired annual flux arrays and matching ERA5 metadata for a test grid."""
    directory = root / "DATA" / "Fluxes"
    directory.mkdir(parents=True, exist_ok=True)
    meta = root / "DATA" / "ERA5_metadata"
    meta.mkdir(parents=True, exist_ok=True)
    dates = np.array(dates, dtype="datetime64[h]")
    label = f"ERA5_{year}-{year+1}_avg_ishf_avg_slhtf_hourly"
    paths = []
    for name, data in zip(NAMES, (sensible, latent)):
        path = directory / f"{name}_{year}-{year+1}_hourly.npy"
        np.save(path, np.broadcast_to(np.array(data, np.float32), (161*181, len(dates))))
        paths.append(path)
    np.save(meta / f"{label}_dates.npy", dates)
    np.save(meta / f"{label}_latitudes.npy", np.broadcast_to(80-.5*np.arange(161)[:,None], (161,181)))
    np.save(meta / f"{label}_longitudes.npy", np.broadcast_to(-90+.5*np.arange(181)[None,:], (161,181)))
    (meta / f"{label}_metadata.json").write_text(json.dumps({
        "variables": {key: {"path": str(p), "output_units": "W m-2"}
                      for key, p in zip(("avg_ishf", "avg_slhtf"), paths)},
        "output_samples_per_day": 24, "n_observations": len(dates),
        "actual_first_timestamp": str(dates[0]), "actual_last_timestamp": str(dates[-1])}))


def test_flux_year_boundary_and_total(tmp_path, monkeypatch):
    """Check chronological frames and summed flux across a calendar-year boundary."""
    _annual_flux(tmp_path, 2024, ["2024-12-31T22", "2024-12-31T23"], [1,2], [3,4])
    _annual_flux(tmp_path, 2025, ["2025-01-01T00", "2025-01-01T01"], [5,6], [7,8])
    first = 366*24-2
    records = []
    monkeypatch.setattr(maps, "save_figure", _save_capture(records))
    maps.plot_variables(tmp_path, 2024, 2026, start=first, stop=first+4,
                        samples_per_day=24, video_frames=True)
    assert [r[0] for r in records] == ["31.12.2024 22:00 UTC", "31.12.2024 23:00 UTC",
                                      "01.01.2025 00:00 UTC", "01.01.2025 01:00 UTC"]
    assert [r[1].name for r in records] == [f"frame_2024-2026_{i:05d}.png" for i in range(first, first+4)]
    assert all(r[1].parent == tmp_path / "Plots/Variables/Heat-fluxes/hourly" for r in records)
    assert [r[2][2][0,0] for r in records] == [4,6,12,14]
    assert all(r[3] == records[0][3] for r in records)
    with pytest.raises(ValueError, match="coverage ends"):
        hourly_flux_blocks(tmp_path, 2024, 2026, start=first, stop=first+5)


def test_derived_hourly_formula_and_endpoint(tmp_path):
    """Compare rolling hourly C/F/FS with the original formulas and verify resumption."""
    first = start_label(2026, 24) + 1
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(8,2,3,4)), rng.normal(size=(8,4,3,4))
    _coefficient(tmp_path, "A", first, a)
    _coefficient(tmp_path, "B", first, b)
    mask = np.ones((3,4), bool)
    mask[0,0] = False
    kwargs = dict(start_year=2026, end_year=2027, correlation_hours=4, mean_hours=3, mask=mask)
    out = dw.run_hourly_cf(tmp_path, **kwargs)
    for name, width in [("C",4),("F",3),("FS",3)]:
        expected = []
        for i in range(len(a)-width+1):
            aw,bw = a[i:i+width],b[i:i+width]
            expected.append(compute_c(aw,bw,mask) if name=="C" else
                            (compute_f if name=="F" else compute_fs)(aw.mean(axis=0),bw.mean(axis=0),mask))
        np.testing.assert_array_equal(np.load(out[name]["path"]), np.stack(expected))
        assert out[name]["first_label"] == first+width-1
    assert dw.run_hourly_cf(tmp_path, **kwargs) == out


def test_hourly_video_missing_frames_and_real_encoder(tmp_path):
    """Reject incomplete frame sequences and encode ordered hourly frames with FFmpeg."""
    first = start_label(2026, 24)+1
    _coefficient(tmp_path, "A", first, np.ones((3,2,3,4)))
    parent = tmp_path / "Plots/Coefficients/A/sensible-latent/sp/hourly"
    parent.mkdir(parents=True)
    for i in (3,1):
        Image.new("RGB", (16,16), (i*50,0,0)).save(parent / f"frame_2026-2027_bins12_{i:05d}.png")
    kw = dict(samples_per_day=24, start_year=2026, end_year=2027, start=0, stop=4, video_frames=True)
    with pytest.raises(ValueError, match="sequence"):
        workflows.coefficient_video(tmp_path, NAMES, "sp", "A", **kw)
    Image.new("RGB", (16,16), (100,0,0)).save(parent / "frame_2026-2027_bins12_00002.png")
    # Deliberately incompatible unrelated frames must never enter this video.
    for name in ("plain_2026-2027_bins12_00002.png", "frame_2025-2026_bins12_00002.png",
                 "frame_2026-2027_bins15_00002.png"):
        Image.new("RGB", (32,32)).save(parent / name)
    out = workflows.coefficient_video(tmp_path, NAMES, "sp", "A", **kw)
    assert out.is_file() and out.stat().st_size > 0
    assert "hourly" in out.parts


def test_flux_video_selection(tmp_path, monkeypatch):
    """Verify the half-open hourly frame selection passed to the video encoder."""
    captured = []
    monkeypatch.setattr(workflows, "_encode_frames", lambda directory, target, **kw: captured.append((directory,target,kw)))
    workflows.flux_video(tmp_path, 2026, 2027, start=2, stop=10, step=3, video_frames=True)
    directory, target, kw = captured[0]
    assert list(kw["expected"]) == [2,5,8]
    assert directory == tmp_path / "Plots/Variables/Heat-fluxes/hourly"
    assert target.parent.name == "hourly"
    assert kw["prefix"] == "frame_2026-2027_"


def test_flux_incompatible_units(tmp_path):
    """Reject sensible and latent fields with incompatible output units."""
    _annual_flux(tmp_path, 2026, ["2026-01-01T00", "2026-01-01T01"], [1,2], [3,4])
    meta = next((tmp_path / "DATA/ERA5_metadata").glob("*.json"))
    report = json.loads(meta.read_text())
    report["variables"]["avg_slhtf"]["output_units"] = "J m-2"
    meta.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Incompatible hourly flux output units"):
        hourly_flux_blocks(tmp_path, 2026, 2027, start=0, stop=2)


@pytest.mark.parametrize("method", ["np", "sp"])
def test_main_hourly_cf_dispatch(tmp_path, method):
    """Run the existing main task on collected hourly A/B and verify the selected windows."""
    import main

    first = start_label(2026, 24) + 1
    rng = np.random.default_rng(42)
    a = rng.normal(size=(8, 2, 3, 4))
    b = rng.normal(size=(8, 4, 3, 4))
    parent = coefficient_directory(tmp_path, NAMES, 12, method, 2026, 2027)
    parent.mkdir(parents=True)
    for key, values in (("A", a), ("B", b)):
        np.save(parent / f"{key}_{first}-{first+len(values)-1}.npy", values)
    mask = np.ones((3, 4), dtype=bool)
    options = dict(files_path_prefix=tmp_path, names=NAMES, start_year=2026,
                   end_year=2027, samples_per_day=24, n_bins_2d=12,
                   method=method, mask=mask, overwrite=False,
                   correlation_window=14, mean_width=7, cf_correlation_hours=4,
                   cf_mean_hours=3, cf_first_hour=2, cf_last_hour=7, cf_resume=True)
    result = main.run_selected_task("derived_cf", **options)
    assert set(result) == {"C", "F", "FS"}
    for key, width in (("C", 4), ("F", 3), ("FS", 3)):
        expected = [dw._calculate(key, a[1:6], b[1:6], width, i, mask)
                    for i in range(5-width+1)]
        np.testing.assert_array_equal(np.load(result[key]["path"]), np.stack(expected))
        assert Path(result[key]["path"]).parent == parent
        assert result[key]["first_label"] == first + width
        assert result[key]["last_label"] == first + 5
    assert main.run_selected_task("derived_cf", **options) == result


def test_main_hourly_cf_default_windows(tmp_path, monkeypatch):
    """Convert daily window settings to hours unless explicit overrides are supplied."""
    import main

    calls = []

    def capture(*args, **kwargs):
        """Record the resolved hourly workflow arguments without opening any arrays."""
        calls.append(kwargs)
        return kwargs

    monkeypatch.setattr(dw, "run_hourly_cf", capture)
    options = dict(files_path_prefix=tmp_path, names=NAMES, start_year=2026,
                   end_year=2027, samples_per_day=24, n_bins_2d=12,
                   method="sp", mask=None, overwrite=False,
                   correlation_window=14, mean_width=7)
    main.run_selected_task("derived_cf", **options)
    main.run_selected_task("derived_cf", **dict(options, cf_correlation_hours=14,
                                               cf_mean_hours=7, cf_resume=False))
    assert (calls[0]["correlation_hours"], calls[0]["mean_hours"]) == (336, 168)
    assert (calls[1]["correlation_hours"], calls[1]["mean_hours"]) == (14, 7)
    assert calls[0]["resume"] is True and calls[1]["resume"] is False


def test_main_daily_cf_dispatch(tmp_path):
    """Keep the daily continuous-manifest workflow and its original window units."""
    import main

    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(5, 2, 3, 4)), rng.normal(size=(5, 4, 3, 4))
    mask = np.ones((3, 4), dtype=bool)
    parent = tmp_path / "Coefficients" / "continuous"
    parent.mkdir(parents=True)
    pa, pb = parent / "a.npy", parent / "b.npy"
    np.save(pa, a)
    np.save(pb, b)
    (parent / "manifest_sensible_latent_12.json").write_text(json.dumps({
        "first_label": 2, "methods": {"sp": {"A": str(pa), "B": str(pb)}}
    }), encoding="utf-8")
    result = main.run_selected_task(
        "derived_cf", files_path_prefix=tmp_path, names=NAMES,
        start_year=1979, end_year=1980, samples_per_day=1,
        n_bins_2d=12, method="sp", mask=mask, overwrite=False,
        correlation_window=4, mean_width=3, cf_correlation_hours=14, cf_mean_hours=7,
    )
    for key, width in (("C", 4), ("F", 3), ("FS", 3)):
        expected = [dw._calculate(key, a, b, width, i, mask) for i in range(5-width+1)]
        np.testing.assert_array_equal(np.load(result[key]["path"]), np.stack(expected))
        assert result[key]["first_label"] == width + 1
        assert result[key]["last_label"] == 6
        assert "continuous" in Path(result[key]["path"]).parts


def test_hourly_flux_decimal_colorbars_inside_canvas(tmp_path, monkeypatch):
    """Check small and large flux labels and fixed layout on the three-map figure."""
    _annual_flux(tmp_path, 2026, ["2026-01-01T00", "2026-01-01T01"],
                 [-1.e-12, 1.e-12], [-6500., 8000.])
    labels, positions = [], []

    def capture(fig, path, **kwargs):
        """Inspect the final renderer to ensure every decimal tick fits the canvas."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bars = [ax for ax in fig.axes if getattr(ax, "_colorbar", None) is not None]
        assert len(bars) == 3
        frame_labels = []
        for ax in bars:
            ticks = [tick for tick in ax.get_yticklabels() if tick.get_visible() and tick.get_text()]
            texts = [tick.get_text() for tick in ticks]
            assert len(set(texts)) == len(texts) > 1
            assert all("e" not in text.lower() for text in texts)
            assert all(tick.get_window_extent(renderer).x1 <= fig.bbox.x1 - 4 for tick in ticks)
            frame_labels.append(texts)
        labels.append(frame_labels)
        positions.append([ax.get_position().bounds for ax in fig.axes])
        return Path(path)

    monkeypatch.setattr(maps, "save_figure", capture)
    maps.plot_variables(tmp_path, 2026, 2027, start=0, stop=2, samples_per_day=24, video_frames=True)
    assert labels[0] == labels[1]
    np.testing.assert_allclose(positions[0], positions[1], rtol=0, atol=1e-10)
