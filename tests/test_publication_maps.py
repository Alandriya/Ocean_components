"""Regression tests for publication variable maps and shared climatology scales."""
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from PIL import Image

from Data_processing.mean_year import mean_year_paths
from Plotting import map_workflows as maps
from Plotting.language import plot_language_context


def test_pressure_contrast_and_publication_names(tmp_path, monkeypatch):
    """Check the actual Jan 1 field, panel titles, percentile scale and WebP export."""
    day = (date(2026, 1, 1) - date(2025, 1, 1)).days
    pressure = np.linspace(99000., 103000., 100).reshape(10, 10)
    pressure[0, 0] = np.nan
    pressure[0, 1] = 90000.
    pressure[0, 2] = 110000.
    data = np.broadcast_to(pressure, (day + 1, 10, 10))
    monkeypatch.setattr(maps, "load_field", lambda root, name, begin, end:
                        data if name == "Pressure" else np.zeros_like(data))
    original_save = maps.save_figure
    recorded = []

    def capture(fig, filename, **kwargs):
        """Inspect the Matplotlib artists and write a real output image."""
        assert fig._suptitle is None
        axes = [ax for ax in fig.axes if ax.images]
        assert all(ax.get_title() for ax in axes)
        if len(axes) == 3:
            im = axes[-1].images[0]
            assert axes[-1].get_title() == "Атмосферное давление"
            assert im.cmap.name == "RdYlBu_r"
            np.testing.assert_allclose([im.norm.vmin, im.norm.vmax],
                                       np.nanpercentile(pressure, [2, 98]))
            np.testing.assert_allclose(im.get_array().filled(np.nan), pressure)
            assert im.colorbar.extend == "both"
        recorded.append([ax.get_title() for ax in axes])
        return original_save(fig, filename, **kwargs)

    monkeypatch.setattr(maps, "save_figure", capture)
    with plot_language_context("ru"):
        outputs = maps.plot_variables(tmp_path, 2025, 2027, start=day, stop=day + 1,
                                      image_format="webp")
    assert [p.name for p in outputs] == ["2026_00000_2d.webp", "2026_00000_3d.webp"]
    assert recorded[0] == ["Явный тепловой поток", "Скрытый тепловой поток"]
    assert recorded[1][:2] == ["Суммарный тепловой поток", "Температура поверхности моря"]
    for output in outputs:
        with Image.open(output) as image:
            assert image.format == "WEBP"


@pytest.mark.parametrize("name,category,pair,expected", [
    ("A", "Coefficients", ("sensible", "latent"), [(-12., 22.), (-12., 22.)]),
    ("A", "Coefficients", ("Flux", "Pressure"), [(-12., 5.), (2., 22.)]),
    ("B", "Coefficients", ("sensible", "latent"), [(-12., 22.), (-12., 22.)]),
    ("B_with_reg", "Coefficients", ("sensible", "latent"), [(-12., 22.), (-12., 22.)]),
    ("C", "Derived", ("Flux", "Pressure"), [(-1., 1.), (-1., 1.)]),
])
@pytest.mark.parametrize("video", [False, True])
def test_shared_mean_year_limits(tmp_path, monkeypatch, name, category, pair, expected, video):
    """Use a single scale for all shown dates and comparable coefficient channels."""
    identity = dict(pair=pair, method="sp", n_bins_2d=12)
    years = (1979, 2026)
    source, _ = mean_year_paths(tmp_path, category, name, years=years, **identity)
    source.parent.mkdir(parents=True)
    data = np.full((365, 2, 2, 2), np.nan)
    days = (0, 45, 104, 165, 226, 287)
    for i, index in enumerate(days):
        data[index, 0] = [[-12. + i, 5.], [np.nan, np.inf]]
        data[index, 1] = [[2., 12. + 2*i], [-np.inf, np.nan]]
    data[364] = 99999.  # Unplotted days must not wash out the displayed maps.
    np.save(source, data)
    seen = []

    def capture(fig, path, **kwargs):
        """Verify identical normalization, physical limits, and colorbar ticks."""
        assert bool(fig._suptitle) == video
        axes = [ax for ax in fig.axes if ax.images]
        assert len(axes) == 6
        norm = axes[0].images[0].norm
        ticks = axes[0].images[0].colorbar.get_ticks()
        if name in maps.INTEGER_COLORBAR_NAMES:
            desired = norm.inverse(np.linspace(0.0, 1.0, 7))
            expected_ticks = np.unique(np.clip(np.round(desired), np.ceil(norm.vmin), np.floor(norm.vmax)))
            np.testing.assert_array_equal(ticks, expected_ticks)
        if name in {"B", "B_with_reg"}:
            assert axes[0].images[0].cmap.name == "B_signed"
        for ax in axes:
            assert ax.images[0].norm is norm
            np.testing.assert_array_equal(ax.images[0].colorbar.get_ticks(), ticks)
        seen.append((norm.vmin, norm.vmax))
        return Path(path)

    monkeypatch.setattr(maps, "save_figure", capture)
    maps.plot_mean_year(tmp_path, category, name, *years, day_indices=days,
                        video_frames=video, **identity)
    assert seen == expected


def test_pressure_norm_degenerate_fields():
    """Constant and missing pressure fields must still have valid finite limits."""
    for data in (np.full((2, 2), np.nan), np.full((2, 2), 101325.)):
        norm = maps._pressure_norm(data)
        assert np.isfinite(norm.vmin) and np.isfinite(norm.vmax)
        assert norm.vmin < norm.vmax


def test_mixed_unit_diffusion_cross_channels_share_scale():
    """Both off-diagonal components have the same product units."""
    data = np.array([[[[1., 2.]], [[10., 20.]], [[-8., 4.]], [[-3., 9.]]]])
    norms = maps._mean_year_norms(data, "B", (0,), ("Flux", "Pressure"))
    assert [(n.vmin, n.vmax) for n in norms] == [(1., 2.), (10., 20.), (-8., 9.), (-8., 9.)]
    assert norms[2] is norms[3]


def test_main_plotter_selected_date(monkeypatch):
    """The shipped configuration indexes Jan 1, 2026 in the full saved period."""
    import main_plotter
    monkeypatch.setattr(main_plotter, "plot_variables", lambda *args, **kwargs: (args, kwargs))
    monkeypatch.setattr(main_plotter, "set_plot_language", lambda language: language)
    args, options = main_plotter.main()
    assert args[1:] == (1979, 2026)
    assert options["start"] == (date(2026, 1, 1) - date(1979, 1, 1)).days
    assert options["stop"] == options["start"] + 1
    assert options["video_frames"] is False
    assert options["image_format"] == "webp"


@pytest.mark.parametrize("name", ["B", "B_with_reg"])
def test_mean_year_diffusion_signed_contrast(name):
    """Negative cross terms cannot color small positive B values deep red."""
    data = np.array([[[[3., 60.]], [[4., 90.]], [[-90., 8.]], [[-40., 15.]]]])
    norms = maps._mean_year_norms(data, name, (0,), ("sensible", "latent"))
    assert all(norm is norms[0] for norm in norms)
    norm = norms[0]
    assert (norm.vmin, norm.vmax) == (-90., 90.)
    cmap = maps._mean_year_cmap(name, norm)
    np.testing.assert_allclose(cmap(norm(0.))[:3], (1., 1., 1.), atol=0.005)
    low, high = np.array(cmap(norm(np.array([3., 60.]))))[:, :3]
    assert min(low) > 0.6
    assert np.linalg.norm(low - high) > 0.5
    assert np.all(np.diff(norm(np.linspace(-90., 90., 101))) > 0)
    np.testing.assert_allclose(norm.inverse(norm(np.array([-90., -9., 0., 3., 90.]))),
                               [-90., -9., 0., 3., 90.], atol=1e-10)


@pytest.mark.parametrize("bounds,cmap_name", [
    ((3., 61.), "Reds"),
    ((-61., -3.), "Blues_r"),
    ((-2., -2.), "Blues_r"),
    ((0., 0.), "Reds"),
])
def test_one_signed_diffusion_scales(bounds, cmap_name):
    """One-signed and constant diffusion fields retain a valid matching palette."""
    norm = maps._mean_year_norm(np.array([[bounds[0], bounds[1]]]), "B", (0,))
    assert norm.vmin <= bounds[0] <= bounds[1] <= norm.vmax
    if bounds[0] < bounds[1]:
        assert (norm.vmin, norm.vmax) == bounds
    assert maps._mean_year_cmap("B", norm) == cmap_name
    np.testing.assert_allclose(norm(norm.inverse(np.linspace(0., 1., 7))),
                               np.linspace(0., 1., 7), atol=1e-10)


def test_tiny_coefficient_range_uses_distinct_decimal_ticks():
    """Never force integer labels when the physical interval has none."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    norm = maps._mean_year_norm(np.array([[0.001, 0.009]]), "B", (0,))
    im = ax.imshow([[0.001, 0.009]], cmap=maps._mean_year_cmap("B", norm), norm=norm)
    cb = maps._add_colorbar(fig, ax, im, integer_ticks=True)
    fig.canvas.draw()
    ticks = cb.get_ticks()
    labels = [label.get_text() for label in cb.ax.get_yticklabels()]
    assert len(ticks) == len(set(labels)) == 7
    np.testing.assert_allclose(norm(ticks), np.linspace(0, 1, 7))
    plt.close(fig)
