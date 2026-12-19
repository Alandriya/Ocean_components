"""Regression tests for stationary 2D Fokker-Planck plotting."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    """Load module for the test fokker planck 2d plots workflow."""
    spec = importlib.util.spec_from_file_location(
        "fp2d_plots_under_test",
        ROOT / "Plotting" / "fokker_planck_2d_plots.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_result(path, n, shift=0.0):
    """Compute synthetic result for test fokker planck 2d plots from ``path``, ``n``, ``shift``."""
    edges = np.linspace(-5.0, 5.0, n + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    xx, yy = np.meshgrid(centers, centers, indexing="ij")
    empirical = np.exp(-0.5 * (xx**2 + yy**2))
    empirical /= empirical.sum()
    stationary = np.exp(
        -0.5 * ((xx - shift) ** 2 + (yy + 0.5 * shift) ** 2)
    )
    stationary /= stationary.sum()
    area = (edges[1] - edges[0]) ** 2
    domain = np.ones((n, n), dtype=bool)

    np.savez_compressed(
        path,
        x_edges=edges,
        y_edges=edges,
        x_centers=centers,
        y_centers=centers,
        domain_mask=domain,
        stationary_mass=stationary,
        stationary_density=stationary / area,
        empirical_mass_conditioned=empirical,
        empirical_density_conditioned=empirical / area,
    )


def test_marginals_are_normalized():
    """Verify that marginals are normalized."""
    module = _load_module()
    mass = np.ones((5, 7), dtype=float)
    x_edges = np.linspace(0.0, 5.0, 6)
    y_edges = np.linspace(0.0, 14.0, 8)
    px, py = module._marginals(mass, x_edges, y_edges)
    assert np.isclose(np.sum(px * np.diff(x_edges)), 1.0)
    assert np.isclose(np.sum(py * np.diff(y_edges)), 1.0)


def test_comparison_plot_writes_both_figures(tmp_path):
    """Verify that comparison plot writes both figures."""
    module = _load_module()
    source = tmp_path / "stationary.npz"
    _synthetic_result(source, 20, shift=0.3)

    comparison, marginals = module.plot_fp2d_stationary_comparison(
        tmp_path,
        1979,
        2026,
        stationary_file=source,
        bins=(20, 20),
        dpi=80,
    )

    assert comparison.is_file() and comparison.stat().st_size > 1000
    assert marginals.is_file() and marginals.stat().st_size > 1000


def test_grid_convergence_writes_summary(tmp_path):
    """Verify that grid convergence writes summary."""
    module = _load_module()
    files = {}
    for resolution, shift in ((20, 0.5), (30, 0.3), (40, 0.1)):
        source = tmp_path / f"{resolution}.npz"
        _synthetic_result(source, resolution, shift=shift)
        files[resolution] = source

    figure, summary = module.plot_fp2d_grid_convergence(
        tmp_path,
        1979,
        2026,
        resolutions=(20, 30, 40),
        stationary_files=files,
        common_resolution=200,
        dpi=80,
    )

    assert figure.is_file() and figure.stat().st_size > 1000
    data = json.loads(summary.read_text())
    assert set(data["moments"]) == {"20", "30", "40"}
    assert "20x20_vs_30x30" in data["pairwise_stationary_distances"]
    assert "30x30_vs_40x40" in data["pairwise_stationary_distances"]


def test_relative_difference_masks_low_empirical_density(tmp_path):
    """Verify that relative difference masks low empirical density."""
    module = _load_module()
    source = tmp_path / "stationary.npz"
    _synthetic_result(source, 20, shift=0.2)
    result = module._load_stationary_result(source)
    _empirical, _fp, _difference, relative, threshold = (
        module._comparison_fields(result, 0.5)
    )
    assert threshold > 0.0
    assert np.isnan(relative).any()
    assert np.isfinite(relative).any()


def test_copula_cell_integrals_on_asymmetric_nonuniform_grid():
    """Verify exact bilinear integration, orientation, and zero extension."""
    from Functional.copula import integrate_copula_on_fp2d_grid

    x = np.array([0., 0.1, 0.8, 2.])
    y = np.array([-1., 0.5, 3.])
    xe = np.array([-1., 0.3, 1.1, 2.5])
    ye = np.array([-2., 0., 0.7, 2., 3.5])
    # Strictly positive separable bilinear function; x and y differ.
    pdf = (3 + y[:, None]) * (1 + 2*x[None, :])
    mass, total = integrate_copula_on_fp2d_grid(x, y, pdf, xe, ye)
    xx = np.clip(xe, x[0], x[-1])
    yy = np.clip(ye, y[0], y[-1])
    expected = np.outer(np.diff(xx + xx**2), np.diff(3*yy + yy**2/2))
    np.testing.assert_allclose(total, expected.sum())
    np.testing.assert_allclose(mass, expected/expected.sum(), atol=1e-14)
    assert mass.shape == (3, 4)
    assert np.isclose(mass.sum(), 1)


def test_copula_fp2d_common_domain_comparison(tmp_path):
    """Check all six models, legacy Student reconstruction, and both languages."""
    import csv
    from Functional.copula import compare_copula_fp2d, integrate_copula_on_fp2d_grid
    from Plotting.fokker_planck_2d_plots import plot_fp2d_copula_comparison

    x = np.linspace(-350, 350, 151)
    y = np.linspace(-900, 350, 201)
    xe, ye = np.linspace(-160, 150, 15), np.linspace(-420, 120, 19)
    xx, yy = np.meshgrid(x, y)
    pdf = np.exp(-0.5*((xx+10)/36)**2 - 0.5*((yy+90)/73)**2)
    pdf /= np.trapezoid(np.trapezoid(pdf, x, axis=1), y)
    gaussian = np.exp(-0.5*((xx-2)/42)**2 - 0.5*((yy+75)/84)**2)
    bernstein = np.exp(-0.5*((xx+14)/40)**2 - 0.5*((yy+96)/80)**2)
    bernstein /= np.trapezoid(np.trapezoid(bernstein, x, axis=1), y)
    copula = tmp_path / "Functional/Copulas/sensible-latent_1979-2026.npz"
    copula.parent.mkdir(parents=True)
    np.savez_compressed(copula, x1=x, x2=y, joint_gaussian=gaussian,
                        joint_checkerboard=pdf, joint_bernstein=bernstein)
    copula.with_suffix(".json").write_text(json.dumps({"student_t_rho": 0.2, "student_t_df": 5}))
    raw, _ = integrate_copula_on_fp2d_grid(x, y, pdf, xe, ye)
    domain = np.ones(raw.shape, dtype=bool)
    domain[0, :] = False
    domain[:, -1] = False
    domain[3, 5] = False
    empirical = np.where(domain, raw, 0.)
    empirical /= empirical.sum()
    stationary = empirical[::-1].copy()
    stationary[~domain] = 0.
    stationary /= stationary.sum()
    fp = tmp_path / ("Functional/FokkerPlanck2D/Stationary/"
                     "sensible-latent_1979-2026_sp_14x18_stationary_wide_stencil.npz")
    fp.parent.mkdir(parents=True)
    np.savez_compressed(fp, x_edges=xe, y_edges=ye, domain_mask=domain,
                        empirical_mass_conditioned=empirical, stationary_mass=stationary)
    before = [p.read_bytes() for p in (copula, copula.with_suffix(".json"), fp)]
    output = compare_copula_fp2d(tmp_path, 1979, 2026, bins=(14, 18))
    with np.load(output/"comparison.npz") as data:
        for key in ("empirical", "fp2d", "gaussian", "student_t", "checkerboard", "bernstein"):
            mass = data[f"mass_{key}"]
            assert mass.shape == (14, 18)
            assert np.isclose(mass.sum(), 1.)
            assert np.all(mass[~domain] == 0)
            assert np.all(mass >= 0)
        np.testing.assert_allclose(data["mass_checkerboard"], empirical, atol=1e-14)
    with (output/"distances.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 15
    direct = next(r for r in rows if r["model_a"] == "empirical" and r["model_b"] == "fp2d")
    np.testing.assert_allclose(float(direct["total_variation_distance"]),
                               0.5*np.abs(empirical-stationary).sum())
    np.testing.assert_allclose(float(direct["hellinger_distance"]),
                               np.sqrt(0.5*((np.sqrt(empirical)-np.sqrt(stationary))**2).sum()))
    identical = next(r for r in rows if r["model_a"] == "empirical" and r["model_b"] == "checkerboard")
    assert float(identical["total_variation_distance"]) < 1e-12
    assert float(identical["hellinger_distance"]) < 1e-12
    for row in rows:
        assert 0 <= float(row["total_variation_distance"]) <= 1 + 1e-12
        assert 0 <= float(row["hellinger_distance"]) <= 1 + 1e-12
    report = json.loads((output/"summary.json").read_text())
    np.testing.assert_allclose(report["copula_mass_before_conditioning"]["checkerboard"]
                               ["mass_in_solver_domain"], raw[domain].sum())
    assert "reconstructed" in report["sources"]["student_t"]
    from unittest.mock import patch
    from Plotting import hybrid_stationary_plots as hybrid_plots
    from matplotlib.figure import Figure

    def fake_hybrid(root, name, *args, **kwargs):
        """Supply a normalized hybrid fixture on a wide physical grid."""
        grid = np.linspace(-1000, 400, 701)
        center, width = (-10, 30) if name == "sensible" else (-90, 70)
        pdf = np.exp(-0.5*((grid-center)/width)**2)
        pdf /= np.trapezoid(pdf, grid)
        info = {"left": {"tail_start": center-3*width, "anchor": center-2*width},
                "right": {"anchor": center+2*width, "tail_start": center+3*width}}
        return grid, pdf, np.zeros_like(grid), info, Path("hybrid.npz")

    def fake_hist(root, name, *args, **kwargs):
        """Supply a diagnostic histogram on the original configured range."""
        edges = np.linspace(*kwargs["value_range"], 101)
        centers = (edges[:-1]+edges[1:])/2
        center, width = (-10, 30) if name == "sensible" else (-90, 70)
        density = np.exp(-0.5*((centers-center)/width)**2)
        density /= (density*np.diff(edges)).sum()
        return density, edges, Path("hist.npz")

    actual_savefig = Figure.savefig
    seen = []

    def record_figure(fig, path, *args, **kwargs):
        """Check plot contents, normalization, labels and display bounds."""
        path = Path(path)
        if path.name.startswith("marginal_"):
            ax = fig.axes[0]
            assert len(ax.patches) == 2  # filled histogram and 2D FP stairs
            assert len(ax.get_legend().get_texts()) == 7
            labels = {line.get_label(): line for line in ax.lines}
            sensible = "marginal_sensible_" in path.name
            np.testing.assert_array_equal(ax.get_xlim(),
                                          (-150, 150) if sensible else (-400, 100))
            assert "Gaussian copula marginal" not in labels
            assert "Student-t copula marginal" not in labels
            for label, saved_pdf in (("Checkerboard copula marginal", pdf),
                                      ("Bernstein copula marginal", bernstein)):
                line = labels[label]
                expected = np.trapezoid(saved_pdf, y, axis=0) if sensible else np.trapezoid(saved_pdf, x, axis=1)
                np.testing.assert_allclose(line.get_xdata(), x if sensible else y)
                np.testing.assert_allclose(line.get_ydata(), expected)
            if path.name.endswith("_ru.png"):
                assert ax.get_xlabel().startswith("Явный поток" if sensible else "Скрытый поток")
            fig.canvas.draw()
            bbox = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
            assert ax.bbox.contains(bbox.x0, bbox.y0) and ax.bbox.contains(bbox.x1, bbox.y1)
            for label in ax.get_legend().get_texts():
                tb = label.get_window_extent(fig.canvas.get_renderer())
                assert bbox.contains(tb.x0, tb.y0) and bbox.contains(tb.x1, tb.y1)
        elif path.name.startswith("joint_densities"):
            assert len(fig.axes) == 5  # four density axes and a shared color bar
            for ax in fig.axes[:4]:
                assert "Gaussian" not in ax.get_title() and "Student" not in ax.get_title()
                np.testing.assert_array_equal(ax.get_xlim(), (-100, 100))
                np.testing.assert_array_equal(ax.get_ylim(), (-350, 50))
        elif path.name.startswith("joint_contour_overlay"):
            assert len(fig.legends[0].get_texts()) == 4
        seen.append(path.name)
        return actual_savefig(fig, path, *args, **kwargs)

    with patch.object(hybrid_plots, "build_hybrid_density", fake_hybrid), \
         patch.object(hybrid_plots, "_observed_histogram", fake_hist), \
         patch.object(Figure, "savefig", record_figure):
        for language in ("ru", "en"):
            paths = plot_fp2d_copula_comparison(tmp_path, 1979, 2026, bins=(14,18),
                                                 language=language, dpi=100)
            assert len(paths) == 4
            assert all(path.is_file() and path.stat().st_size > 1000 for path in paths)
    assert len(seen) == 8
    assert before == [p.read_bytes() for p in (copula, copula.with_suffix(".json"), fp)]


def test_copula_grid_outside_support_has_zero_mass():
    """Check that the projection never extrapolates a PDF beyond cached nodes."""
    from Functional.copula import integrate_copula_on_fp2d_grid
    nodes = np.array([0., 1., 2.])
    mass, total = integrate_copula_on_fp2d_grid(nodes, nodes, np.ones((3,3)),
                                               [3,4], [0,2])
    assert total == 4
    np.testing.assert_array_equal(mass, 0)
