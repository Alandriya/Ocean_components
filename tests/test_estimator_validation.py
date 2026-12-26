"""Regression tests for the dissertation coefficient-validation workflow."""
import csv
from datetime import date
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from Coefficients.estimator_validation import (estimate_point_transition,
    run_coefficient_validation, validate_era5, _weighted_transport, _w2_weighted)
from Data_processing.synthetic import validation_model


class EstimatorValidationTests(unittest.TestCase):
    """Test scalar moments, exact risk, paired tests, transport and restart."""

    def test_point_moments(self):
        """Check raw and centered midpoint moments against hand calculations."""
        prev = np.array([[[0.25, 0.25], [0.25, 0.25], [0.25, 0.25]]])
        curr = np.array([[[0.25, 0.25], [1.25, 1.25], [1.25, 1.25]]])
        edges = (np.array([0., 1., 2.]),) * 2
        a, raw, d = estimate_point_transition(prev, curr, np.ones((1, 3), bool), edges, 2, 1.)
        np.testing.assert_allclose(a, 2 / 3)
        np.testing.assert_allclose(raw, 2 / 3)
        np.testing.assert_allclose(d, 2 / 9)

    def test_weighted_transport(self):
        """Check a weighted optimum with unequal support sizes and known cost."""
        c = np.array([[0., 1., 4.], [4., 1., 0.]])
        cost, marginal_error = _weighted_transport(c, [0.75, 0.25], [0.5, 0.25, 0.25])
        self.assertAlmostEqual(cost, 0.25)
        self.assertLess(marginal_error, 1e-8)

    def test_wasserstein_coupling(self):
        """Check exact empirical mass in a small cell and a feasible label bound."""
        rng = np.random.default_rng(42)
        y = rng.normal(size=(11, 2))
        with threadpool_limits(limits=1):
            gm = GaussianMixture(n_components=3, covariance_type="full",
                                 random_state=42, reg_covar=1e-6).fit(y)
            bound = 2 * np.dot(gm.weights_, np.trace(gm.covariances_, axis1=1, axis2=2)) - 2e-6
            result = _w2_weighted(y, gm, rng, 128, 16, 32, 2, bound)
        self.assertEqual(result["sample_size"], len(y))
        self.assertEqual(result["w2_squared_empirical_compression_bound"], 0.)
        self.assertTrue(result["coupling_within_bound"])
        self.assertGreaterEqual(result["mixture_sample_size"], 48)
        self.assertLess(result["max_transport_marginal_error"], 1e-7)

    def test_coupled_model(self):
        """Check an example of cross-dependence, covariance PSD and exact bounds."""
        x = np.array([[1., 0.], [1., 1.], [0., 1.]])
        mean, d, lipschitz, variance = validation_model(x, 1., "coupled")
        np.testing.assert_allclose(mean[0], [-0.4, 0.65])
        self.assertNotEqual(mean[0, 0], mean[1, 0])
        self.assertNotEqual(d[0, 0, 0], d[1, 0, 0])
        self.assertTrue(np.all(np.linalg.eigvalsh(d) > 0))
        self.assertTrue(np.all(np.trace(d, axis1=-2, axis2=-1) <= variance))
        self.assertLessEqual(np.linalg.norm(mean[0] - mean[1]),
                             lipschitz * np.linalg.norm(x[0] - x[1]))

    def test_synthetic_and_era5(self):
        """Exercise both MC models and daily ERA5 route with real two-start EM."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            options = dict(mode="synthetic", bins=(2, 3, 4), reference_bin=3,
                           replicates=4, sp_every=1, synthetic_shape=(16, 16),
                           min_group_size=3, point_bins=8, n_components=2, n_init=2,
                           w2_cap=16, w2_points_per_component=16, w2_refine_per_component=32,
                           w2_repeats=2, output_dir=out)
            run_coefficient_validation(out, **options)
            for scenario in ("separable", "coupled"):
                target = out / f"synthetic_{scenario}"
                with (target / "synthetic_replicates.csv").open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 12)
                self.assertTrue(all(float(r["max_exact_minus_bound"]) <= 1e-12 for r in rows))
                self.assertTrue(all(int(r["sp_moment_mismatches"]) == 0 for r in rows))
                self.assertTrue(all(float(r["common_nodes"]) > 0 for r in rows))
                self.assertEqual(sum(int(r["sp_run"]) for r in rows), 12)
                self.assertTrue(all(float(r["mse_SP_D12"]) >= 0 for r in rows))
                with (target / "synthetic_w2.csv").open() as handle:
                    w2 = list(csv.DictReader(handle))
                self.assertTrue(all(r["coupling_within_bound"] == "True" for r in w2))
                with (target / "stat_tests.csv").open() as handle:
                    stats = list(csv.DictReader(handle))
                self.assertTrue(any(r["comparison"] == "SP N=2 vs SP N=3" for r in stats))
                self.assertTrue(any(r["metric"] == "mse_SP_D12" for r in stats))
                self.assertEqual(json.loads((target / "synthetic_checkpoint.json").read_text())["completed"], 4)
            before = (out / "synthetic_coupled" / "synthetic_summary.csv").read_bytes()
            run_coefficient_validation(out, **options)
            self.assertEqual(before, (out / "synthetic_coupled" / "synthetic_summary.csv").read_bytes())
            with self.assertRaisesRegex(ValueError, "Checkpoint settings differ"):
                run_coefficient_validation(out, **{**options, "n_init": 3})
            settings = json.loads((out / "synthetic_separable" / "synthetic_config.json").read_text())
            settings.update(era5_year=2025, months=[1], day_stride=15)
            rng = np.random.default_rng(42)
            fields = rng.normal(size=(32, 16, 16, 2))
            mask = np.ones((16, 16), bool)
            mask[0] = False
            fields[:, 0] = np.nan
            real = validate_era5(fields[..., 0], fields[..., 1], mask, date(2024, 12, 31), out, settings)
            self.assertEqual(len(real), 9)
            self.assertTrue(all(row["valid_nodes"] == 240 for row in real))
            self.assertTrue(all(row["rmse_A_vs_reference"] == 0 for row in real if row["N"] == 3))
            self.assertTrue((out / "era5_monthly_summary.csv").is_file())

    def test_interrupted_restart(self):
        """Restart after a deliberately interrupted replicate and recover identical losses."""
        from unittest.mock import patch
        from Coefficients import estimator_validation as ev
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            options = dict(mode="synthetic", scenarios=("separable",), bins=(2, 3),
                           reference_bin=3, synthetic_shape=(12, 12), replicates=3,
                           n_init=1, n_components=2, point_bins=8, min_group_size=3,
                           w2_cap=16, w2_points_per_component=8, w2_refine_per_component=8,
                           w2_repeats=1)
            real_step = ev.simulate_validation_step
            calls = 0

            def interrupt(state, rng, dt, scenario):
                """Raise once on the third call, after calibration and replicate one."""
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise RuntimeError("intentional test interruption")
                return real_step(state, rng, dt, scenario)

            with patch.object(ev, "simulate_validation_step", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "intentional test interruption"):
                    run_coefficient_validation(out, **options, output_dir=out / "resumed")
            target = out / "resumed" / "synthetic_separable"
            self.assertEqual(json.loads((target / "synthetic_checkpoint.json").read_text())["completed"], 1)
            run_coefficient_validation(out, **options, output_dir=out / "resumed")
            run_coefficient_validation(out, **options, output_dir=out / "clean")
            fresh = out / "clean" / "synthetic_separable"
            self.assertEqual((target / "synthetic_replicates.csv").read_bytes(),
                             (fresh / "synthetic_replicates.csv").read_bytes())
            self.assertEqual((target / "synthetic_w2.csv").read_bytes(),
                             (fresh / "synthetic_w2.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
