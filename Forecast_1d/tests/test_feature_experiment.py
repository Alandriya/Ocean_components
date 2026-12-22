"""Run: python -m unittest Forecast_1d.tests.test_feature_experiment"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Forecast_1d.feature_experiment import FeatureExperiment, PointTransform


class TestFeatureAlignment(unittest.TestCase):
    """Regression tests covering Test Feature Alignment."""
    def setUp(self):
        """Prepare the test fixtures before running the assertions."""
        self.ctx = tempfile.TemporaryDirectory()
        self.addCleanup(self.ctx.cleanup)
        root = Path(self.ctx.name)
        self.flux = root / 'atlantic15_native_1979-2026'
        self.features = self.flux / 'features_era5'
        self.features.mkdir(parents=True)
        self.N = 1400
        self.T = self.N - 1  # A trimmed ERA5 tail must NOT move train/val/test dates
        self.dates = np.datetime64('1979-01-01', 'D') + np.arange(self.N).astype('timedelta64[D]')
        x = np.arange(self.N, dtype=np.float32)
        original = np.empty((self.N, 2, 2), dtype=np.float32)
        original[..., 0] = 20 + np.sin(x[:, None]/17) + np.arange(2)[None, :]
        original[..., 1] = 35 + np.cos(x[:, None]/19) + np.arange(2)[None, :]
        values = np.zeros((self.T, 2, 20), dtype=np.float32)
        values[..., :2] = original[:-1]
        values[..., 2:8] = 1
        values[..., 8:] = 2
        values[-1,:,4] = 8000.0  # test-only extreme must not affect train normalization
        points = {'points': [{'id':'P1'},{'id':'P2'}]}
        names = ['sensible','latent','sst','sp','u10','v10','t2m','d2m'] + [f'stat{i}' for i in range(12)]
        (self.flux / 'points.json').write_text(json.dumps(points))
        (self.features / 'points.json').write_text(json.dumps(points))
        (self.features / 'manifest.json').write_text(json.dumps({'feature_names': names, 'target_names': ['sensible','latent']}))
        np.save(self.flux / 'centers.npy', original)
        np.save(self.flux / 'dates.npy', self.dates)
        np.save(self.features / 'features.npy', values)
        np.save(self.features / 'targets.npy', values[..., :2])
        np.save(self.features / 'dates.npy', self.dates[:-1])

    def test_trimmed_last_day_preserves_original_split(self):
        """Verify that trimmed last day preserves original split."""
        exp = FeatureExperiment(features_directory=self.features, flux_directory=self.flux)
        self.assertEqual(exp.split.train_end, self.N - 1095)
        self.assertEqual(exp.split.test_end, self.N-1)
        self.assertEqual(len(exp.selected_names('flux')), 2)
        self.assertEqual(len(exp.selected_names('era5')), 8)
        self.assertEqual(len(exp.selected_names('all')), 20)
        tr = PointTransform(exp, 0, 'all', 'anomaly', 15)
        origins = exp.split.origins('val')
        inputs, targets = tr.windows(origins[:3], 60, 14)
        self.assertEqual(inputs.shape, (3, 60, 20))
        self.assertEqual(targets.shape, (3, 14, 2))
        np.testing.assert_array_equal(inputs[0,-1,:], tr.x_norm[exp.split.val_start-1])
        np.testing.assert_array_equal(targets[0,0,:], tr.y_norm[exp.split.val_start])
        self.assertEqual(float(tr.x_mean[4]), 1.0)
        self.assertEqual(tr.unscale(targets, origins[:3]).shape, (3,14,2))

    def test_shifted_features_rejected(self):
        """Verify that shifted features rejected."""
        dates = np.load(self.features/'dates.npy')
        np.save(self.features/'dates.npy', dates + np.timedelta64(1,'D'))
        with self.assertRaises(ValueError):
            FeatureExperiment(features_directory=self.features, flux_directory=self.flux)

    def test_target_mismatch_rejected(self):
        """Verify that target mismatch rejected."""
        t = np.load(self.features/'targets.npy')
        t[7,0,0] += 1
        np.save(self.features/'targets.npy', t)
        with self.assertRaises(ValueError):
            FeatureExperiment(features_directory=self.features, flux_directory=self.flux)


# Hourly regression fixture: training spans a full leap year plus seasonality.
class TestHourlyForecast(unittest.TestCase):
    def setUp(self):
        self.ctx = tempfile.TemporaryDirectory()
        self.addCleanup(self.ctx.cleanup)
        self.flux = Path(self.ctx.name) / "points_hourly"
        self.features = self.flux / "features_era5"
        self.features.mkdir(parents=True)
        self.n = 24 * 1100
        self.dates = np.datetime64("2019-01-01T00", "h") + np.arange(self.n).astype("timedelta64[h]")
        h = np.arange(self.n, dtype=np.float64)
        self.values = np.stack((20 + 10*np.sin(2*np.pi*h/24) + 2*np.sin(h/17),
                                50 + 15*np.cos(2*np.pi*h/24) + 4*np.cos(h/31)), axis=-1).astype(np.float32)[:, None, :]
        self.meta = {"feature_names": ["sensible", "latent"],
                     "target_names": ["sensible", "latent"], "samples_per_day": 24}
        for path in (self.flux, self.features):
            (path/"points.json").write_text(json.dumps({"points":[{"id":"P1"}]}))
            np.save(path/"dates.npy", self.dates)
        (self.features/"manifest.json").write_text(json.dumps(self.meta))
        self.save_values(self.values)

    def save_values(self, values):
        np.save(self.flux/"centers.npy", values)
        np.save(self.features/"features.npy", values)
        np.save(self.features/"targets.npy", values)

    def experiment(self):
        return FeatureExperiment(features_directory=self.features, flux_directory=self.flux,
                                 samples_per_day=24, train_stride=6, eval_stride=24,
                                 val_days=20, test_days=10)

    def test_hourly_default_windows_all_splits_and_round_trip(self):
        from Forecast_1d.feature_experiment import audit_windows, resolve_window_lengths
        self.assertEqual(resolve_window_lengths(1), (60, 14))
        self.assertEqual(resolve_window_lengths(24), (336, 120))
        exp = self.experiment()
        report = audit_windows(exp)
        raw_x, raw_y = exp.features.window("P1", 335)
        self.assertEqual(raw_x.shape, (336,2))
        self.assertEqual(raw_y.shape, (120,2))
        self.assertEqual(report["history_days"], 14)
        self.assertEqual(report["horizon_days"], 5)
        self.assertEqual(report["splits"]["val"]["n_origins"], 16)
        self.assertEqual(report["splits"]["test"]["n_origins"], 6)
        for mode in ("raw", "anomaly"):
            tr = PointTransform(exp, 0, "flux", mode, 15, True)
            for name in ("train", "val", "test"):
                origins = exp.split.origins(name)[[0,-1]]
                x, y = tr.windows(origins, 336, 120)
                self.assertEqual(x.shape, (2, 336, 8))
                self.assertEqual(y.shape, (2, 120, 2))
                np.testing.assert_array_equal(x[:, -1], tr.x_norm[origins])
                np.testing.assert_array_equal(x[:, 0], tr.x_norm[origins-335])
                np.testing.assert_array_equal(y[:, 0], tr.y_norm[origins+1])
                np.testing.assert_array_equal(y[:, -1], tr.y_norm[origins+120])
                future = tr.future_calendar(origins, 120)
                np.testing.assert_array_equal(future[:, 0], tr.calendar_features[origins+1])
                np.testing.assert_array_equal(future[:, -1], tr.calendar_features[origins+120])
                np.testing.assert_allclose(tr.unscale(y, origins),
                    self.values[origins[:,None] + np.arange(1,121), 0, :], atol=1e-5, rtol=1e-5)

    def test_no_future_information_in_normalization_or_sar(self):
        from Forecast_1d.models.baselines import fit_seasonal, forecast_seasonal
        exp = self.experiment()
        end = exp.split.train_end
        o = exp.split.origins("val")[:1]
        before = PointTransform(exp, 0, "flux", "anomaly", 15, True)
        a, b = fit_seasonal(self.values, self.dates, end)
        forecast = forecast_seasonal(self.values, self.dates, o, 120, a, b)
        altered = self.values.copy()
        altered[end:] += 1000
        del exp, before.exp
        self.save_values(altered)
        exp2 = self.experiment()
        after = PointTransform(exp2, 0, "flux", "anomaly", 15, True)
        c, d = fit_seasonal(altered, self.dates, end)
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b,d)
        np.testing.assert_array_equal(forecast, forecast_seasonal(altered, self.dates, o, 120, c, d))
        for name in ("x_mean", "x_scale", "y_mean", "y_scale", "climatology"):
            np.testing.assert_array_equal(getattr(before,name), getattr(after,name))
        np.testing.assert_array_equal(before.x_norm[o[0]-335:o[0]+1], after.x_norm[o[0]-335:o[0]+1])
        self.assertFalse(np.array_equal(before.y_norm[end:], after.y_norm[end:]))

    def test_hourly_climate_keeps_hour_and_leap_alignment(self):
        from Forecast_1d.models.baselines import calendar_index, fit_seasonal
        dates = np.array(["2019-03-01T00", "2020-03-01T00", "2020-03-01T01",
                          "2020-02-29T00"], dtype="datetime64[h]")
        v = calendar_index(dates)
        self.assertEqual(v[0], v[1])
        self.assertEqual(v[2], v[1]+1)
        self.assertEqual(v[3], v[1]-24)
        values = (np.arange(self.n) % 24).astype(float)[:,None,None]
        c, phi = fit_seasonal(values, self.dates, 24*800, 15)
        self.assertEqual(c.shape, (366*24, 1, 1))
        np.testing.assert_allclose(c[:,0,0], np.tile(np.arange(24), 366))
        np.testing.assert_array_equal(phi, 0)

    def test_cli_and_preflight(self):
        from Forecast_1d.train_features import build_parser, run
        from Forecast_1d.test_features import build_parser as test_parser
        common = ["--samples-per-day", "24", "--feature-set", "flux", "--target-mode", "raw",
                  "--calendar-features", "--dataset-dir", str(self.flux), "--val-days", "20",
                  "--test-days", "10", "--train-stride", "6", "--eval-stride", "24"]
        args = build_parser().parse_args(common + ["--preflight"])
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            report = run(args)
        self.assertEqual((report["history"], report["horizon"]), (336,120))
        self.assertEqual(report["sar_climatology_shape"], [8784,1,2])
        self.assertEqual(test_parser().parse_args(common + ["--split", "both"]).split, "both")

    def test_evaluation_both_and_summary(self):
        import contextlib, io
        from unittest.mock import patch
        from Forecast_1d import test_features as evaluator
        output = self.flux.parent / "bundle"
        args = evaluator.build_parser().parse_args([
            "--samples-per-day", "24", "--feature-set", "flux", "--target-mode", "raw",
            "--calendar-features", "--dataset-dir", str(self.flux), "--val-days", "20",
            "--test-days", "10", "--train-stride", "6", "--eval-stride", "24",
            "--model", "tcn", "--split", "both", "--experiment-dir", str(output)])
        # Stub the predictor ONLY; exercise real origin/target/SAR/metric/archive code.
        def fake_predict(exp, args, point_id, origins, model_folder, device):
            ix = origins[:,None] + np.arange(1,args.out_len+1)
            return (exp.features.targets[ix,0,:].astype(float) + 1).transpose(0,2,1)
        with patch.object(evaluator, "_load_forecast", side_effect=fake_predict), \
                patch.object(evaluator, "torch_device", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            result = evaluator.run(args)
            summary = evaluator.summarize_experiment_bundle(output)
        self.assertEqual(summary["n_evaluations"], 2)
        for split, expected in (("val",16),("test",6)):
            self.assertEqual(result[split]["n_origins"],expected)
            self.assertAlmostEqual(result[split]["summary"]["rmse_model"],1)
            self.assertAlmostEqual(result[split]["by_channel_day"]["latent"]["5"]["rmse_model"],1)
            with np.load(output/"evaluations"/"raw_calendar"/"tcn"/split/"P1"/"predictions.npz") as arrays:
                self.assertEqual(arrays["prediction"].shape,(expected,1,2,120))
                np.testing.assert_array_equal(arrays["target_dates"][:,0],arrays["origin_dates"] + np.timedelta64(1,"h"))
                np.testing.assert_array_equal(arrays["target_dates"][:,-1],arrays["origin_dates"] + np.timedelta64(120,"h"))
        import csv
        with (output/"summary_by_channel_day.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows),2*3*6)

    def test_causal_future_seasonal_features(self):
        from Forecast_1d.feature_experiment import (SeasonalFutureInputs, seasonal_training_origins,
                                                     seasonal_warmup_end)
        from Forecast_1d.models.baselines import fit_seasonal, forecast_seasonal
        exp = self.experiment()
        tr = PointTransform(exp, 0, "flux", "raw", 15, True)
        origins = seasonal_training_origins(exp, "sar", 1)
        self.assertEqual(self.dates[origins[0]+1], np.datetime64("2020-01-01T00", "h"))
        self.assertEqual(seasonal_warmup_end(exp, 1), 365*24)
        subset = origins[[0, 5, -1]]
        train_ends = []
        for mode in ("climatology", "sar", "control"):
            provider = SeasonalFutureInputs(tr, mode, 1)
            ends = provider.fit_ends(subset, 120)
            train_ends.append(ends)
            self.assertTrue(np.all(ends <= subset+1))
            self.assertNotEqual(ends[0], exp.split.train_end)
            for o, end in zip(subset, ends):
                raw = provider.physical(np.array([o]), 120)
                if mode == "control":
                    np.testing.assert_array_equal(raw, np.broadcast_to(tr.y_mean, raw.shape))
                else:
                    climate, phi = fit_seasonal(tr.y_raw, self.dates, int(end), 15)
                    expected = forecast_seasonal(tr.y_raw, self.dates, [o], 120,
                                                 climate, phi if mode == "sar" else None).transpose(0,2,1)
                    np.testing.assert_allclose(raw, expected, rtol=1e-10, atol=1e-10)
            inputs = provider.inputs(subset, 120, chunk=2)
            self.assertEqual(inputs.shape, (3,120,8))
            np.testing.assert_array_equal(inputs[:,:,:6], tr.future_calendar(subset,120))
            np.testing.assert_allclose(inputs[:,:,6:]*tr.y_scale+tr.y_mean,
                                       provider.physical(subset,120), atol=1e-5, rtol=1e-5)
            if mode == "control":
                np.testing.assert_array_equal(inputs[:,:,6:], np.zeros((3,120,2)))
            for split in ("val","test"):
                ev = exp.split.origins(split)
                self.assertTrue(np.all(provider.fit_ends(ev,120) == exp.split.train_end))
            with self.assertRaises(ValueError):
                provider.physical(exp.split.origins("train")[:1],120)
        np.testing.assert_array_equal(train_ends[0], train_ends[1])

    def test_seasonal_feature_never_reads_future_observations(self):
        from Forecast_1d.feature_experiment import SeasonalFutureInputs, seasonal_training_origins
        exp = self.experiment()
        tr = PointTransform(exp, 0, "flux", "raw", 15, True)
        origins = seasonal_training_origins(exp, "sar", 1)
        train_origin = origins[20:21]
        val_origin = exp.split.origins("val")[:1]
        for origin in (train_origin, val_origin):
            for mode in ("climatology", "sar"):
                a = SeasonalFutureInputs(tr, mode, 1).physical(origin,120)
                # Change targets after origin; rebuild fit cache and compare raw features.
                # A train-global scaler itself is intentionally fit on the training split.
                from copy import copy
                altered = copy(tr)
                altered.y_raw = tr.y_raw.copy()
                altered.y_raw[origin[0]+1:] += 1e5
                b = SeasonalFutureInputs(altered, mode, 1).physical(origin,120)
                np.testing.assert_array_equal(a,b)
        # Now change the observation exactly at origin: only SAR should respond,
        # since the seasonal calibration for this training origin precedes it.
        from copy import copy
        changed = copy(tr)
        changed.y_raw = tr.y_raw.copy()
        changed.y_raw[train_origin[0]] += 100
        for mode in ("climatology", "sar"):
            a = SeasonalFutureInputs(tr,mode,1).physical(train_origin,120)
            b = SeasonalFutureInputs(changed,mode,1).physical(train_origin,120)
            self.assertEqual(np.array_equal(a,b), mode == "climatology")

    def test_seasonal_preflight_and_bundle_variants(self):
        import contextlib, io
        from unittest.mock import patch
        from Forecast_1d import train_features as trainer, test_features as evaluator
        output = self.flux.parent / "seasonal_bundle"
        common = ["--samples-per-day","24","--feature-set","flux","--target-mode","raw",
                  "--calendar-features","--dataset-dir",str(self.flux),"--val-days","20",
                  "--test-days","10","--train-stride","6","--eval-stride","24","--model","tcn",
                  "--experiment-dir",str(output),"--seasonal-warmup-years","1"]
        def fake_predict(exp, args, point_id, origins, model_folder, device):
            ix = origins[:, None] + np.arange(1,args.out_len+1)
            return (exp.features.targets[ix,0,:].astype(float) + 1).transpose(0,2,1)
        with contextlib.redirect_stdout(io.StringIO()):
            for mode in ("climatology","sar"):
                args = trainer.build_parser().parse_args(common + ["--future-seasonal",mode,"--preflight"])
                report = trainer.run(args)
                self.assertEqual(report["future_seasonal"],mode)
                self.assertTrue(report["seasonal_feature_audit"]["train"]["all_fit_ends_at_or_before_origin"])
                self.assertEqual(len(report["future_feature_names"]),8)
                self.assertTrue((output/f"data_audit_{mode}.json").exists())
                args = evaluator.build_parser().parse_args(common + ["--future-seasonal",mode,"--split","both"])
                with patch.object(evaluator,"_load_forecast",side_effect=fake_predict), \
                     patch.object(evaluator,"torch_device",return_value=None):
                    results = evaluator.run(args)
                self.assertEqual(results["test"]["future_seasonal"],mode)
                self.assertTrue((output/"evaluations"/f"raw_calendar_{mode}"/"tcn"/"test"/"P1"/"predictions.npz").exists())
            summary = evaluator.summarize_experiment_bundle(output)
        self.assertEqual(summary["n_evaluations"],4)
        self.assertEqual(json.loads((output/"experiment_config.json").read_text())["seasonal_fit_policy"], "expanding_year_start_train_frozen_eval_v1")

    def test_joint_decoder_all_architectures(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        from Forecast_1d.models.neural import build_model, default_config
        from Forecast_1d.feature_experiment import SeasonalFutureInputs, seasonal_training_origins
        torch.set_num_threads(1)
        exp = self.experiment()
        tr = PointTransform(exp,0,"flux","raw",15,True)
        origins = seasonal_training_origins(exp,"sar",1)[:2]
        x,y = tr.windows(origins,336,120)
        future = SeasonalFutureInputs(tr,"sar",1).inputs(origins,120)
        xb,yb,cb = map(torch.from_numpy,(x,y,future))
        for name in ("mlp","tcn","nbeats","nhits","patchtst","dlinear","tide"):
            cfg = default_config(name,input_length=336,hidden_size=8)
            cfg.update(future_fusion="joint_future_v1",future_channels=8)
            model = build_model(name,336,120,cfg,input_channels=8,calendar_channels=6)
            model.eval()
            pred = model(xb,cb)
            modified = cb.clone()
            modified[:,:,6:] += 2
            changed = model(xb,modified)
            self.assertEqual(tuple(pred.shape),(2,120,2),name)
            self.assertTrue(torch.isfinite(pred).all(),name)
            self.assertFalse(torch.allclose(pred,changed),name)
            (pred-yb).square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),name)
            restored = build_model(name,336,120,cfg,input_channels=8,calendar_channels=6)
            restored.load_state_dict(model.state_dict())
            restored.eval()
            torch.testing.assert_close(restored(xb,cb),pred)

    def test_wrong_target_order(self):
        self.meta["target_names"] = ["latent", "sensible"]
        (self.features/"manifest.json").write_text(json.dumps(self.meta))
        with self.assertRaisesRegex(ValueError, "target"):
            self.experiment()

    def test_unfold_and_all_neural_models(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        from Forecast_1d.feature_experiment import contiguous_window_views
        from Forecast_1d.models.neural import build_model, default_config, tcn_receptive_field
        torch.set_num_threads(1)
        exp = self.experiment()
        tr = PointTransform(exp, 0, "flux", "raw", 15, True)
        origins = exp.split.origins("train")
        x, y, c = contiguous_window_views(tr, origins, 336, 120, 6)
        # Match all sampled positions, including middle and end.
        idx = [0, len(origins)//2, len(origins)-1]
        xe, ye = tr.windows(origins[idx], 336,120)
        np.testing.assert_array_equal(x[idx].numpy(), xe)
        np.testing.assert_array_equal(y[idx].numpy(), ye)
        for name in ("mlp","tcn","nbeats","nhits","patchtst","dlinear","tide"):
            cfg = default_config(name, input_length=336, hidden_size=8)
            model = build_model(name, 336, 120, cfg, input_channels=8, calendar_channels=6)
            pred = model(x[:2], c[:2])
            self.assertEqual(tuple(pred.shape),(2,120,2),name)
            self.assertTrue(torch.isfinite(pred).all(), name)
            (pred-y[:2]).square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),name)
        short = default_config("tcn")
        long = default_config("tcn", input_length=336)
        self.assertEqual(tcn_receptive_field(3, short["dilations"]), 61)
        self.assertEqual(tcn_receptive_field(3, long["dilations"]), 509)
        # Check that every timestep is causally reachable (unlike the legacy model).
        lags = {0}
        for d in long["dilations"]:
            for _ in range(2):
                lags = {a+b*d for a in lags for b in range(3)}
        self.assertTrue(set(range(336)).issubset(lags))


if __name__ == "__main__":
    unittest.main()
