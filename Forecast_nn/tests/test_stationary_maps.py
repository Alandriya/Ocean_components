"""Small reproducible tests without ERA5 or torch."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

from Forecast_nn.stationary_map_models import stationary_generator, fit_stationary, stationary_forecasts
from Forecast_nn.stationary_maps import MapSource, fit_predict_ridge, tile_forecasts, run, parser
from Forecast_nn.source_paths import experiment_path, experiment_plot_path
from Forecast_1d.models.baselines import fit_seasonal, forecast_seasonal, input_mean
from Forecast_1d.models.ridge_var import fit_ridge, forecast_ridge


def synthetic(n=850,p=6):
    """Generate seasonal, correlated two-channel synthetic pixel histories."""
    rng = np.random.default_rng(42)
    z = np.zeros((n,p,2))
    for t in range(1,n):
        z[t] = np.array([.7,.85])*z[t-1]+rng.normal(size=(p,2))*np.array([.5,.9])
    return 40*z+np.sin(np.arange(n)[:,None,None]*2*np.pi/365)*30


class TestStationaryMaps(unittest.TestCase):
    """Regression checks for stationary-map estimation, evaluation and plotting."""
    def test_experiment_paths(self):
        """Verify that results and figures resolve under the configured data root."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            expected = root/"Forecast"/"experiments"/"stationary_3d_val"
            self.assertEqual(experiment_path(root,"stationary_3d_val"),expected)
            self.assertEqual(experiment_path(root,"Forecast/experiments/stationary_3d_val"),expected)
            self.assertEqual(experiment_path(root,expected),expected)
            self.assertEqual(experiment_plot_path(root,expected,"val"),
                             root/"Plots"/"Forecast"/"experiments"/"stationary_3d_val"/"val")
            self.assertEqual(experiment_path(root,root/"absolute"),root/"absolute")

    def test_exact_ou_stationary_solution_and_semigroup(self):
        """Compare numerical stationary mass and forecasts with an exact OU process."""
        grid = np.linspace(-6,6,121)
        a = -.2*grid
        d = np.full_like(grid,.4)
        pi,q = stationary_generator(grid,a,d)
        self.assertAlmostEqual(pi.sum(),1)
        np.testing.assert_allclose(pi @ q,0,atol=1e-10)
        np.testing.assert_allclose(q.sum(axis=1),0,atol=1e-10)
        np.testing.assert_allclose(pi[:,None]*q,(pi[:,None]*q).T,atol=1e-10)
        self.assertAlmostEqual(pi@grid,0,places=10)
        self.assertAlmostEqual(pi@grid**2,1,places=5)
        from scipy.linalg import expm
        pred = expm(q)@grid
        np.testing.assert_allclose(pred[40:81],np.exp(-.2)*grid[40:81], atol=.005)

    def test_fitted_density_and_support(self):
        """Verify invariant mass, transition probabilities and finite tail forecasts."""
        z = synthetic()/40
        model = fit_stationary(z[:,:,0],6)
        np.testing.assert_allclose(model.pi@model.transition,model.pi,atol=1e-9)
        np.testing.assert_allclose(model.transition.sum(axis=1),1)
        self.assertGreaterEqual(model.transition.min(),0)
        x = np.array([[-10.,0.,9.]])
        result = stationary_forecasts(model,x,6,np.full(3,.8))
        for value in result.values():
            self.assertEqual(value.shape,(1,6,3))
            self.assertTrue(np.isfinite(value).all())

    def test_1d_baseline_parity_and_no_future_coefficients(self):
        """Check parity with point baselines and independence from held-out values."""
        z = synthetic()
        dates = np.datetime64("2000-01-01")+np.arange(len(z))
        train_end = 730
        origins = np.array([729,735,740])
        args = parser().parse_args(["--output","unused","--horizon","3","--ridge-lags","5"])
        truth, cur, preds, models, clim, phi, scale = tile_forecasts(z,dates,train_end,origins,args)
        ref_clim,ref_phi = fit_seasonal(z,dates,train_end)
        np.testing.assert_allclose(preds["seasonal_ar1"],forecast_seasonal(z,dates,origins,3,ref_clim,ref_phi).transpose(0,3,1,2))
        np.testing.assert_allclose(preds["input_mean"],input_mean(z,origins,3,30).transpose(0,3,1,2))
        ref = forecast_ridge(z,origins,5,3,fit_ridge(z,train_end,5,3))
        np.testing.assert_allclose(preds["ridge_var"],ref.transpose(0,3,1,2),atol=1e-10)
        poison = z.copy()
        poison[train_end:] += 100000
        _,_,_,after,clim2,phi2,scale2 = tile_forecasts(poison,dates,train_end,origins,args)
        for i in range(2):
            np.testing.assert_array_equal(models["direct"][i].pi,after["direct"][i].pi)
            np.testing.assert_array_equal(models["direct"][i].drift,after["direct"][i].drift)
        np.testing.assert_array_equal(clim,clim2)
        np.testing.assert_array_equal(phi,phi2)

    def test_run_native_maps_and_saved_samples(self):
        """Check the complete synthetic workflow, saved maps, metrics and plots."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root/"DATA"/"Fluxes"
            dest.mkdir(parents=True)
            data = synthetic(p=12).reshape(850,3,4,2)
            mask = np.ones((3,4),dtype=np.uint8)
            mask[0,0]=0
            mask.tofile(root/"DATA"/"mask")
            # Exercise both original (space,time) and time-first layouts.
            np.save(dest/"sensible_1979-2026_grouped.npy",data[...,0].reshape(850,-1).T)
            np.save(dest/"latent_1979-2026_grouped.npy",data[...,1])
            coef = root/"Coefficients"/"1979-2026"/"sensible_latent"
            coef.mkdir(parents=True)
            a = (data[1:]-data[:-1]).transpose(0,3,1,2)
            b = np.zeros((849,4,3,4))
            b[:,0]=20
            b[:,1]=30
            b[:,2]=2
            # Deliberately invalid future coefficient rows: they must never be read.
            a[789:] = np.nan
            b[789:] = np.nan
            np.save(coef/"A_1979-2026_sp.npy",a)
            np.save(coef/"B_1979-2026_sp.npy",b)
            args = parser().parse_args(["--root",str(root),"--output","out","--coefficient-method","sp",
                "--val-days","30","--test-days","30","--horizon","3","--downsample","1",
                "--tile-size","2","--ridge-lags","4","--bootstrap-reps","5","--save-all-maps"])
            report = run(args,native_shape=(3,4))
            self.assertEqual(args.output, root.resolve()/"Forecast"/"experiments"/"out")
            self.assertFalse((root/"out").exists())
            self.assertEqual(report["wet_pixels"],11)
            self.assertIn("sp_fp_semigroup",report["methods"])
            for split in ("val","test"):
                out = args.output/split
                with np.load(out/"forecast_samples.npz") as f, np.load(out/"origin_sse.npz") as sums:
                    alltruth = np.load(out/"all_maps"/"truth.npy")
                    allpred = np.load(out/"all_maps"/"seasonal_ar1.npy")
                    np.testing.assert_allclose(f["truth"],alltruth[f["sample_id"]],equal_nan=True)
                    np.testing.assert_allclose(f["seasonal_ar1"],allpred[f["sample_id"]],equal_nan=True)
                    index = list(sums["methods"]).index("seasonal_ar1")
                    np.testing.assert_allclose(np.nansum((allpred-alltruth)**2,axis=(3,4)),sums["sse"][:,index],rtol=1e-5)
                    self.assertTrue(np.isnan(allpred[:,:,:,0,0]).all())
                    self.assertEqual(len(sums["origins"]),28)
                    with np.load(out/"rmse_maps.npz") as errors:
                        expected = np.sqrt(np.mean((allpred-alltruth)**2,axis=0))
                        np.testing.assert_allclose(errors["rmse"][index],expected,equal_nan=True,rtol=1e-5)
            self.assertTrue((args.output/"report.json").is_file())
            from importlib.util import find_spec
            if find_spec("matplotlib"):
                from Plotting.plot_forecasts import plot_stationary_forecasts
                plot_stationary_forecasts("out","val",2,["seasonal_ar1","sp_fp_semigroup"],data_root=root)
                self.assertFalse((args.output/"val"/"plots").exists())
                for name in ("rmse_by_lead.png","skill_maps_day2.png","forecast_maps_sample0_day2.png"):
                    self.assertGreater((root/"Plots"/"Forecast"/"experiments"/"out"/"val"/name).stat().st_size,0)


if __name__ == "__main__":
    unittest.main()
