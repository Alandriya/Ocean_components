"""Rolling-origin full-map comparison of statistical and stationary FP forecasts."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from contextlib import nullcontext

import numpy as np

from project_paths import DATA_ROOT
from Forecast_1d.models.baselines import calendar_index, fit_seasonal
from Forecast_nn.source_paths import (data_paths, BASE_DATE, GRID_SHAPE,
                                      joint_sde_source, experiment_path)
from Forecast_nn.splits import resolve_splits
from Forecast_nn.stationary_map_models import fit_stationary, stationary_forecasts

CHANNELS = ("sensible", "latent")
METHODS = ("persistence", "input_mean", "training_mean", "seasonal_climatology",
           "sarima_ar1", "seasonal_ar1", "ridge_var", "np_drift_euler",
           "fp_stationary_mean", "fp_relaxation", "fp_semigroup")


class MapSource:
    """Read spatial tiles from daily NPY memory maps without requiring PyTorch."""
    def __init__(self, path, native_shape=GRID_SHAPE):
        """Open a daily field read-only and determine its time and spatial axes."""
        self.path = Path(path)
        self.arr = np.load(self.path, mmap_mode="r", allow_pickle=False)
        self.shape = native_shape
        n = int(np.prod(native_shape))
        a = self.arr
        if a.ndim == 2 and a.shape[0] == n:
            self.a, self.layout = a, "st"
            self.length = a.shape[1]
        elif a.ndim == 2 and a.shape[1] == n:
            self.a, self.layout = a, "ts"
            self.length = a.shape[0]
        elif a.ndim in (3, 4) and tuple(a.shape[-2:]) == tuple(native_shape) and (a.ndim == 3 or a.shape[1] == 1):
            self.a, self.layout = (a if a.ndim == 3 else a[:,0]), "hw"
            self.length = a.shape[0]
        else:
            raise ValueError(f"Unsupported map shape {a.shape}: {path}")

    def read(self, yy, xx, end):
        """Return selected ocean pixels for days [0, end) as [time, pixel]."""
        flat = yy*self.shape[1]+xx
        if self.layout == "st":
            a = self.a[flat,:end].T
        elif self.layout == "ts":
            a = self.a[:end,flat]
        else:
            a = self.a[:end,yy,xx]
        return np.asarray(a, dtype=np.float64)


class CoefficientSource:
    """Canonical assembled joint A/B [T,2/4,H,W]; row 0 is day 0 -> 1."""
    def __init__(self, a_path, b_path, native_shape, train_end, total_length):
        """Open aligned assembled coefficient maps and validate training coverage."""
        self.a_path, self.b_path = Path(a_path), Path(b_path)
        self.a = np.load(self.a_path,mmap_mode="r",allow_pickle=False)
        self.b = np.load(self.b_path,mmap_mode="r",allow_pickle=False)
        if (self.a.ndim != 4 or self.b.ndim != 4
                or self.a.shape[1:] != (2,*native_shape)
                or self.b.shape[1:] != (4,*native_shape)
                or len(self.a) != len(self.b) or not train_end-1 <= len(self.a) <= total_length-1):
            raise ValueError("A/B must be aligned native assembled arrays [T,2/4,H,W] with >= train_end-1 transitions")
        self.train_end = train_end

    def read(self, yy, xx):
        """Read training drift and marginal diffusion variance for selected pixels."""
        # Only rows 0..train_end-2: neither validation nor test coefficients.
        a = np.asarray(self.a[:self.train_end-1,:,yy,xx],dtype=float).transpose(0,2,1)
        b = np.asarray(self.b[:self.train_end-1,:,yy,xx],dtype=float).transpose(0,2,1)
        # Repository diagonal-first packing B00,B11,B01,B10.
        d = np.stack((b[...,0]**2+b[...,2]**2,b[...,1]**2+b[...,3]**2),axis=-1)
        return a,d


def fit_raw_ar1(train):
    """Fit independent AR(1) intercepts and slopes by ordinary least squares."""
    x, y = train[:-1], train[1:]
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc = x-mx
    den = np.sum(xc**2, axis=0)
    phi = np.divide(np.sum(xc*(y-my), axis=0), den,
                    out=np.zeros_like(den), where=den > 1e-16)
    return my-phi*mx, phi


def fit_predict_ridge(series, train_end, origins, lags, horizon, alpha=.01):
    """Same direct joint ridge objective as Forecast_1d; wet pixels independent.

    Output [origin, lead, pixel, channel]. Sliding windows avoid Python
    construction of each training example. Only train targets fit weights.
    """
    if not 0 < lags or train_end < lags+horizon or min(origins) < lags-1:
        raise ValueError("Insufficient ridge history")
    out = np.empty((len(origins), horizon, series.shape[1], 2))
    n = train_end-lags-horizon+1
    for p in range(series.shape[1]):
        raw = series[:,p]
        mean, scale = raw[:train_end].mean(axis=0), raw[:train_end].std(axis=0)
        scale = np.where(scale < 1e-8, 1., scale)
        z = (raw-mean)/scale
        def windows(length):
            """Create a time-window view of the current normalized pixel series."""
            return np.lib.stride_tricks.sliding_window_view(z, length, axis=0).transpose(0,2,1)
        x = windows(lags)[:n].reshape(n,-1)
        y = windows(horizon)[lags:lags+n].reshape(n,-1)
        mx, my = x.mean(axis=0), y.mean(axis=0)
        xc, yc = x-mx, y-my
        w = np.linalg.solve(xc.T@xc+alpha*n*np.eye(2*lags), xc.T@yc)
        xe = windows(lags)[origins-lags+1].reshape(len(origins),-1)
        out[:,:,p,:] = ((xe@w+my-mx@w).reshape(len(origins),horizon,2)*scale+mean)
    return out


def tile_forecasts(series, dates, train_end, origins, args, coefficient_moments=None):
    """Fit train-only models for a wet tile and forecast each evaluation origin."""
    h = args.horizon
    train = series[:train_end]
    day = calendar_index(dates)
    climate, phi = fit_seasonal(train, dates[:train_end], train_end, radius=args.climatology_radius)
    leads = np.arange(1,h+1)
    future = origins[:,None]+leads[None,:]
    clim = climate[day[future]]
    current = series[origins]
    anomaly = current-climate[day[origins]]
    scale = (train-climate[day[:train_end]]).std(axis=0)
    scale = np.where(scale < 1e-8, 1., scale)
    target = series[future]
    shape = target.shape
    # Mean of exactly the history available at each origin.
    cumulative = np.concatenate((np.zeros_like(series[:1]), np.cumsum(series,axis=0)))
    hist = (cumulative[origins+1]-cumulative[origins+1-args.mean_days])/args.mean_days
    ar_a, ar_phi = fit_raw_ar1(train)
    ar, path = current.copy(), []
    for _ in leads:
        ar = ar_a+ar_phi*ar
        path.append(ar.copy())
    predictions = {
        "persistence": np.broadcast_to(current[:,None],shape),
        "input_mean": np.broadcast_to(hist[:,None],shape),
        "training_mean": np.broadcast_to(train.mean(axis=0),shape),
        "seasonal_climatology": clim,
        "sarima_ar1": np.stack(path,axis=1),
        "seasonal_ar1": clim + anomaly[:,None]*phi[None,None]**leads[None,:,None,None],
    }
    if not args.skip_ridge:
        predictions["ridge_var"] = fit_predict_ridge(series, train_end, origins,
                                                       args.ridge_lags,h,args.ridge_alpha)
    models = {}
    kinds = ["direct"] + ([args.coefficient_method] if coefficient_moments is not None else [])
    for kind in kinds:
        models[kind] = []
        for c in range(2):
            ztrain = (train[:,:,c]-climate[day[:train_end],:,c])/scale[:,c]
            coeff = None
            if kind != "direct":
                a,d = coefficient_moments
                # z(t+1)-z(t) = (X(t+1)-X(t) - change in climate)/local scale
                offset = np.diff(climate[day[:train_end],:,c],axis=0)
                coeff = ((a[:,:,c]-offset)/scale[:,c],d[:,:,c]/scale[:,c]**2)
            model = fit_stationary(ztrain,h,states=args.states,limit=args.state_limit,
                                   prior_count=args.prior_count,min_diffusion=args.min_diffusion,
                                   coefficient_moments=coeff)
            models[kind].append(model)
            forecasts = stationary_forecasts(model, anomaly[:,:,c]/scale[:,c],h,phi[:,c])
            for method, p in forecasts.items():
                if kind != "direct":
                    method = kind+"_"+("drift_euler" if method=="np_drift_euler" else method)
                if method not in predictions:
                    predictions[method] = np.empty(shape)
                predictions[method][...,c] = clim[...,c] + scale[None,None,:,c]*p
    return target, current, predictions, models, climate, phi, scale


def score_rows(sse, n_cells, methods, horizon, name, bootstrap_reps=300, block=30, seed=42):
    """Paired block bootstrap by origin, whole-map and per-lead scores."""
    n = len(sse)
    rng = np.random.default_rng(seed)
    block = min(block,n)
    # [bootstrap, origin] counts; no resampling pixels independently.
    boot = np.empty((bootstrap_reps,n), dtype=float)
    for i in range(bootstrap_reps):
        take = (rng.integers(0,n,size=(n+block-1)//block)[:,None]+np.arange(block))%n
        boot[i] = np.bincount(take.ravel()[:n],minlength=n)
    rows = []
    ref = methods.index("seasonal_ar1")
    pers = methods.index("persistence")
    for h in [None,*range(horizon)]:
        for c in [None,0,1]:
            arr = sse if h is None else sse[:,:,h:h+1]
            arr = arr if c is None else arr[:,:,:,c:c+1]
            daily = arr.sum(axis=(2,3))
            den = n_cells * n * (horizon if h is None else 1) * (2 if c is None else 1)
            mse = daily.sum(axis=0)/den
            b = boot@daily if bootstrap_reps else None
            for j, method in enumerate(methods):
                skill = lambda idx: None if mse[idx]<=0 else float(1-mse[j]/mse[idx])
                row = dict(split=name, method=method, horizon="all" if h is None else h+1,
                           channel="joint" if c is None else CHANNELS[c], n_values=int(den),
                           rmse=float(np.sqrt(mse[j])), mse=float(mse[j]),
                           mse_skill_vs_sar=skill(ref), mse_skill_vs_persistence=skill(pers),
                           rmse_gain_vs_sar=None if mse[ref]<=0 else float(1-np.sqrt(mse[j]/mse[ref])))
                if b is not None and np.all(b[:,ref]>0):
                    ci = np.quantile(1-b[:,j]/b[:,ref],[.025,.975])
                    row.update(mse_skill_ci95_low=float(ci[0]),mse_skill_ci95_high=float(ci[1]))
                rows.append(row)
    return rows


def run(args, native_shape=GRID_SHAPE):
    """Evaluate every ocean tile and write matched forecasts and metrics."""
    args.output = experiment_path(args.root, args.output)
    paths = data_paths(args.root, args.period)
    sources = [MapSource(paths[c],native_shape) for c in CHANNELS]
    if sources[0].length != sources[1].length:
        raise ValueError("Unequal daily map lengths")
    n = sources[0].length
    base = np.datetime64(args.base_date,"D")
    end = base+np.timedelta64(n-1,"D") if args.end_date is None else np.datetime64(args.end_date,"D")
    dates = base+np.arange(int((end-base)/np.timedelta64(1,"D"))+1).astype("timedelta64[D]")
    splits = resolve_splits(n,str(base),str(end),args.val_days,args.test_days,
                            max(args.mean_days,args.ridge_lags),args.horizon,1)
    mask_path = args.root/"DATA"/"mask"
    raw_mask = np.fromfile(mask_path,np.uint8)
    if raw_mask.size != np.prod(native_shape) or not np.isin(raw_mask,[0,1]).all():
        raise ValueError("Invalid native binary ocean mask")
    mask = raw_mask.reshape(native_shape).astype(bool)[::args.downsample,::args.downsample]
    if not mask.any():
        raise ValueError("Empty ocean mask")
    methods = [m for m in METHODS if not(args.skip_ridge and m=="ridge_var")]
    coeff_source = None
    if args.coefficient_method:
        if str(base) != BASE_DATE:
            raise ValueError("Assembled coefficient files start on canonical 1979-01-01")
        paths_ab = joint_sde_source(args.root,method=args.coefficient_method,period=args.period)
        coeff_source = CoefficientSource(paths_ab["a_file"],paths_ab["b_file"],native_shape,splits.train_end,n)
        methods += [args.coefficient_method+"_"+k for k in
                    ("drift_euler","fp_stationary_mean","fp_relaxation","fp_semigroup")]

    partitions = {"val":(splits.val_start,splits.test_start),
                  "test":(splits.test_start,splits.data_end)}
    partitions = {k:v for k,v in partitions.items() if args.split in (k,"both")}
    origins_by = {k:np.arange(a-1,b-args.horizon,args.origin_step) for k,(a,b) in partitions.items()}
    for k,o in origins_by.items():
        if not len(o):
            raise ValueError(f"No complete forecast windows for {k}")
    origins = np.concatenate(list(origins_by.values()))
    selections = {}
    i = 0
    for k,o in origins_by.items():
        selections[k] = slice(i,i+len(o))
        i += len(o)
    sample_ids = {k:np.unique(np.linspace(0,len(o)-1,min(args.samples,len(o)),dtype=int))
                  for k,o in origins_by.items()}
    print(f"[setup] train through {dates[splits.train_end-1]}, last observation {dates[-1]}, "
          f"grid {mask.shape}, {mask.sum()} wet cells, horizon {args.horizon}",flush=True)
    for k,o in origins_by.items():
        print(f"[setup] {k}: {len(o)} origins, targets {dates[o[0]+1]}..{dates[o[-1]+args.horizon]}",flush=True)
    if coeff_source is not None:
        print(f"[setup] {args.coefficient_method.upper()} A/B {coeff_source.a.shape}, {coeff_source.b.shape}; "
              f"training transitions only: [0,{splits.train_end-1})",flush=True)
    print(f"[setup] output: {args.output}",flush=True)
    if args.dry_run:
        return None
    m, h = len(methods), args.horizon
    if args.save_all_maps:
        required_bytes = (m+1)*len(origins)*h*2*mask.size*4
        print(f"[setup] all forecast maps ~{required_bytes/1e9:.2f} GB",flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    if args.save_all_maps and shutil.disk_usage(args.output).free < required_bytes:
        raise OSError("Insufficient free disk space for --save-all-maps")
    sse = np.zeros((len(origins),m,h,2))
    spatial_sse = {k:np.full((m,h,2,*mask.shape),np.nan,dtype=np.float32) for k in partitions}
    samples = {}
    full = {}
    for k, ids in sample_ids.items():
        shape = (len(ids),h,2,*mask.shape)
        samples[k] = {key:np.full(shape,np.nan,dtype=np.float32) for key in ["truth",*methods]}
        samples[k]["input_last"] = np.full((len(ids),2,*mask.shape),np.nan,dtype=np.float32)
        if args.save_all_maps:
            dest = args.output/k/"all_maps"
            dest.mkdir(parents=True)
            shape = (len(origins_by[k]),h,2,*mask.shape)
            full[k] = {key:np.lib.format.open_memmap(dest/(key+".npy"),mode="w+",dtype=np.float32,shape=shape)
                       for key in ["truth",*methods]}
            for mm in full[k].values():
                mm[:] = np.nan
    regional = []
    # Spatial grouping is independent of model errors and uses all train dates.
    maps = args.output/"stationary_regions"
    maps.mkdir()
    cell_count = 0
    for y0 in range(0,mask.shape[0],args.tile_size):
        for x0 in range(0,mask.shape[1],args.tile_size):
            local = mask[y0:y0+args.tile_size,x0:x0+args.tile_size]
            dy,dx = np.where(local)
            if not len(dy):
                continue
            yy,xx = dy+y0,dx+x0
            series = np.stack([r.read(yy*args.downsample,xx*args.downsample,splits.data_end)
                               for r in sources],axis=-1)
            if not np.isfinite(series).all():
                raise ValueError(f"Nonfinite ocean values in tile {(y0,x0)}; repair the input/mask before comparing")
            coeff = None if coeff_source is None else coeff_source.read(yy*args.downsample,xx*args.downsample)
            target,current,preds,models,clim,phi,std = tile_forecasts(series,dates,splits.train_end,origins,args,coeff)
            record = {"y":y0,"x":x0,"wet_pixels":len(yy),"channels":{}}
            for kind, fitted in models.items():
                diagnostics = {}
                for c,model in enumerate(fitted):
                    z = (current[:,:,c]-clim[calendar_index(dates)[origins],:,c])/std[:,c]
                    diagnostics[CHANNELS[c]] = {
                        "stationary_mean_z":model.mean,"relaxation_rate_per_day":model.relaxation_rate,
                        "boundary_mass":float(model.pi[0]+model.pi[-1]),
                        "outside_state_fraction":float(np.mean(np.abs(z)>args.state_limit)),
                        "training_in_domain_pairs":int(model.counts.sum()),
                        "training_all_pairs":int((splits.train_end-1)*len(yy))}
                record["channels"][kind] = diagnostics
                np.savez_compressed(maps/f"{kind}_y{y0}_x{x0}.npz", yy=yy,xx=xx,
                    grid=fitted[0].grid, drift=np.stack([a.drift for a in fitted]),
                    diffusion=np.stack([a.diffusion for a in fitted]), counts=np.stack([a.counts for a in fitted]),
                    pi=np.stack([a.pi for a in fitted]), density=np.stack([a.pi/(a.grid[1]-a.grid[0]) for a in fitted]),
                    generator=np.stack([a.generator for a in fitted]),
                    conditional_means=np.stack([a.conditional_means for a in fitted]),
                    local_scale=std,local_phi=phi,climatology=clim.astype(np.float32))
            regional.append(record)
            for j,key in enumerate(methods):
                pred = preds[key]
                if pred.shape != target.shape or not np.isfinite(pred).all():
                    raise ValueError(f"Nonfinite/invalid prediction {key} at tile {(y0,x0)}")
                err = (pred-target)**2
                sse[:,j] += err.sum(axis=2)
                for k,sl in selections.items():
                    spatial_sse[k][j,:,:,yy,xx] = err[sl].mean(axis=0).transpose(1,0,2)
                    idx = sl.start+sample_ids[k]
                    samples[k][key][...,yy,xx] = pred[idx].transpose(0,1,3,2)
                    if args.save_all_maps:
                        full[k][key][...,yy,xx] = pred[sl].transpose(0,1,3,2)
            for k,sl in selections.items():
                idx = sl.start+sample_ids[k]
                samples[k]["truth"][...,yy,xx] = target[idx].transpose(0,1,3,2)
                samples[k]["input_last"][...,yy,xx] = current[idx].transpose(0,2,1)
                if args.save_all_maps:
                    full[k]["truth"][...,yy,xx] = target[sl].transpose(0,1,3,2)
            cell_count += len(yy)
            print(f"[tile] ({y0},{x0}) wet cells {cell_count}/{mask.sum()}",flush=True)
    if cell_count != mask.sum():
        raise AssertionError("Incomplete map coverage")
    all_rows = []
    for k,sl in selections.items():
        dest = args.output/k
        dest.mkdir(exist_ok=True)
        o = origins_by[k]
        np.savez_compressed(dest/"origin_sse.npz", origins=o, dates=dates[o+1],
                            sse=sse[sl], methods=methods, n_wet=cell_count)
        np.savez_compressed(dest/"rmse_maps.npz",methods=methods,
                            rmse=np.sqrt(spatial_sse[k]),mask=mask)
        ids = sample_ids[k]
        np.savez_compressed(dest/"forecast_samples.npz", **samples[k],sample_id=ids,
            forecast_start_index=o[ids]+1,meta_methods=methods,meta_base_date=str(base),
            meta_downsample=args.downsample,meta_mask_file=str(mask_path),
            meta_stride=1,meta_variable="joint",meta_model_name="stationary_maps",
            meta_run_tag=args.output.name)
        if args.save_all_maps:
            for mm in full[k].values():
                mm.flush()
            np.save(dest/"all_maps"/"origins.npy",o)
            np.save(dest/"all_maps"/"target_dates.npy",dates[o[:,None]+np.arange(1,h+1)])
        all_rows += score_rows(sse[sl],cell_count,methods,h,k,args.bootstrap_reps,
                               max(1,(args.bootstrap_block_days+args.origin_step-1)//args.origin_step))
    with (args.output/"metrics.csv").open("w",encoding="utf-8",newline="") as f:
        columns = list(dict.fromkeys(key for row in all_rows for key in row))
        writer = csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)
    report = {"configuration":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              "sources":{c:{"path":str(paths[c]),"size_bytes":paths[c].stat().st_size,
                            "mtime_ns":paths[c].stat().st_mtime_ns} for c in CHANNELS},
              "coefficient_sources":None if coeff_source is None else
                  [str(coeff_source.a_path),str(coeff_source.b_path)],
              "base_date":str(base),"last_date":str(end),
              "train_last_date":str(dates[splits.train_end-1]),
              "split_indices":vars(splits),"wet_pixels":int(cell_count),"grid_shape":list(mask.shape),
              "methods":methods,"regions":regional,"metrics":all_rows,
              "eval":{k:{"first_target":str(dates[o[0]+1]),"last_target":str(dates[o[-1]+h]),"n_origins":len(o)}
                      for k,o in origins_by.items()}}
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    for row in all_rows:
        if row["horizon"]=="all" and row["channel"]=="joint":
            print(f'{row["split"]:4s} {row["method"]:25s} RMSE={row["rmse"]:.4f} '
                  f'MSE skill vs SAR={row["mse_skill_vs_sar"]}',flush=True)
    return report


def parser():
    """Build the command-line parser for stationary-map experiments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DATA_ROOT)
    p.add_argument("--period",default="1979-2026")
    p.add_argument("--base-date",default=BASE_DATE)
    p.add_argument("--end-date")
    p.add_argument("--output",type=Path,required=True,help="Experiment name under DATA_ROOT/Forecast/experiments (or an explicit absolute path)")
    p.add_argument("--horizon",type=int,default=3)
    p.add_argument("--val-days",type=int,default=730)
    p.add_argument("--test-days",type=int,default=365)
    p.add_argument("--split",choices=("both","val","test"),default="both")
    p.add_argument("--origin-step",type=int,default=1)
    p.add_argument("--downsample",type=int,default=2)
    p.add_argument("--tile-size",type=int,default=16,help="Spatial tile side in downsampled cells")
    p.add_argument("--mean-days",type=int,default=30)
    p.add_argument("--ridge-lags",type=int,default=7)
    p.add_argument("--ridge-alpha",type=float,default=.01)
    p.add_argument("--skip-ridge",action="store_true")
    p.add_argument("--climatology-radius",type=int,default=15)
    p.add_argument("--coefficient-method",choices=("sp","np"),help="Also fit FP using existing canonical joint A/B arrays (train prefix only)")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--states",type=int,default=81)
    p.add_argument("--state-limit",type=float,default=6.)
    p.add_argument("--prior-count",type=float,default=50.)
    p.add_argument("--min-diffusion",type=float,default=.02)
    p.add_argument("--samples",type=int,default=3)
    p.add_argument("--save-all-maps",action="store_true")
    p.add_argument("--bootstrap-reps",type=int,default=300)
    p.add_argument("--bootstrap-block-days",type=int,default=30)
    p.add_argument("--blas-threads",type=int,default=1)
    return p


def main():
    """Validate CLI settings and run the stationary-map experiment."""
    args = parser().parse_args()
    if min(args.horizon,args.val_days,args.test_days,args.origin_step,args.downsample,
           args.tile_size,args.mean_days,args.ridge_lags,args.samples,args.bootstrap_block_days,
           args.blas_threads) < 1 or args.bootstrap_reps < 0 or args.ridge_alpha <= 0:
        raise ValueError("Invalid configuration")
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        context = nullcontext()
    else:
        context = threadpool_limits(limits=args.blas_threads)
    with context:
        run(args)


if __name__ == "__main__":
    main()
