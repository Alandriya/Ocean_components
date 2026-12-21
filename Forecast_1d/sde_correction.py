"""SP-Ito postprocessing of existing hourly Forecast_1d raw_calendar forecasts.

Run from the repository root: python -m Forecast_1d.sde_correction --help
No neural training, no full coefficient maps on disk, no future maps as inputs.
The existing SP estimator and joint quantile grouping are used unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
# Spectral mode only needs NumPy. Keep the existing estimator dependencies lazy.
def _load_sp_dependencies():
    global threadpool_limits, GRID_SHAPE, load_series, prepare_pair_transition
    global covariance_to_diffusion, unpack_b_matrix, estimate_sp_2d
    global hourly_field_paths, read_field_timestamps, read_ocean_mask
    global PointDataset, data_root, checksum_features
    from threadpoolctl import threadpool_limits
    
    from Coefficients.common import (GRID_SHAPE, load_series, prepare_pair_transition,
                                     covariance_to_diffusion, unpack_b_matrix)
    from Coefficients.semiparametric import estimate_sp_2d
    from Data_processing.io import hourly_field_paths, read_field_timestamps, read_ocean_mask
    from .data import PointDataset, data_root
    from .feature_experiment import checksum_features

DT = 1.0 / 24.0  # days
MODELS = ('mlp', 'tcn', 'nbeats', 'nhits', 'patchtst', 'dlinear', 'tide')
VERSION = 1
_WORK = None


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path)
    p.add_argument('--experiment-dir', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--models', nargs='+', choices=(*MODELS, 'gru'), default=list(MODELS))
    p.add_argument('--bins', type=int, default=12)
    p.add_argument('--components', type=int, default=3)
    p.add_argument('--n-init', type=int, default=10)
    p.add_argument('--min-group-size', type=int, default=30)
    p.add_argument('--reg-covar', type=float, default=1e-6)
    p.add_argument('--average-hours', nargs='+', type=int, default=[3, 6, 12, 24])
    p.add_argument('--correction-hours', nargs='+', type=int, default=[6, 12, 24])
    p.add_argument('--weights', nargs='+', type=float, default=[0., .25, .5, .75, 1.])
    p.add_argument('--members', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit-origins', type=int, default=None,
                   help='Pilot only: evenly spaced subset of validation origins; separate output directory')
    p.add_argument('--dry-run', action='store_true', help='Validate inputs; no GMM fits or writes')
    p.add_argument('--spectral', action='store_true',
                   help='Cache-only spectral experiment; no SP refits or neural training')
    p.add_argument('--sp-dir', type=Path, help='Existing sde_sp directory (read-only)')
    p.add_argument('--spectral-ranks', type=int, nargs='+', default=[1, 2, 3, 5])
    p.add_argument('--spectral-families', nargs='+', choices=('cov','moment'),
                   default=['cov','moment'])
    p.add_argument('--energy-pairs', type=int, default=4,
                   help='Number of random permutations for ensemble energy-score pair term')
    p.add_argument('--bootstrap', type=int, default=2000,
                   help='Paired circular block bootstrap replicates, 0 to disable')
    return p


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_npz(path, **arrays):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def bind_config(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Configuration changed: {path}. Choose a new --output-dir.')
    else:
        write_json(path, value)


def source_records(root, first, last):
    """Use repository metadata (actual dates, canonical grid and physical units)."""
    first_year, last_year = int(str(first)[:4]), int(str(last)[:4])
    records = {}
    for name, key in [('sensible', 'avg_ishf'), ('latent', 'avg_slhtf')]:
        rows = []
        paths = hourly_field_paths(root, name, first_year, last_year + 1)
        for path in paths:
            dates, meta = read_field_timestamps(root, path, return_metadata=True)
            variable = meta['variables'][key]
            units = str(variable.get('output_units', '')).replace(' ', '').replace('**', '').replace('^', '')
            if units in ('Wm-2', 'W/m2'):
                scale = 1.
            elif units in ('Jm-2', 'J/m2') and str(variable.get('step_type', '')).lower() in ('accum', 'accumulation'):
                scale = 1./3600.
            else:
                raise ValueError(f'Unsupported units for {path}: {variable}')
            arr = load_series(path)
            if len(arr) != len(dates):
                raise ValueError(f'Timestamp/array length mismatch: {path}')
            del arr
            stat = path.stat()
            rows.append(dict(path=str(path), first=str(dates[0]), last=str(dates[-1]),
                             length=len(dates), scale=scale, bytes=stat.st_size,
                             mtime_ns=stat.st_mtime_ns))
        rows.sort(key=lambda r:r['first'])
        if (np.datetime64(rows[0]['first'], 'h') > first or
                np.datetime64(rows[-1]['last'], 'h') < last or
                any(np.datetime64(b['first'], 'h') - np.datetime64(a['last'], 'h') != np.timedelta64(1, 'h')
                    for a,b in zip(rows, rows[1:]))):
            raise ValueError(f'Incomplete hourly map coverage for {name}: {first}..{last}')
        records[name] = rows
    return records


class HourlyMaps:
    """Open annual NPYs lazily, never concatenate or copy a multi-year map archive."""
    def __init__(self, records):
        self.records = records
        self.open = {}

    def read(self, date):
        fields = []
        for name in ('sensible', 'latent'):
            row = next((r for r in self.records[name]
                        if r['first'] <= str(date) <= r['last']), None)
            if row is None:
                raise ValueError(f'Missing map: {name} {date}')
            path = row['path']
            if path not in self.open:
                self.open[path] = load_series(path)
            i = int((date - np.datetime64(row['first'], 'h')) / np.timedelta64(1, 'h'))
            # Match the point extractor's float32 unit conversion exactly.
            field = np.array(self.open[path][i], dtype=np.float32, copy=True)
            field *= np.float32(row['scale'])
            fields.append(field)
        return fields


def bin_ids(state, edges, bins):
    state = np.asarray(state)
    i = np.clip(np.searchsorted(edges[0], state[..., 0], side='right') - 1, 0, bins-1)
    j = np.clip(np.searchsorted(edges[1], state[..., 1], side='right') - 1, 0, bins-1)
    return i*bins+j


def nearest_fitted(valid_ids, bins):
    """Sparse-cell policy: nearest sufficiently populated joint cell in bin coordinates."""
    ids = np.arange(bins*bins)
    distance = ((ids[:, None]//bins - valid_ids[None, :]//bins)**2 +
                (ids[:, None]%bins - valid_ids[None, :]%bins)**2)
    return valid_ids[np.argmin(distance, axis=1)]


def fit_transition(prev, curr, mask, xy, settings, origin_index, full):
    """Reuse actual SP estimator; compute only required groups except the final table.

    For point coefficients, query the estimated table at the current (endpoint)
    state, not the preceding state. This is a causal persistence approximation.
    """
    bins = settings['bins']
    grouped = prepare_pair_transition(prev[0], curr[0], prev[1], curr[1], bins, mask)
    eligible = [g for g in grouped.groups if len(g.increments) >= settings['min_group_size']]
    if not eligible:
        raise ValueError(f'No eligible joint SP groups at transition {origin_index}')
    edges = np.asarray(grouped.edges, dtype=np.float64)
    valid_ids = np.array([g.bin_id for g in eligible], dtype=np.int64)
    nearest = nearest_fitted(valid_ids, bins)
    yy, xx = xy.T
    x = np.stack([f[yy, xx] for f in curr], axis=-1)
    raw_ids = bin_ids(x, edges, bins)
    query = nearest[raw_ids]
    selected = eligible if full else [g for g in eligible if g.bin_id in query]
    # The original estimator is unchanged. Filtering irrelevant groups saves fits.
    gsmall = replace(grouped, groups=tuple(selected))
    a, b, _, diagnostics = estimate_sp_2d(
        gsmall, n_components=settings['components'], min_group_size=settings['min_group_size'],
        reg_covar=settings['reg_covar'], n_init=settings['n_init'],
        random_state=(settings['seed'] + int(origin_index)*1000) % (2**32-1-bins*bins),
        remove_reg_covar=True, dt=DT)
    ta = np.full((bins*bins, 2), np.nan)
    tb = np.full((bins*bins, 2, 2), np.nan)
    counts = np.zeros(bins*bins, dtype=np.int64)
    for g in selected:
        k = g.bin_id
        pos = int(g.flat_indices[0])
        ta[k] = a.reshape(2,-1)[:,pos]
        tb[k] = unpack_b_matrix(b.reshape(4,-1)[:,pos])
        counts[k] = len(g.increments)
    local_a, local_b = ta[query], tb[query]
    if not np.isfinite(local_a).all() or not np.isfinite(local_b).all():
        raise ValueError(f'Invalid point coefficients at {origin_index}')
    outside = np.any((x < edges[:,0]) | (x > edges[:,-1]), axis=-1)
    return dict(a=local_a, b=local_b, edges=edges, table_a=ta, table_b=tb,
                counts=counts, nearest=nearest, fallback=int(np.sum(query != raw_ids)),
                outside=int(outside.sum()), fitted=int(diagnostics['fitted_bins']),
                nonconverged=int(diagnostics['non_converged_bins']))


def init_worker(records, dataset_path, mask, xy, settings, cache):
    global _WORK
    _load_sp_dependencies()
    _WORK = (HourlyMaps(records), PointDataset(dataset_path, samples_per_day=24),
             mask, xy, settings, Path(cache))


def coefficients_one(origin):
    """Cache one origin atomically; all transitions end at or before origin."""
    maps, dataset, mask, xy, settings, cache = _WORK
    path = cache / f'{origin}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if int(z['origin']) != origin or str(z['date']) != str(dataset.dates[origin]):
                raise ValueError(f'Cache origin mismatch: {path}')
        return str(path)
    hours = max(settings['average_hours'])
    yy, xx = xy.T
    previous = None
    local_a, local_b, stats = [], [], []
    with threadpool_limits(limits=1):
        for idx in range(origin-hours, origin+1):
            fields = maps.read(dataset.dates[idx])
            centers = np.stack([f[yy,xx] for f in fields], axis=-1)
            if not np.allclose(centers, dataset.values[idx], rtol=1e-6, atol=1e-4):
                raise ValueError(f'Map/center mismatch at {dataset.dates[idx]}: check units, grid and dates')
            if previous is not None:
                result = fit_transition(previous, fields, mask, xy, settings, idx, full=(idx==origin))
                local_a.append(result['a']); local_b.append(result['b'])
                stats.append([result[k] for k in ('fallback','outside','fitted','nonconverged')])
            previous = fields
    write_npz(path, origin=np.int64(origin), date=dataset.dates[origin],
              a=np.stack(local_a), b=np.stack(local_b),
              edges=result['edges'], table_a=result['table_a'], table_b=result['table_b'],
              nearest=result['nearest'], counts=result['counts'], diagnostics=np.asarray(stats))
    return str(path)


def sde_forecasts(x0, coeff, settings, origin):
    """Euler / Euler-Maruyama; common random numbers for all methods per origin.

    Output: [method, drift/AB, point, channel, lead]. No observation after t used.
    """
    hmax = max(settings['correction_hours'])
    members = settings['members']
    methods = ['frozen', *[f'mean{w}' for w in settings['average_hours']], 'state']
    rng = np.random.default_rng(np.random.SeedSequence([settings['seed'], int(origin)]))
    # Antithetic innovations reduce sampling noise; each member remains marginally N(0,I).
    noise = rng.standard_normal((hmax, len(x0), members//2, 2))
    noise = np.concatenate((noise,-noise), axis=2)
    means = np.empty((len(methods),2,len(x0),2,hmax), dtype=np.float64)
    quantiles = np.empty((len(methods),2,len(x0),2,hmax), dtype=np.float64)
    diagnostics = np.zeros((2, hmax, 2), dtype=np.int64)  # drift/AB, lead, sparse/outside
    a_hist, b_hist = coeff['a'], coeff['b']
    for j, method in enumerate(methods):
        if method == 'frozen':
            a, b = a_hist[-1], b_hist[-1]
        elif method.startswith('mean'):
            w = int(method[4:])
            a = a_hist[-w:].mean(axis=0)
            cov = (b_hist[-w:] @ b_hist[-w:].swapaxes(-1,-2)).mean(axis=0)
            b = np.stack([covariance_to_diffusion(c, dt=1.) for c in cov])
        for stochastic in (0,1):
            x = np.broadcast_to(x0[:,None,:], (len(x0), members if stochastic else 1, 2)).copy().astype(float)
            for k in range(hmax):
                if method == 'state':
                    ids = bin_ids(x, coeff['edges'], settings['bins'])
                    ids_fit = coeff['nearest'][ids]
                    outside = np.any((x < coeff['edges'][:,0]) | (x > coeff['edges'][:,-1]), axis=-1)
                    diagnostics[stochastic,k] = [np.sum(ids != ids_fit), outside.sum()]
                    aa, bb = coeff['table_a'][ids_fit], coeff['table_b'][ids_fit]
                else:
                    aa, bb = a[:,None,:], b[:,None,:,:]
                x += aa*DT
                if stochastic:
                    x += np.einsum('...ij,...j->...i', bb, noise[k])*np.sqrt(DT)
                if not np.isfinite(x).all():
                    raise FloatingPointError(f'Nonfinite SDE trajectory: {origin}, {method}, lead {k+1}')
                means[j,stochastic,:,:,k] = x.mean(axis=1)
                if stochastic:
                    quantiles[j,:,:,:,k] = np.quantile(x,[.05,.95],axis=1)
    return means, quantiles, diagnostics


def evaluation_path(bundle, model, split, variant='raw_calendar'):
    files = sorted((bundle/'evaluations'/variant/model/split).glob('*/predictions.npz'))
    if len(files) != 1:
        raise ValueError(f'Expected exactly one full-point evaluation for {variant}/{model}/{split}; found {len(files)}')
    return files[0]


def load_forecasts(path, model, config, dataset, split, variant='raw_calendar'):
    meta = read_json(path.with_name('metrics.json'))
    checks = dict(model=model, split=split, target_mode='raw', calendar_features=(variant=='raw_calendar'),
                  feature_set=config['feature_set'], points=list(dataset.point_ids), samples_per_day=24,
                  input_length=config['input_length'], horizon=config['horizon'],
                  eval_stride=config['eval_stride'], feature_dataset_fingerprint=config['features_sha256'])
    for key,value in checks.items():
        if meta.get(key) != value:
            raise ValueError(f'Evaluation metadata mismatch {path}: {key}')
    with np.load(path, allow_pickle=False) as z:
        d = {k:z[k] for k in ('prediction','target','persistence','seasonal_ar1','seasonal_climatology','origins','dates')}
    s = config['split']; h = config['horizon']
    expected = np.arange(max(config['input_length']-1,s[split+'_start']-1),s[split+'_end']-h,config['eval_stride'],dtype=np.int64)
    if not np.array_equal(d['origins'],expected) or not np.array_equal(d['dates'],dataset.dates[expected+1]):
        raise ValueError(f'Origin/date mismatch: {path}')
    if meta['n_origins'] != len(expected):
        raise ValueError(f'Origin count mismatch: {path}')
    shape = (len(expected),dataset.n_points,2,h)
    for key in ('prediction','target','persistence','seasonal_ar1','seasonal_climatology'):
        if d[key].shape != shape or not np.isfinite(d[key]).all():
            raise ValueError(f'Invalid {key}: {path}')
    expected_target = np.asarray(dataset.values[expected[:,None]+np.arange(1,h+1)]).transpose(0,2,3,1)
    if not np.array_equal(d['target'], expected_target):
        raise ValueError(f'Target differs from centers.npy: {path}')
    if not np.array_equal(d['persistence'],np.broadcast_to(dataset.values[expected][...,None],shape)):
        raise ValueError(f'Persistence differs from last observed values: {path}')
    return d


def check_support(ref, other):
    for key in ('target','persistence','seasonal_ar1','seasonal_climatology','origins','dates'):
        if not np.array_equal(ref[key],other[key]):
            raise ValueError(f'Forecasts differ in support or baseline: {key}')


def blend(nn, short, hours, weight):
    """First lead has weight lambda; lead hours has weight zero; later unchanged."""
    result = nn.copy()
    w = weight*np.maximum(0.,1.-np.arange(hours)/max(1,hours-1))
    result[...,:hours] += w*(short[...,:hours]-nn[...,:hours])
    return result


def mse(pred,target):
    return float(np.mean((pred-target)**2,dtype=np.float64))


def score(pred, target, base, sar, take):
    rows = {}
    for h in (1,3,6,12,24,48,168):
        if h > target.shape[-1]: continue
        y = target[take,...,:h]
        p = pred[take,...,:h]
        m = mse(p,y); b = mse(base[take,...,:h],y); s = mse(sar[take,...,:h],y)
        rows[f'h{h}'] = dict(rmse=float(np.sqrt(m)), skill_vs_nn=None if b==0 else 1-m/b,
                              skill_vs_sar=None if s==0 else 1-m/s)
    for day in (1,7):
        h = day*24
        if h > target.shape[-1]: continue
        def daily(x): return x[take,...,:h].reshape(len(take),*x.shape[1:-1],day,24).mean(-1)
        y = daily(target); m = mse(daily(pred),y); b = mse(daily(base),y); s = mse(daily(sar),y)
        rows[f'daily{day}'] = dict(rmse=float(np.sqrt(m)),skill_vs_nn=None if b==0 else 1-m/b,
                                  skill_vs_sar=None if s==0 else 1-m/s)
    return rows


def tune(nn, short, target, cal, settings):
    """Choose on calibration ONLY; objective is pooled MSE of the first 24 hours."""
    best = None; rows = []
    hscore = min(24,nn.shape[-1])
    for h in settings['correction_hours']:
        for w in settings['weights']:
            pred = blend(nn[cal,...,:max(hscore,h)], short[cal], h, w)
            value = mse(pred[...,:hscore],target[cal,...,:hscore])
            rows.append(dict(hours=h,weight=w,calibration_mse=value))
            key = (value,w,h)  # prefer no/smaller correction when tied
            if best is None or key < best[0]: best = (key,dict(hours=h,weight=w))
    return best[1],rows


def evaluate_model(name, nn, target, sar, methods, short, controls, settings, cal, hold,
                   split, prior, dest, origins, dates):
    dest.mkdir(parents=True,exist_ok=True)
    selected, candidates, rows, predictions = {}, [], [], []
    labels = []
    def add(label,pred,params):
        labels.append(label); predictions.append(pred[...,:max(settings['correction_hours'])].astype(np.float32))
        for group,take in [('calibration',cal),('holdout' if split=='val' else 'test',hold)]:
            if not len(take): continue
            for period,v in score(pred,target,nn,sar,take).items():
                rows.append(dict(model=name,variant=label,subset=group,n_origins=len(take),period=period,**params,**v))
    add('nn',nn,dict(hours=0,weight=0.))
    inputs = {f'{method}_{kind}':short[j,k] for j,method in enumerate(methods) for k,kind in enumerate(('A','AB'))}
    inputs.update(controls)
    for label, p in inputs.items():
        if split=='val':
            params, grid=tune(nn,p,target,cal,settings)
            candidates.extend(dict(variant=label,**row) for row in grid)
        else:
            params=prior[label]
        selected[label]=params
        pred=blend(nn,p,**params)
        add(label,pred,params)
    # Point/channel scores on untouched holdout (or final test), every selected variant.
    detail=[]
    y=target[hold]; base=nn[hold]
    for label,prefix in zip(labels,predictions):
        for lead in (1,3,6,12,24):
            if lead>target.shape[-1]: continue
            pred=prefix[hold,...,:lead].astype(float)
            if pred.shape[-1]<lead:
                pred=np.concatenate((pred,base[...,pred.shape[-1]:lead]),axis=-1)
            err=((pred-y[...,:lead])**2).mean(axis=(0,3))
            ref=((base[...,:lead]-y[...,:lead])**2).mean(axis=(0,3))
            for i in range(len(ref)):
                for c in range(2):
                    detail.append(dict(model=name,variant=label,point=f'P{i+1}',channel=('sensible','latent')[c],hours=lead,
                                       rmse=float(np.sqrt(err[i,c])),skill_vs_nn=None if ref[i,c]==0 else float(1-err[i,c]/ref[i,c])))
    write_json(dest/'selection.json',selected)
    if candidates: write_csv(dest/'calibration_grid.csv',candidates)
    write_csv(dest/'metrics.csv',rows); write_csv(dest/'per_point.csv',detail)
    write_npz(dest/'corrected_prefixes.npz',variants=np.asarray(labels), prediction=np.stack(predictions),
              target=target[...,:max(settings['correction_hours'])].astype(np.float32), origins=origins, dates=dates,
              calibration_indices=cal, holdout_indices=hold)
    return rows,detail


def write_csv(path, rows):
    if not rows: return
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def run(args):
    _load_sp_dependencies()
    root=data_root(args.data_root)
    bundle=(args.experiment_dir or root/'Forecast/experiments/hourly_h336_o168_seed42').resolve()
    config=read_json(bundle/'experiment_config.json')
    if config['samples_per_day']!=24 or config['feature_set']!='flux':
        raise ValueError('This experiment expects hourly paired flux data')
    if args.seed<0 or args.workers<1 or args.bins<1 or args.components<1 or args.n_init<1 or args.min_group_size<2 or args.reg_covar<=0 or args.members<2 or args.members%2:
        raise ValueError('Invalid SP settings; members must be positive and even')
    args.average_hours=sorted(set(args.average_hours)); args.correction_hours=sorted(set(args.correction_hours)); args.weights=sorted(set([0.,*args.weights]))
    if min(args.average_hours)<2 or min(args.correction_hours)<2 or max(args.correction_hours)>config['horizon'] or any(not 0<=w<=1 for w in args.weights):
        raise ValueError('Invalid averaging/correction horizons or weights')
    if args.limit_origins is not None and (args.split!='val' or args.limit_origins<4):
        raise ValueError('Pilot requires validation and at least four origins')
    dest=(args.output_dir or bundle/('sde_sp_pilot' if args.limit_origins else 'sde_sp')).resolve()
    settings={k:getattr(args,k) for k in ('bins','components','n_init','min_group_size','reg_covar','average_hours','correction_hours','weights','members','seed')}
    settings.update(version=VERSION,dt_days=DT,features_sha256=config['features_sha256'],
                    input_length=config['input_length'],horizon=config['horizon'],split_boundaries=config['split'],
                    point_ids=config['point_ids'],limit_origins=args.limit_origins,estimator='SP',
                    state_policy='last completed transition table; nearest populated bin; current endpoint lookup',
                    averaging_policy='mean A, mean BBT; symmetric PSD root')
    dataset=PointDataset(config['flux_dataset_dir'],samples_per_day=24)
    if (list(dataset.point_ids)!=config['point_ids'] or len(dataset.dates)!=config['n_dates'] or
        str(dataset.dates[0])!=config['dates_start'] or str(dataset.dates[-1])!=config['dates_end'] or
        checksum_features(Path(config['features_dir']))!=config['features_sha256']):
        raise ValueError('Dataset differs from original experiment')
    xy=np.asarray([(p['grid_y'],p['grid_x']) for p in dataset.points],dtype=int)
    mask=read_ocean_mask(root)
    if not mask[xy[:,0],xy[:,1]].all(): raise ValueError('Point on land')
    settings['mask_sha256']=hashlib.sha256(mask.tobytes()).hexdigest()
    settings['point_grid_yx']=xy.tolist()
    models=list(dict.fromkeys(args.models))
    ref=load_forecasts(evaluation_path(bundle,models[0],args.split),models[0],config,dataset,args.split)
    for model in models[1:]:
        d=load_forecasts(evaluation_path(bundle,model,args.split),model,config,dataset,args.split);check_support(ref,d);del d
    # DLinear raw without calendar is a strong short-term non-SDE control, if available.
    controls_paths=list((bundle/'evaluations/raw_no_calendar/dlinear'/args.split).glob('*/predictions.npz'))
    if len(controls_paths)>1: raise ValueError('Ambiguous DLinear control')
    settings['dlinear_raw_control']=bool(controls_paths)
    ctrl=None
    if controls_paths:
        d=load_forecasts(controls_paths[0],'dlinear',config,dataset,args.split,'raw_no_calendar');check_support(ref,d);ctrl=d['prediction'];del d
    take=np.arange(len(ref['origins']))
    if args.limit_origins:
        if args.limit_origins>=len(take): raise ValueError('Pilot subset must be smaller than full validation')
        take=take[np.linspace(0,len(take)-1,args.limit_origins,dtype=int)]
    origins=ref['origins'][take]; dates=ref['dates'][take]
    if args.split=='val':
        mid=len(origins)//2
        hold=np.arange(mid,len(origins))
        # Purge calibration forecasts whose full 168h targets would overlap holdout.
        cal=np.flatnonzero(origins+config['horizon'] <= origins[mid])
        if not len(cal): raise ValueError('No calibration origins after purging overlap')
    else:
        cal=np.empty(0,dtype=int); hold=np.arange(len(origins))
    first=dataset.dates[origins[0]-max(settings['average_hours'])]; last=dataset.dates[origins[-1]]
    if origins[0]<max(settings['average_hours']): raise ValueError('Insufficient past observations')
    records=source_records(root,first,last)
    # Include implementation versions in cache and calibration compatibility checks.
    import inspect
    settings['sp_source_sha256']=hashlib.sha256(Path(inspect.getfile(estimate_sp_2d)).read_bytes()).hexdigest()
    settings['grouping_source_sha256']=hashlib.sha256(Path(inspect.getfile(prepare_pair_transition)).read_bytes()).hexdigest()
    print(f'[setup] models={models} split={args.split} origins={len(origins)} cal={len(cal)} holdout={len(hold)}',flush=True)
    print(f'[setup] map endpoints {first}..{last}; output={dest}; SP workers={args.workers}',flush=True)
    # Check first/last alignment even in dry-run; no full coefficient calculation.
    maps=HourlyMaps(records)
    for idx in (origins[0]-max(settings['average_hours']),origins[-1]):
        f=maps.read(dataset.dates[idx]); actual=np.stack([v[xy[:,0],xy[:,1]] for v in f],axis=-1)
        if not np.allclose(actual,dataset.values[idx],rtol=1e-6,atol=1e-4): raise ValueError('Map/center mismatch in preflight')
    del maps
    if args.dry_run:
        print('[dry-run] Input metadata, baseline support and endpoint alignment OK; no files written.',flush=True);return
    dest.mkdir(parents=True,exist_ok=True)
    bind_config(dest/'config.json',settings)
    out=dest/'analysis'/args.split; out.mkdir(parents=True,exist_ok=True)
    if args.split=='test':
        for model in models:
            if not (dest/'analysis/val'/model/'selection.json').is_file():
                raise FileNotFoundError(f'No validation selection for {model}; run full validation first')
    cache=dest/'cache'/args.split;cache.mkdir(parents=True,exist_ok=True)
    bind_config(cache/'sources.json',records)
    init=(records,str(dataset.path),mask,xy,settings,str(cache))
    if args.workers==1:
        init_worker(*init)
        jobs=map(coefficients_one,map(int,origins))
        pool=None
    else:
        pool=ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=init)
        jobs=pool.map(coefficients_one,map(int,origins),chunksize=1)
    means=[]; quantiles=[]; diagnostics=[]; group_stats=[]
    try:
        for i,path in enumerate(jobs):
            with np.load(path,allow_pickle=False) as z: coeff={k:z[k] for k in z.files}
            m,q,d=sde_forecasts(dataset.values[origins[i]],coeff,settings,int(origins[i]))
            means.append(m.astype(np.float32));quantiles.append(q.astype(np.float32));diagnostics.append(d);group_stats.append(coeff['diagnostics'])
            if i==0 or (i+1)%10==0 or i+1==len(origins): print(f'[SP] {i+1}/{len(origins)} origins',flush=True)
    finally:
        if pool: pool.shutdown(cancel_futures=True)
    # [method, A/AB, origin, point, channel, lead]
    short=np.stack(means,axis=2); q=np.stack(quantiles,axis=2)
    methods=['frozen',*[f'mean{w}' for w in settings['average_hours']],'state']
    write_npz(out/'sde_forecasts.npz',methods=np.asarray(methods),kinds=np.asarray(['A','AB']),
              prediction=short,ab_quantiles=q,quantile_levels=np.array([.05,.95]),origins=origins,dates=dates,
              state_diagnostics=np.stack(diagnostics),group_diagnostics=np.stack(group_stats),
              calibration_indices=cal,holdout_indices=hold)
    target=ref['target'][take].astype(float); sar=ref['seasonal_ar1'][take].astype(float)
    hmax=max(settings['correction_hours']); y=target[hold,...,:hmax]
    standalone=[]
    for j,method in enumerate(methods):
        for k,kind in enumerate(('A','AB')):
            for lead in (1,3,6,12,24,48):
                if lead>hmax: continue
                v=short[j,k,hold,...,:lead].astype(float); yy=y[...,:lead]
                row=dict(method=method,kind=kind,hours=lead,rmse=float(np.sqrt(mse(v,yy))),coverage90=None,mean_width90=None)
                if k==1:
                    lo=q[j,0,hold,...,:lead]; hi=q[j,1,hold,...,:lead]
                    row.update(coverage90=float(np.mean((yy>=lo)&(yy<=hi))),mean_width90=float(np.mean(hi-lo)))
                standalone.append(row)
    write_csv(out/'standalone_sde.csv',standalone)
    controls={'sar':sar[...,:hmax],'persistence':ref['persistence'][take,...,:hmax].astype(float)}
    if ctrl is not None: controls['dlinear_raw']=ctrl[take,...,:hmax].astype(float)
    # DLinear is also available in raw_calendar, unless absent for this split.
    if 'dlinear' in models and ctrl is None:
        d=load_forecasts(evaluation_path(bundle,'dlinear',args.split),'dlinear',config,dataset,args.split)
        controls['dlinear_raw_calendar']=d['prediction'][take,...,:hmax].astype(float)
    all_rows=[]; all_detail=[]
    for model in models:
        d=load_forecasts(evaluation_path(bundle,model,args.split),model,config,dataset,args.split);check_support(ref,d)
        prior=read_json(dest/'analysis/val'/model/'selection.json') if args.split=='test' else None
        rows,detail=evaluate_model(model,d['prediction'][take].astype(float),target,sar,methods,short,controls,settings,cal,hold,args.split,prior,out/model,origins,dates)
        all_rows+=rows;all_detail+=detail
        print(f'[saved] {model}: {out/model}',flush=True)
    write_csv(out/'summary.csv',all_rows);write_csv(out/'per_point.csv',all_detail)
    write_json(out/'manifest.json',dict(settings=settings,models=models,split=args.split,n_origins=len(origins),
              calibration_count=len(cal),holdout_count=len(hold),first_origin=str(dataset.dates[origins[0]]),
              last_origin=str(dataset.dates[origins[-1]]),holdout_first_origin=str(dataset.dates[origins[hold[0]]]),
              correction_prefix_hours=hmax,after_prefix='unchanged original neural forecast',
              group_diagnostic_columns=['nearest_fallback','outside_edges','fitted_bins','nonconverged_bins'],
              state_diagnostic_columns=['nearest_fallback','outside_edges'],
              note='Only analysis/ is needed for review. Cache contains SP fits for restart. No future maps used.'))
    print(f'[done] {out}',flush=True)


# ---------------------------------------------------------------------------
# Cache-only spectral experiment. SP drift, bins, nearest mapping and
# Euler-Maruyama time step are identical to the existing state_AB method.
# ---------------------------------------------------------------------------
MARGINAL_NAMES = ('mse', 'mae', 'bias', 'crps', 'coverage90', 'width90')
JOINT_NAMES = ('energy_score', 'variogram_score_p05', 'forecast_cross_cov',
               'error_cross_product', 'joint_coverage90')


def spectral_roots(coeff, bins, ranks, families):
    """Return variants' diffusion roots and diagnostics for the valid SP cells.

    SVD operates on a zero-filled *table* of fitted-cell mixed moment rates,
    not on a local 2x2 B. Sparse cells are filled through the original nearest
    lookup only after reconstruction. Preserve local diagonal variances for
    cov/moment ranks; enforce PSD through the Cauchy-Schwarz bound.
    """
    valid = coeff['counts'] > 0
    b = coeff['table_b'][valid].astype(float)
    a = coeff['table_a'][valid].astype(float)
    cov = b @ b.swapaxes(-1,-2)
    ev, u = np.linalg.eigh(cov)
    ev = np.maximum(ev, 0.)
    def root(c):
        w, v = np.linalg.eigh(c)
        return (v * np.sqrt(np.maximum(w,0.))[:,None,:]) @ v.swapaxes(-1,-2)
    total = ev.sum(-1)
    frac = np.divide(ev[:,1], total, out=np.ones_like(total), where=total>0.)
    local1 = (u * np.sqrt(ev * [0.,1.])[:,None,:]) @ u.swapaxes(-1,-2)
    diagonal = np.sqrt(np.diagonal(cov,axis1=-2,axis2=-1))[:,:,None] * np.eye(2)
    roots = [b, np.zeros_like(b), local1, diagonal]
    labels = ['full','drift','local1','cross0']
    diagnostics = []
    def add(label, **kwargs):
        diagnostics.append(dict(variant=label,fitted_cells=int(valid.sum()),
            local_trace_fraction_median=None, frobenius_fraction_preclip=None,
            psd_clipped_fraction=None, relative_frobenius_error_postclip=None,
            postclip_table_rank=None))
        diagnostics[-1].update(kwargs)
    add('full',local_trace_fraction_median=1.)
    add('drift',local_trace_fraction_median=0.)
    add('local1',local_trace_fraction_median=float(np.median(frac)))
    add('cross0',local_trace_fraction_median=1.)
    cap = np.sqrt(cov[:,0,0]*cov[:,1,1])
    spectra = {}
    for family in families:
        shift = DT*a[:,0]*a[:,1] if family=='moment' else np.zeros(len(a))
        table = np.zeros(bins*bins)
        table[valid] = cov[:,0,1]+shift
        matrix = table.reshape(bins,bins)
        U,s,Vt = np.linalg.svd(matrix,full_matrices=False)
        spectra[family] = s
        norm2 = float(s@s)
        for r in ranks:
            label = f'{family}{r}'
            reconstructed = ((U[:,:r]*s[:r]) @ Vt[:r]).ravel()
            candidate = reconstructed[valid]-shift
            clipped = np.clip(candidate,-cap,cap)
            c = cov.copy()
            c[:,0,1] = c[:,1,0] = clipped
            roots.append(root(c)); labels.append(label)
            final_table = np.zeros_like(table)
            final_table[valid] = clipped+shift
            add(label,local_trace_fraction_median=1.,
                frobenius_fraction_preclip=float(s[:r]@s[:r]/norm2) if norm2 else 1.,
                psd_clipped_fraction=float(np.mean(np.abs(candidate)>cap+1e-10)),
                relative_frobenius_error_postclip=float(np.linalg.norm(final_table-table)/np.sqrt(norm2)) if norm2 else 0.,
                postclip_table_rank=int(np.linalg.matrix_rank(final_table.reshape(bins,bins))))
    all_roots = np.full((len(roots),bins*bins,2,2),np.nan)
    all_roots[:,valid] = np.stack(roots)
    # After reconstruction retain exactly the old sparse cell policy.
    return labels, all_roots[:,coeff['nearest']], diagnostics, spectra


def spectral_cache(path, origin, date, x0, bins, min_group_size):
    with np.load(path,allow_pickle=False) as z:
        coeff = {k:z[k] for k in ('origin','date','counts','edges','nearest','table_a','table_b','a','b')}
    if int(coeff['origin'])!=int(origin) or np.datetime64(coeff['date'],'h')!=date-np.timedelta64(1,'h'):
        raise ValueError(f'Origin/date mismatch: {path}')
    n = bins*bins
    valid = coeff['counts']>0
    if (valid.shape!=(n,) or not valid.any() or np.any(coeff['counts'][valid]<min_group_size)
        or coeff['edges'].shape!=(2,bins+1) or not np.isfinite(coeff['edges']).all()
        or np.any(np.diff(coeff['edges'],axis=1)<0)
        or coeff['table_a'].shape!=(n,2) or coeff['table_b'].shape!=(n,2,2)
        or not np.isfinite(coeff['table_a'][valid]).all()
        or not np.isfinite(coeff['table_b'][valid]).all()
        or coeff['nearest'].shape!=(n,) or coeff['nearest'].dtype.kind not in 'iu'
        or np.any(coeff['nearest']<0) or np.any(coeff['nearest']>=n)
        or not valid[coeff['nearest']].all()
        or not np.array_equal(coeff['nearest'],nearest_fitted(np.flatnonzero(valid),bins))):
        raise ValueError(f'Invalid fitted SP table: {path}')
    ids = coeff['nearest'][bin_ids(x0,coeff['edges'],bins)]
    if not (np.allclose(coeff['table_a'][ids],coeff['a'][-1],rtol=1e-10,atol=1e-10)
            and np.allclose(coeff['table_b'][ids],coeff['b'][-1],rtol=1e-10,atol=1e-10)):
        raise ValueError(f'Last observed point coefficients mismatch: {path}')
    return coeff


def spectral_scores(x, y, sorted_x, dispersion, energy_dispersion, w=1., nn=None):
    """Marginal and bivariate scores per point, with sums not conditioned on y.
    x: (point,member,channel), y: (point,channel).
    CRPS = E|X-y| - 0.5 E|X-X'| (exact empirical ensemble).
    ES pair term is Monte Carlo over random permutations of ensemble indices.
    Joint metrics compare sensible and latent at one point, not spatial covariance.
    """
    if nn is not None:
        x = w*x+(1.-w)*nn[:,None,:]
        lo = w*sorted_x[0]+(1.-w)*nn
        hi = w*sorted_x[1]+(1.-w)*nn
    else:
        lo,hi = sorted_x
    dx = x-y[:,None,:]
    mean = x.mean(axis=1)
    err = mean-y
    mae_ensemble = np.abs(dx).mean(axis=1)
    inside = (lo<=y)&(y<=hi)
    marginal = np.stack((err**2,np.abs(err),err,mae_ensemble-w*dispersion,inside,hi-lo),axis=-1)
    # Same W/m2 units for both fluxes: no implicit standardization.
    energy = np.sqrt(np.sum(dx*dx,axis=-1)).mean(axis=1)-w*energy_dispersion
    vs = (np.sqrt(np.abs(y[:,0]-y[:,1])) -
          np.sqrt(np.abs(x[:,:,0]-x[:,:,1])).mean(axis=1))**2
    centered = x-mean[:,None,:]
    cross = (centered[:,:,0]*centered[:,:,1]).mean(axis=1)
    joint = np.stack((energy,vs,cross,err[:,0]*err[:,1],inside.all(axis=-1)),axis=-1)
    return mean, marginal.mean(axis=0), joint.mean(axis=0)


def spectral_one(job):
    path, origin, date, x0, target, nn, weights, settings = job
    bins, members, hmax = settings['bins'],settings['members'],settings['hours']
    coeff = spectral_cache(path,origin,date,x0,bins,settings['min_group_size'])
    labels, roots, diag, spectra = spectral_roots(coeff,bins,settings['ranks'],settings['families'])
    nv, npnt, nm = len(labels),len(x0),len(nn)
    rng = np.random.default_rng(np.random.SeedSequence([settings['seed'],int(origin)]))
    noise = rng.standard_normal((hmax,npnt,members//2,2))
    noise = np.concatenate((noise,-noise),axis=2)
    # A separate RNG keeps the old noise stream bit-for-bit unchanged.
    erng = np.random.default_rng(np.random.SeedSequence([settings['seed'],int(origin),991]))
    permutations = [erng.permutation(members) for _ in range(settings['energy_pairs'])]
    sorted_coef = (2*np.arange(members)+1-members)/(members**2)
    a = coeff['table_a'][coeff['nearest']]
    x = np.broadcast_to(x0[None,:,None,:],(nv,npnt,members,2)).copy().astype(float)
    means = np.empty((nv,npnt,2,hmax))
    bounds = np.empty((nv,2,npnt,2,hmax))
    marginal = np.empty((nv,nm+1,hmax,2,len(MARGINAL_NAMES)),dtype=np.float32)
    joint = np.empty((nv,nm+1,hmax,len(JOINT_NAMES)),dtype=np.float32)
    fallback = np.empty((nv,hmax,2),dtype=np.float32)
    vid = np.arange(nv)[:,None,None]
    qpos = np.array([.05,.95])*(members-1)
    qlo = np.floor(qpos).astype(int); qhi = np.ceil(qpos).astype(int)
    for k in range(hmax):
        ids = bin_ids(x,coeff['edges'],bins)
        outside = np.any((x<coeff['edges'][:,0])|(x>coeff['edges'][:,-1]),axis=-1)
        fallback[:,k,0] = (ids!=coeff['nearest'][ids]).mean((1,2))
        fallback[:,k,1] = outside.mean((1,2))
        x += a[ids]*DT
        x += np.einsum('...ij,...j->...i',roots[vid,ids],noise[k][None])*np.sqrt(DT)
        if not np.isfinite(x).all():
            raise FloatingPointError(f'Nonfinite ensemble at {origin}, lead {k+1}')
        y = target[...,k]
        for j in range(nv):
            xx = x[j]
            xs = np.sort(xx,axis=1)
            q = (xs[:,qlo,:]*(qhi-qpos+ (qlo==qhi))[None,:,None] +
                 xs[:,qhi,:]*(qpos-qlo)[None,:,None]).transpose(1,0,2)
            bounds[j,...,k] = q
            dispersion = np.einsum('pmc,m->pc',xs,sorted_coef)
            # O(member * number of permutations), rather than O(member^2).
            ed = np.zeros(npnt)
            for perm in permutations:
                dif = xx-xx[:,perm,:]
                ed += np.sqrt(np.sum(dif*dif,axis=-1)).mean(axis=1)
            ed *= .5/len(permutations)
            mean, marginal[j,0,k],joint[j,0,k] = spectral_scores(xx,y,q,dispersion,ed)
            means[j,...,k] = mean
            for m in range(nm):
                _,marginal[j,m+1,k],joint[j,m+1,k] = spectral_scores(
                    xx,y,q,dispersion,ed,w=weights[m,k],nn=nn[m,...,k])
    return means,bounds,marginal,joint,fallback,diag,spectra


def spectral_bundle(args):
    if args.experiment_dir:
        return args.experiment_dir.resolve()
    root = args.data_root or Path(os.environ.get('OCEAN_DATA_ROOT',Path.cwd()))
    suffix = Path('Forecast/experiments/hourly_h336_o168_seed42')
    candidates = [root/suffix,root/'DATA'/suffix]
    found = [p.resolve() for p in candidates if (p/'experiment_config.json').is_file()]
    if len(found)!=1:
        raise FileNotFoundError('Specify --experiment-dir with the exact existing hourly_h336_o168_seed42 directory')
    return found[0]


def spectral_read_forecast(path, model, config, split, origin, dates):
    meta = read_json(path.with_name('metrics.json'))
    checks = dict(model=model,split=split,target_mode='raw',calendar_features=True,
        feature_set='flux',points=config['point_ids'],samples_per_day=24,
        input_length=config['input_length'],horizon=config['horizon'],eval_stride=config['eval_stride'],
        feature_dataset_fingerprint=config['features_sha256'],n_origins=len(origin))
    for k,v in checks.items():
        if meta.get(k)!=v:
            raise ValueError(f'Metadata mismatch ({k}): {path}')
    with np.load(path,allow_pickle=False) as z:
        d = {k:z[k] for k in ('prediction','target','persistence','seasonal_ar1','seasonal_climatology','origins','dates')}
    if not np.array_equal(d['origins'],origin) or not np.array_equal(d['dates'],dates):
        raise ValueError(f'Origin/date mismatch: {path}')
    shape = (len(origin),len(config['point_ids']),2,config['horizon'])
    for k in ('prediction','target','persistence','seasonal_ar1','seasonal_climatology'):
        if d[k].shape!=shape or not np.isfinite(d[k]).all():
            raise ValueError(f'Invalid {k}: {path}')
    if not np.array_equal(d['persistence'],np.broadcast_to(d['persistence'][...,:1],shape)):
        raise ValueError(f'Persistence is not constant: {path}')
    return d


def spectral_weights(params,hmax):
    h,w = int(params['hours']),float(params['weight'])
    if h<2 or h>hmax or not 0<=w<=1:
        raise ValueError(f'Invalid saved state_AB selection: {params}')
    weights = np.zeros(hmax)
    weights[:h] = w*np.maximum(0.,1.-np.arange(h)/(h-1))
    return weights


def spectral_summary(marg,joint,labels,models,groups):
    summary, per_lead = [], []
    def row(j,m,sub,take,h,exact,channel):
        sl = slice(h-1,h) if exact else slice(None,h)
        a = marg[j,m,take,sl].mean(axis=(0,1))
        v = joint[j,m,take,sl].mean(axis=(0,1))
        aa = a.mean(0) if channel=='both' else a[('sensible','latent').index(channel)]
        md = dict(zip(MARGINAL_NAMES,map(float,aa)))
        md['rmse'] = float(np.sqrt(md.pop('mse')))
        jd = dict(zip(JOINT_NAMES,map(float,v))) if channel=='both' else {k:None for k in JOINT_NAMES}
        return dict(model=models[m],variant=labels[j],subset=sub,n_origins=len(take),
                    hours=h,channel=channel,**md,**jd)
    for sub,take in groups:
        if not len(take): continue
        for j in range(len(labels)):
            for m in range(len(models)):
                for h in range(1,marg.shape[3]+1):
                    for ch in ('both','sensible','latent'):
                        if h in (1,3,6,12,24):
                            summary.append(row(j,m,sub,take,h,False,ch))
                        per_lead.append(row(j,m,sub,take,h,True,ch))
    return summary,per_lead


def spectral_point_results(labels,models,means,nn,target,sar,params,groups,cal,hold,settings,split,prior):
    rows, detail, selected, grid = [], [], {}, []
    for m,model in enumerate(models):
        selected[model] = {}
        def add(variant,policy,p,pms):
            for sub,take in groups:
                if not len(take): continue
                for period,values in score(p,target,nn[m],sar,take).items():
                    rows.append(dict(model=model,variant=variant,policy=policy,subset=sub,n_origins=len(take),
                                     period=period,**pms,**values))
            e = ((p[hold,...,:24]-target[hold,...,:24])**2).mean((0,3))
            base = ((nn[m,hold,...,:24]-target[hold,...,:24])**2).mean((0,3))
            for i,name in enumerate(settings['point_ids']):
                for c,ch in enumerate(('sensible','latent')):
                    detail.append(dict(model=model,variant=variant,policy=policy,point=name,channel=ch,
                        rmse24=float(np.sqrt(e[i,c])),skill_vs_nn=None if not base[i,c] else float(1-e[i,c]/base[i,c])))
        add('nn','baseline',nn[m],dict(hours=0,weight=0.))
        add('sar','baseline',sar,dict(hours=0,weight=0.))
        for j,label in enumerate(labels):
            add(label,'fixed',blend(nn[m],means[j],**params[model]),params[model])
            if split=='val':
                pp, candidates = tune(nn[m],means[j],target,cal,settings)
                grid.extend(dict(model=model,variant=label,**c) for c in candidates)
            elif prior is not None:
                pp = prior[model][label]
            else:
                continue
            selected[model][label] = pp
            add(label,'retuned',blend(nn[m],means[j],**pp),pp)
    return rows,detail,selected,grid


def spectral_bootstrap(marg,joint,labels,models,hold,settings):
    n=len(hold)
    # Daily releases. Circular resampling of contiguous 14-day blocks.
    if n<28 or settings['bootstrap']==0 or settings['limit_origins'] is not None:
        return []
    rng=np.random.default_rng(np.random.SeedSequence([settings['seed'],813]))
    block=14
    ix=(rng.integers(0,n,(settings['bootstrap'],(n+block-1)//block,1))+np.arange(block))%n
    ix=ix.reshape(settings['bootstrap'],-1)[:,:n]
    series = {'mse24':marg[...,0].mean(axis=(3,4)),
              'crps24':marg[...,3].mean(axis=(3,4)),
              'energy24':joint[...,0].mean(axis=3),
              'variogram24':joint[...,1].mean(axis=3)}
    rows=[]
    for metric,a in series.items():
        for m,model in enumerate(models):
            ref=a[0,m,hold].astype(float)
            ref_b=ref[ix].mean(1)
            for j,label in enumerate(labels):
                val=a[j,m,hold].astype(float)
                delta=val[ix].mean(1)-ref_b
                lo,hi=np.quantile(delta,[.025,.975])
                rows.append(dict(model=model,variant=label,metric=metric,reference='full',n_origins=n,
                    block_days=block,replicates=settings['bootstrap'],delta=float(val.mean()-ref.mean()),
                    lower95=float(lo),upper95=float(hi),
                    relative_delta_pct=float(100*(val.mean()-ref.mean())/ref.mean()) if ref.mean()!=0 else None))
    return rows


def run_spectral(args):
    bundle=spectral_bundle(args)
    sp=(args.sp_dir or bundle/'sde_sp').resolve()
    split=args.split
    config=read_json(bundle/'experiment_config.json')
    old=read_json(sp/'config.json')
    if (old.get('estimator')!='SP' or old.get('limit_origins') is not None
        or old['dt_days']!=DT or config['samples_per_day']!=24 or config['feature_set']!='flux'
        or old['features_sha256']!=config['features_sha256']
        or old['point_ids']!=config['point_ids'] or old['input_length']!=config['input_length']
        or old['horizon']!=config['horizon'] or old['split_boundaries']!=config['split']
        or config['eval_stride']!=24):
        raise ValueError('SP cache is not the matching full hourly raw_calendar experiment')
    ranks=sorted(set(args.spectral_ranks)); families=list(dict.fromkeys(args.spectral_families))
    if (not ranks or min(ranks)<1 or max(ranks)>=old['bins'] or args.members<2 or args.members%2
        or args.workers<1 or args.seed<0 or args.energy_pairs<1 or args.bootstrap<0
        or max(old['correction_hours'])!=24 or config['horizon']<24):
        raise ValueError('Invalid spectral settings (use ranks 1..bins-1, full is tested separately; even members)')
    outroot=(args.output_dir or bundle/('sde_sp_spectral_pilot' if args.limit_origins else 'sde_sp_spectral')).resolve()
    if outroot==sp or sp in outroot.parents or outroot==bundle:
        raise ValueError('Choose a separate output directory, not the SP input or experiment directory')
    out=outroot/'analysis'/split
    oldout=sp/'analysis'/split
    settings=dict(version=1,estimator='SP cache only',split=split,bins=old['bins'],
        min_group_size=old['min_group_size'],members=args.members,seed=args.seed,hours=24,ranks=ranks,
        families=families,energy_pairs=args.energy_pairs,bootstrap=args.bootstrap,
        limit_origins=args.limit_origins,point_ids=config['point_ids'],features_sha256=config['features_sha256'],
        correction_hours=old['correction_hours'],weights=old['weights'])
    with np.load(oldout/'sde_forecasts.npz',allow_pickle=False) as z:
        origin=z['origins']; dates=z['dates'].astype('datetime64[h]')
        cal0=z['calibration_indices']; hold0=z['holdout_indices']
        j=list(z['methods']).index('state'); k=list(z['kinds']).index('AB')
        archived=z['prediction'][j,k].copy()
    sb=config['split']; h=config['horizon']
    expected=np.arange(max(config['input_length']-1,sb[split+'_start']-1),sb[split+'_end']-h,config['eval_stride'])
    expected_dates=np.datetime64(config['dates_start'],'h')+(expected+1).astype('timedelta64[h]')
    if not np.array_equal(origin,expected) or not np.array_equal(dates,expected_dates):
        raise ValueError('SP archive origins/dates do not match experiment config')
    if split=='val':
        mid=len(origin)//2; expected_hold=np.arange(mid,len(origin))
        expected_cal=np.flatnonzero(origin+h<=origin[mid])
    else:
        expected_hold=np.arange(len(origin)); expected_cal=np.empty(0,dtype=int)
    if not np.array_equal(cal0,expected_cal) or not np.array_equal(hold0,expected_hold):
        raise ValueError('Archived calibration/holdout differs from original purged split')
    take=np.arange(len(origin))
    if args.limit_origins is not None:
        if split!='val' or not 4<=args.limit_origins<len(take):
            raise ValueError('Pilot requires 4+ validation origins, fewer than the full run')
        take=take[np.linspace(0,len(take)-1,args.limit_origins,dtype=int)]
    cal=np.flatnonzero(np.isin(take,cal0)); hold=np.flatnonzero(np.isin(take,hold0))
    if split=='val' and (not len(cal) or not len(hold)):
        raise ValueError('Pilot must include calibration and holdout')
    groups=[('calibration',cal),('holdout' if split=='val' else 'test',hold)]
    models=list(dict.fromkeys(args.models))
    settings['models']=models
    ref=None; preds=[]; params={}
    import time
    for model in models:
        d=spectral_read_forecast(evaluation_path(bundle,model,split),model,config,split,origin,dates)
        if ref is None: ref={k:v for k,v in d.items() if k!='prediction'}
        else: check_support(ref,d)
        preds.append(d['prediction'][take].astype(float)); del d
        params[model]=read_json(sp/'analysis/val'/model/'selection.json')['state_AB']
    weights=np.stack([spectral_weights(params[m],24) for m in models])
    settings['fixed_state_ab_selection']=params
    nn=np.stack(preds); del preds
    target=ref['target'][take].astype(float); sar=ref['seasonal_ar1'][take].astype(float)
    x0=ref['persistence'][take,...,0].astype(float)
    origin=origin[take]; dates=dates[take]; archived=archived[take]; del ref
    paths=[sp/'cache'/split/f'{int(o)}.npz' for o in origin]
    missing=[p for p in paths if not p.is_file()]
    if missing: raise FileNotFoundError(f'Missing {len(missing)} SP cache files; first: {missing[0]} (no automatic refit)')
    # Validate all cache entries in dry-run; repeat the validation in workers.
    labels=None
    for i in range(len(paths)):
        coeff=spectral_cache(paths[i],origin[i],dates[i],x0[i],old['bins'],old['min_group_size'])
        if labels is None: labels=spectral_roots(coeff,old['bins'],ranks,families)[0]
    print(f'[spectral] {len(origin)} origins: cal={len(cal)} holdout/test={len(hold)}; {len(labels)} variants; {args.members} members',flush=True)
    print(f'[spectral] models={models}; output={out}; workers={args.workers}',flush=True)
    if args.dry_run:
        print('[dry-run] Forecast support, SP archive, every selected cache and saved weights OK. No output written.',flush=True)
        return
    # Bind restart files to the exact code, chosen origins and input data.
    digest=hashlib.sha256()
    for a0 in (origin,dates.astype('int64'),x0,target,sar,nn,archived):
        digest.update(memoryview(np.ascontiguousarray(a0)).cast('B'))
    for path in paths:
        digest.update(path.read_bytes())
    settings['input_sha256']=digest.hexdigest()
    settings['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    bind_config(out/'config.json',settings)
    restart=outroot/'work_cache'/split; restart.mkdir(parents=True,exist_ok=True)
    bind_config(restart/'config.json',settings)
    # A stale complete marker should never describe a partially rerun experiment.
    (out/'manifest.json').unlink(missing_ok=True)
    checkpoints=[restart/f'{int(o)}.npz' for o in origin]
    pending=[i for i,path in enumerate(checkpoints) if not path.is_file()]
    print(f'[restart] {len(origin)-len(pending)} completed origins, {len(pending)} remaining',flush=True)
    jobs=((paths[i],int(origin[i]),dates[i],x0[i],target[i,...,:24],nn[:,i,...,:24],weights,settings)
          for i in pending)
    start=time.monotonic()
    pool=None
    if args.workers==1 or not pending: results=iter(map(spectral_one,jobs))
    else:
        pool=ProcessPoolExecutor(max_workers=args.workers)
        results=iter(pool.map(spectral_one,jobs,chunksize=1))
    means=[]; bounds=[]; marg=[]; joint=[]; fallback=[]; diagnostics=[]; spectra=[]
    maxdiff=0.
    try:
        pending_set=set(pending)
        for i,checkpoint in enumerate(checkpoints):
            if i in pending_set:
                mu,q,ma,jo,fa,di,se=next(results)
            else:
                with np.load(checkpoint,allow_pickle=False) as z:
                    mu,q,ma,jo,fa=(z[k] for k in ('mean','quantiles','marginal','joint','fallback'))
                    di=json.loads(str(z['diagnostics']))
                    se={k:np.asarray(v) for k,v in json.loads(str(z['spectra'])).items()}
            if args.members==old['members'] and args.seed==old['seed']:
                maxdiff=max(maxdiff,float(np.max(np.abs(mu[0]-archived[i]))))
                if not np.allclose(mu[0],archived[i],rtol=2e-6,atol=2e-4):
                    raise ValueError(f'Full state_AB failed archive reproduction for origin {origin[i]} (max diff {maxdiff})')
            if i in pending_set:
                write_npz(checkpoint,mean=mu,quantiles=q,marginal=ma,joint=jo,fallback=fa,
                          diagnostics=np.asarray(json.dumps(di,allow_nan=False)),
                          spectra=np.asarray(json.dumps({k:v.tolist() for k,v in se.items()},allow_nan=False)))
            means.append(mu.astype(np.float32)); bounds.append(q.astype(np.float32))
            marg.append(ma); joint.append(jo); fallback.append(fa)
            diagnostics.extend(dict(origin=int(origin[i]),date=str(dates[i]),**row) for row in di)
            spectra.extend(dict(origin=int(origin[i]),date=str(dates[i]),family=f,mode=k+1,singular_value=float(s))
                           for f,ss in se.items() for k,s in enumerate(ss))
            if i==0 or (i+1)%10==0 or i+1==len(origin):
                elapsed=time.monotonic()-start
                print(f'[spectral] {i+1}/{len(origin)}; {elapsed:.1f}s elapsed',flush=True)
    finally:
        if pool: pool.shutdown(cancel_futures=True)
    # [variant, origin, point, channel, lead]
    means=np.stack(means,axis=1); bounds=np.stack(bounds,axis=2)
    # [variant, standalone/model, origin, lead, channel, metric]; joint omits channel.
    marg=np.stack(marg,axis=2); joint=np.stack(joint,axis=2)
    fallback=np.stack(fallback,axis=1)
    forecast_models=['standalone',*models]
    summary,lead=spectral_summary(marg,joint,labels,forecast_models,groups)
    # Point-mass controls make distributional scores comparable even for NN/SAR.
    # Their intervals have zero width, not estimated 90% uncertainty.
    def point_marg_joint(pred):
        y=target[...,:24]; p=pred[...,:24]; e=p-y
        marg0=np.stack((e**2,np.abs(e),e,np.abs(e),e==0,np.zeros_like(e)),axis=-1).mean(axis=1).transpose(0,2,1,3)
        joint0=np.stack((np.sqrt(np.sum(e*e,axis=2)),
                         (np.sqrt(np.abs(y[:,:,0]-y[:,:,1]))-np.sqrt(np.abs(p[:,:,0]-p[:,:,1])))**2,
                         np.zeros_like(e[:,:,0]),e[:,:,0]*e[:,:,1],(e==0).all(axis=2)),axis=-1).mean(axis=1)
        return marg0[None,None],joint0[None,None]
    for name,label,pred in [('standalone','persistence',np.broadcast_to(x0[...,None],target.shape)),('standalone','sar',sar), *[(m,'nn',nn[i]) for i,m in enumerate(models)]]:
        a0,j0=point_marg_joint(pred)
        su,le=spectral_summary(a0,j0,[label],[name],groups)
        summary.extend(su); lead.extend(le)
    write_csv(out/'probabilistic_summary.csv',summary)
    write_csv(out/'probabilistic_per_lead.csv',lead)
    write_csv(out/'spectral_diagnostics.csv',diagnostics)
    write_csv(out/'singular_values.csv',spectra)
    write_csv(out/'bootstrap_vs_full.csv',spectral_bootstrap(marg,joint,labels,forecast_models,hold,settings))
    prior_path=outroot/'analysis/val/retuned_selection.json'
    prior=None
    if split=='test' and prior_path.is_file():
        valconfig=read_json(prior_path.with_name('config.json'))
        for key in ('ranks','families','members','seed','features_sha256','models'):
            if valconfig[key]!=settings[key] or valconfig['limit_origins'] is not None:
                raise ValueError('Spectral validation selection differs from test configuration')
        prior=read_json(prior_path)
    rows,detail,selection,grid=spectral_point_results(labels,models,means.astype(float),nn,target,sar,params,
                                                       groups,cal,hold,settings,split,prior)
    write_csv(out/'hybrid_summary.csv',rows)
    write_csv(out/'hybrid_per_point.csv',detail)
    if grid: write_csv(out/'retuned_calibration_grid.csv',grid)
    if split=='val': write_json(out/'retuned_selection.json',selection)
    write_npz(out/'spectral_forecasts.npz',variants=np.asarray(labels),models=np.asarray(models),
        prediction=means,ab_quantiles=bounds,quantile_levels=np.array([.05,.95]),
        target=target[...,:24].astype(np.float32),nn_prefix=nn[...,:24].astype(np.float32),
        origins=origin,dates=dates,calibration_indices=cal,holdout_indices=hold,
        fixed_weights=weights,sparse_outside_fractions=fallback)
    write_npz(out/'per_origin_scores.npz',variants=np.asarray(labels),models=np.asarray(forecast_models),
        origins=origin,dates=dates,calibration_indices=cal,holdout_indices=hold,
        marginal_names=np.asarray(MARGINAL_NAMES),joint_names=np.asarray(JOINT_NAMES),
        marginal=marg,joint=joint)
    write_json(out/'manifest.json',dict(settings=settings,variants=labels,n_origins=len(origin),
        calibration_count=len(cal),holdout_count=len(hold),completed=True,
        full_reproduction_max_abs_diff=maxdiff if args.members==old['members'] and args.seed==old['seed'] else None,
        fixed_hybrid_ensemble='each member = (1-w)*NN + w*SDE; deterministic NN, not calibrated intervals',
        retuned='deterministic means only; original calibration grid; no holdout tuning',
        moment='SP mixed second moment rate C12 + dt*A1*A2; not raw empirical moment',
        sparse='zero-filled unfitted cells in SVD; original nearest valid cell after reconstruction',
        psd='clip mixed covariance to +/-sqrt(C11*C22); postclip table may not have requested rank',
        probability='CRPS exact empirical; ES permutation approximation; variogram p=0.5 one unordered pair',
        covariance='forecast_cross_cov vs error_cross_product are calibration diagnostics, not proper scores',
        bootstrap='paired circular 14-release blocks, descriptive unadjusted intervals; validation is exploratory',
        axes='spectral_forecasts prediction: variant,origin,point,channel,lead; quantiles: variant,quantile,origin,point,channel,lead',
        score_axes='marginal: variant,model incl standalone,origin,lead,channel,metric; joint: variant,model,origin,lead,metric'))
    print(f'[done] Archive only {outroot/"analysis"}',flush=True)


def main(argv=None):
    args = parser().parse_args(argv)
    return run_spectral(args) if args.spectral else run(args)


if __name__=='__main__':
    main()
