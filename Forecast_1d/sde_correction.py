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


def main(argv=None):
    return run(parser().parse_args(argv))


if __name__=='__main__':
    main()
