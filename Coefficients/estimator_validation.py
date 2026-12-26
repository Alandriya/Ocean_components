"""Numerical validation of the NP/SP moment identities and window sensitivity.

The original estimators are called on the same groups. The scalar point
baseline uses fixed quantile edges and midpoint increments, following the
transition-frequency construction of Belyaev et al. (2024), Sections 3.1–3.2,
DOI: 10.3390/math12020288. It does not estimate cross-diffusion.
Theoretical MSE is conditional on a fixed synthetic design, not on ERA5.
"""
from __future__ import annotations

import csv
import json
from itertools import combinations
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from scipy.stats import friedmanchisquare, wilcoxon, qmc
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from Coefficients.common import (load_water_mask, prepare_transition_2d,
                                 unpack_b_matrix)
from Coefficients.nonparametric import estimate_np_2d
from Coefficients.semiparametric import estimate_sp_2d
from Data_processing.io import load_field, read_ocean_mask
from Data_processing.synthetic import validation_model, simulate_validation_step


def _write_rows(path, rows):
    """Save dictionaries with a common schema to CSV at path."""
    if not rows:
        raise ValueError(f"No observations to save in {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mean(values):
    """Return the finite mean of a sequence, or NaN if empty."""
    values = np.asarray(values, dtype=float)
    return float(np.mean(values[np.isfinite(values)])) if np.any(np.isfinite(values)) else np.nan


def _max(values):
    """Return the maximum finite absolute value, or NaN if empty."""
    values = np.asarray(values, dtype=float)
    return float(np.max(np.abs(values[np.isfinite(values)]))) if np.any(np.isfinite(values)) else np.nan


def _mse(a, b):
    """Mean over nodes of squared Euclidean or Frobenius errors of a and b."""
    diff = np.asarray(a) - np.asarray(b)
    return float(np.mean(np.sum(diff.reshape(len(diff), -1) ** 2, axis=1))) if len(diff) else np.nan


def point_quantile_edges(states, point_bins):
    """Construct fixed scalar quantile edges from calibration states (n, 2)."""
    return tuple(np.quantile(states[:, r], np.linspace(0, 1, point_bins + 1)) for r in range(2))


def estimate_point_transition(prev, curr, valid, edges, min_group_size, dt):
    """Estimate scalar midpoint transition moments on fixed edges.

    prev, curr : ndarray, (H, W, 2)
        Aligned initial and final states.
    valid : ndarray, (H, W)
        Common finite-observation mask.
    edges : tuple of ndarray
        Fixed quantile boundaries for each coordinate.
    min_group_size : int
        Minimum observations per scalar initial-state bin.
    dt : float
        Time step. Returns point drift, raw second moment/dt and centered
        second moment/dt, all with shape (H*W, 2). Out-of-grid values are
        excluded rather than clipped into an unrelated calibration bin.
    """
    before, after = prev.reshape(-1, 2), curr.reshape(-1, 2)
    a = np.full(before.shape, np.nan)
    raw = np.full_like(a, np.nan)
    centered = np.full_like(a, np.nan)
    for r, q in enumerate(edges):
        n = len(q) - 1
        keep = valid.ravel() & (before[:, r] >= q[0]) & (before[:, r] <= q[-1])
        keep &= (after[:, r] >= q[0]) & (after[:, r] <= q[-1])
        ix = np.flatnonzero(keep)
        old = np.clip(np.searchsorted(q, before[ix, r], side="right") - 1, 0, n - 1)
        new = np.clip(np.searchsorted(q, after[ix, r], side="right") - 1, 0, n - 1)
        midpoint = q[:-1] + np.diff(q) / 2
        y = midpoint[new] - midpoint[old]
        count = np.bincount(old, minlength=n)
        m1 = np.bincount(old, weights=y, minlength=n) / np.maximum(count, 1)
        m2 = np.bincount(old, weights=y ** 2, minlength=n) / np.maximum(count, 1)
        ok = count[old] >= min_group_size
        ix, old = ix[ok], old[ok]
        a[ix, r] = m1[old] / dt
        raw[ix, r] = m2[old] / dt
        centered[ix, r] = np.maximum(0, m2[old] - m1[old] ** 2) / dt
    return a, raw, centered


def _weighted_transport(cost, source_mass, target_mass):
    """Solve discrete optimal transport with arbitrary positive support masses.

    cost : ndarray, (n, m)
        Nonnegative squared transport costs. source_mass, target_mass are
        the two probability vectors. The sparse LP omits one redundant
        marginal equation and validates both reconstructed marginal vectors.
    """
    cost = np.asarray(cost, float)
    source_mass = np.asarray(source_mass, float)
    target_mass = np.asarray(target_mass, float)
    n, m = cost.shape
    if (source_mass.shape != (n,) or target_mass.shape != (m,) or
            not np.isfinite(cost).all() or np.any(cost < 0) or
            np.any(source_mass <= 0) or np.any(target_mass <= 0)):
        raise ValueError("Invalid weighted-transport costs or masses")
    source_mass = source_mass / source_mass.sum()
    target_mass = target_mass / target_mass.sum()
    columns = np.arange(n * m)
    target_cols = columns[columns % m != m - 1]
    rows = np.concatenate([columns // m, n + target_cols % m])
    cols = np.concatenate([columns, target_cols])
    constraints = coo_matrix((np.ones(len(rows)), (rows, cols)),
                             shape=(n + m - 1, n * m)).tocsc()
    scale = max(float(cost.max()), np.finfo(float).tiny)
    solution = linprog(cost.ravel() / scale, A_eq=constraints,
                       b_eq=np.r_[source_mass, target_mass[:-1]], bounds=(0, None),
                       method="highs")
    if not solution.success:
        raise RuntimeError(f"Weighted transport failed: {solution.message}")
    plan = solution.x.reshape(n, m)
    marginal_error = max(np.max(np.abs(plan.sum(1) - source_mass)),
                         np.max(np.abs(plan.sum(0) - target_mass)))
    if marginal_error > 1e-7:
        raise RuntimeError(f"Weighted transport marginal error {marginal_error:g}")
    return float(np.sum(plan * cost)), float(marginal_error)


def _empirical_support(y, cap, rng):
    """Represent all empirical mass using at most cap weighted support points.

    y contains the original increments; rng selects initial representatives.
    For larger cells, each observation is assigned to its nearest selected
    representative and that cluster is replaced by its mean. The explicit
    assignment cost bounds W2 squared from the original empirical measure.
    Small cells retain every observation exactly, including duplicates.
    """
    n = len(y)
    if n <= cap:
        return y, np.full(n, 1 / n), 0.
    centers = y[rng.choice(n, cap, replace=False)]
    nearest = np.argmin(cdist(y, centers, metric="sqeuclidean"), axis=1)
    count = np.bincount(nearest, minlength=cap)
    keep = count > 0
    compressed = np.zeros_like(centers)
    np.add.at(compressed, nearest, y)
    compressed[keep] /= count[keep, None]
    error = float(np.mean(np.sum((y - compressed[nearest]) ** 2, axis=1)))
    return compressed[keep], count[keep] / n, error


def _mixture_support(gm, points_per_component, rng):
    """Discretize each fitted Gaussian by scrambled Sobol normal draws.

    gm is a fitted full-covariance GaussianMixture; points_per_component
    must be a power of two; rng provides an independent scramble seed per
    component. Each component retains its exact fitted probability mass.
    """
    samples, masses = [], []
    power = int(np.log2(points_per_component))
    for weight, mean, cov in zip(gm.weights_, gm.means_, gm.covariances_):
        if weight <= 0:
            continue
        sobol = qmc.Sobol(d=len(mean), scramble=True,
                          seed=int(rng.integers(0, 2**32 - 1)))
        u = sobol.random_base2(power)
        z = ndtri(np.clip(u, np.finfo(float).eps, 1 - np.finfo(float).eps))
        values, vectors = np.linalg.eigh(cov)
        root = vectors * np.sqrt(np.maximum(values, 0))
        samples.append(mean + z @ root.T)
        masses.append(np.full(points_per_component, weight / points_per_component))
    return np.concatenate(samples), np.concatenate(masses)


def _w2_weighted(y, gm, rng, cap, points, refine_points, repeats, bound):
    """Estimate W2 squared using weighted transport and an analytic coupling.

    y is the complete group; gm is its fitted mixture; cap limits empirical
    support only for sampled OT; points/refine_points specify mixture
    points per component; repeats controls independent randomized scrambles.
    bound is the theorem's upper estimate. Representative compression and
    sampling errors are not mistaken for violations of that theorem.
    """
    weights = gm.weights_ > 0
    # Conditional independent coupling: transport to the component label,
    # then draw from that component. It uses the FULL empirical distribution.
    label_cost = cdist(y, gm.means_[weights], "sqeuclidean")
    label_cost += np.trace(gm.covariances_[weights], axis1=1, axis2=2)
    coupling, label_error = _weighted_transport(
        label_cost, np.full(len(y), 1 / len(y)), gm.weights_[weights])
    support, mass, compression = _empirical_support(y, cap, rng)

    def estimate(level):
        """Return repeated sampled OT costs and maximum marginal residual."""
        distances, errors = [], []
        size = 0
        for _ in range(repeats):
            mixture, mixture_mass = _mixture_support(gm, level, rng)
            distance, error = _weighted_transport(
                cdist(support, mixture, "sqeuclidean"), mass, mixture_mass)
            distances.append(distance)
            errors.append(error)
            size = len(mixture)
        return distances, max(errors), size

    values, error, mixture_size = estimate(points)
    # Refine only when the median estimate is near or above the bound.
    # This avoids expensive unnecessary solves for clearly separated cases.
    refined = bool(refine_points > points and np.median(values) >= 0.8 * bound)
    if refined:
        values, error, mixture_size = estimate(refine_points)
    approx = float(np.median(values))
    lo = max(0., np.sqrt(approx) - np.sqrt(compression)) ** 2
    hi = (np.sqrt(approx) + np.sqrt(compression)) ** 2
    return dict(w2_squared_approx=approx, w2_squared_approx_min=float(min(values)),
                w2_squared_approx_max=float(max(values)),
                w2_squared_empirical_compression_bound=compression,
                w2_squared_sampled_lower=float(lo), w2_squared_sampled_upper=float(hi),
                w2_squared_coupling_upper=coupling, coupling_minus_theorem_bound=coupling - bound,
                coupling_within_bound=bool(coupling <= bound + 1e-8 * max(1., bound)),
                sampled_above_bound=bool(approx > bound), sample_size=len(support),
                mixture_sample_size=mixture_size, refined=refined,
                max_transport_marginal_error=max(error, label_error),
                repeats=repeats)

def _cell_widths(grouped, group, n):
    """Return both state-space widths for group in the n-by-n quantile grid."""
    i, j = divmod(group.bin_id, n)
    q0, q1 = grouped.edges
    return float(q0[i + 1] - q0[i]), float(q1[j + 1] - q1[j])


def _estimate_grouped(grouped, n, settings, fit_sp, sample_w2, rng, tag, w2_rows):
    """Run NP and optionally SP on grouped data, recording moment diagnostics.

    n is the resolution; settings contains estimator parameters; fit_sp and
    sample_w2 select optional work; rng, tag and w2_rows control W2 reporting.
    """
    minimum, dt = settings["min_group_size"], settings["dt"]
    a_np, b_np = estimate_np_2d(grouped, min_group_size=minimum, dt=dt)
    a = a_np.reshape(2, -1).T
    root = unpack_b_matrix(b_np).reshape(-1, 2, 2)
    d = root @ root.swapaxes(-1, -2)
    eligible = [g for g in grouped.groups if len(g.increments) >= minimum]
    sizes = [len(g.increments) for g in eligible]
    widths = [_cell_widths(grouped, g, n) for g in eligible]
    moment_errors, cov_errors, moment_ok = [], [], []
    sp_a = np.full_like(a, np.nan)
    sp_d = np.full_like(d, np.nan)
    selected = set()
    if sample_w2 and eligible:
        ordered = sorted(eligible, key=lambda g: (len(g.increments), g.bin_id))
        selected = {ordered[round(p * (len(ordered) - 1))].bin_id for p in (0.1, 0.5, 0.9)}

    def observe(group, gm, mu, covariance, corrected):
        """Compare fitted mixture moments with raw group increments and log W2."""
        y = group.increments
        empirical_mean = y.mean(axis=0)
        z = y - empirical_mean
        empirical_cov = z.T @ z / len(y)
        moment_errors.append(_max(mu - empirical_mean))
        cov_errors.append(_max(corrected - empirical_cov))
        equal = (np.allclose(mu, empirical_mean, rtol=settings["moment_rtol"], atol=settings["moment_atol"])
                 and np.allclose(corrected, empirical_cov, rtol=settings["moment_rtol"], atol=settings["moment_atol"]))
        moment_ok.append(equal)
        if group.bin_id in selected:
            eps = settings["reg_covar"]
            bound = 2 * np.dot(gm.weights_, np.trace(gm.covariances_, axis1=1, axis2=2)) - 2 * eps
            bound = max(0., float(bound))
            transport = _w2_weighted(
                y, gm, rng, settings["w2_cap"], settings["w2_points_per_component"],
                settings["w2_refine_per_component"], settings["w2_repeats"], bound)
            width0, width1 = _cell_widths(grouped, group, n)
            w2_rows.append(dict(sample=tag, N=n, bin_id=group.bin_id, group_size=len(y),
                                h0=width0 / 2, h1=width1 / 2, w2_squared_bound=bound,
                                **transport, converged=bool(gm.converged_),
                                moments_match=bool(equal)))

    sp_diag = {"fitted_bins": 0, "non_converged_bins": 0}
    b_error = np.nan
    if fit_sp:
        a_sp, b_sp, _, sp_diag = estimate_sp_2d(
            grouped, n_components=settings["n_components"], min_group_size=minimum,
            reg_covar=settings["reg_covar"], n_init=settings["n_init"],
            random_state=settings["seed"], dt=dt, group_callback=observe)
        sp_a = a_sp.reshape(2, -1).T
        sp_root = unpack_b_matrix(b_sp).reshape(-1, 2, 2)
        sp_d = sp_root @ sp_root.swapaxes(-1, -2)
        b_error = _max(b_sp - b_np)
    summary = dict(valid_nodes=grouped.n_valid_pairs, occupied_bins=grouped.n_occupied_bins,
                   retained_bins=len(eligible), retained_nodes=sum(sizes),
                   coverage=sum(sizes) / max(grouped.n_valid_pairs, 1),
                   median_group_size=float(np.median(sizes)) if sizes else np.nan,
                   median_h0=float(np.median(np.asarray(widths)[:, 0]) / 2) if widths else np.nan,
                   median_h1=float(np.median(np.asarray(widths)[:, 1]) / 2) if widths else np.nan,
                   median_diameter=float(np.median(np.linalg.norm(widths, axis=1))) if widths else np.nan,
                   sp_run=int(fit_sp), sp_fitted=sp_diag["fitted_bins"], sp_nonconverged=sp_diag["non_converged_bins"],
                   sp_moment_mismatches=sum(not v for v in moment_ok),
                   max_mean_error=_max(moment_errors), max_covariance_error=_max(cov_errors),
                   max_A_error=_max(sp_a - a), max_B_error=b_error, max_D_error=_max(sp_d - d))
    return a, d, sp_a, sp_d, summary


def _conditional_mse(grouped, n, state, dt, minimum, scenario="separable"):
    """Return exact conditional risk and its theorem bound per fixed-design node.

    grouped and n identify quantile cells; state is the fixed initial grid;
    dt is the step; minimum is the group size cutoff; scenario selects the model.
    """
    mean, d, lipschitz, variance = validation_model(state, dt, scenario)
    mean = mean.reshape(-1, 2)
    trace = np.trace(d, axis1=-2, axis2=-1).ravel() * dt
    exact = np.full(len(mean), np.nan)
    bound = np.full_like(exact, np.nan)
    for g in grouped.groups:
        size = len(g.increments)
        if size < minimum:
            continue
        ix = g.flat_indices
        bias2 = np.sum((mean[ix].mean(axis=0) - mean[ix]) ** 2, axis=1)
        exact[ix] = bias2 + trace[ix].sum() / size ** 2
        bound[ix] = lipschitz ** 2 * sum(w ** 2 for w in _cell_widths(grouped, g, n)) + variance / size
    return exact, bound


def _summarize(rows, keys, destination):
    """Average numeric metrics by keys from records and save destination."""
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    summary = []
    for key, items in grouped.items():
        result = dict(zip(keys, key), observations=len(items))
        for name, value in items[0].items():
            if name in keys or name in ("replicate", "date") or not isinstance(value, (int, float)):
                continue
            values = [r[name] for r in items]
            result[name] = (float(np.nanmax(values)) if name == "max_exact_minus_bound" and np.any(np.isfinite(values))
                            else _max(values) if name.startswith("max_") else _mean(values))
        result["sp_runs"] = sum(row["sp_run"] for row in items)
        result["sp_fitted_total"] = sum(row["sp_fitted"] for row in items)
        result["sp_nonconverged_total"] = sum(row["sp_nonconverged"] for row in items)
        result["sp_moment_mismatches_total"] = sum(row["sp_moment_mismatches"] for row in items)
        if "mse_first_moment" in items[0]:
            losses = np.asarray([row["mse_first_moment"] for row in items])
            losses = losses[np.isfinite(losses)]
            result["mse_first_moment_mc_se"] = (float(losses.std(ddof=1) / np.sqrt(len(losses)))
                                                 if len(losses) > 1 else np.nan)
        summary.append(result)
    _write_rows(destination, summary)
    return summary


def _paired_tests(rows, bins, out_dir):
    """Run paired Friedman and Holm-adjusted Wilcoxon tests on MC losses.

    rows contain paired independent replicates by N; bins are the tested
    resolutions; out_dir is the CSV destination. Pairwise tests cover both
    different windows and the scalar point baseline where applicable.
    No spatial or temporal independence is assumed for ERA5.
    """
    results = []
    by_n = {n: sorted((r for r in rows if r["N"] == n), key=lambda r: r["replicate"]) for n in bins}
    metrics = (
        ("NP", "mse_A", "mse_point_A"), ("NP", "mse_D_diag", "mse_point_D_centered"),
        ("SP", "mse_SP_A_paired", "mse_point_A"), ("SP", "mse_SP_D_diag_paired", "mse_point_D_centered"),
        ("NP", "mse_first_moment", None), ("NP", "mse_D", None),
        ("NP", "mse_D12", None), ("SP", "mse_SP_D", None), ("SP", "mse_SP_D12", None),
    )
    for method, metric, point_metric in metrics:
        labels = [f"{method} N={n}" for n in bins]
        scores = [np.array([r[metric] for r in by_n[n]]) for n in bins]
        if point_metric is not None:
            labels.append("point")
            scores.append(np.array([r[point_metric] for r in by_n[bins[0]]]))
        stack = np.stack(scores)
        keep = np.all(np.isfinite(stack), axis=0)
        stack = stack[:, keep]
        k = stack.shape[1]
        family = f"{method}:{metric}"
        if len(stack) >= 3 and k >= 3:
            if np.all(stack == stack[:1]):
                stat, p = 0., 1.
            else:
                stat, p = friedmanchisquare(*stack)
            results.append(dict(metric=metric, test="Friedman",
                                comparison=f"{method} windows" + (" and point" if point_metric else ""),
                                family=family, paired_replicates=k, statistic=float(stat),
                                p_value=float(p), p_holm=np.nan, median_loss_difference=np.nan,
                                first_lower_loss=np.nan, equal_loss=np.nan, status="ok"))
        comparisons = []
        for i, j in combinations(range(len(labels)), 2):
            delta = stack[i] - stack[j]
            if k < 3:
                stat, p, status = np.nan, np.nan, "too_few_replicates"
            elif np.all(delta == 0):
                stat, p, status = 0., 1., "all_ties"
            else:
                stat, p = wilcoxon(delta, alternative="two-sided")
                status = "ok"
            comparisons.append(dict(metric=metric, test="Wilcoxon",
                                    comparison=f"{labels[i]} vs {labels[j]}", family=family,
                                    paired_replicates=k, statistic=float(stat), p_value=float(p),
                                    p_holm=np.nan, median_loss_difference=float(np.median(delta)) if k else np.nan,
                                    first_lower_loss=int(np.sum(delta < 0)), equal_loss=int(np.sum(delta == 0)),
                                    status=status))
        valid = sorted((r for r in comparisons if np.isfinite(r["p_value"])), key=lambda r: r["p_value"])
        adjusted = 0.
        for i, row in enumerate(valid):
            adjusted = max(adjusted, min(1., (len(valid) - i) * row["p_value"]))
            row["p_holm"] = adjusted
        results.extend(comparisons)
    if results:
        _write_rows(out_dir / "stat_tests.csv", results)


def _write_json_atomic(path, payload):
    """Persist JSON payload via a temporary sibling so checkpoints are atomic."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    def encode_scalar(value):
        """Convert NumPy scalars without changing their integer or boolean type."""
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value)}")
    temp.write_text(json.dumps(payload, indent=2, default=encode_scalar), encoding="utf-8")
    temp.replace(path)


def validate_synthetic(out_dir, settings, scenario="separable"):
    """Run paired independent-increment Monte Carlo on a fixed initial grid.

    out_dir is the result directory; settings contains the fixed design size,
    replicate count, quantile windows, SP cadence and estimator parameters.
    scenario selects the separable or coupled model.
    """
    rng = np.random.default_rng(settings["seed"])
    shape, bins, dt = tuple(settings["synthetic_shape"]), settings["bins"], settings["dt"]
    state = rng.uniform(-2, 2, size=(*shape, 2))
    calibration = rng.uniform(-2, 2, size=(max(20000, int(np.prod(shape))), 2))
    edges = point_quantile_edges(np.concatenate([calibration, simulate_validation_step(calibration, rng, dt, scenario)]),
                                 settings["point_bins"])
    # The initial-state support for the risk calculation must not depend on increments.
    # The point baseline uses fixed calibration support; exclude its missing
    # predictions only from the separate paired comparison, never the theorem check.
    true_mean, true_d, lipschitz, variance = validation_model(state, dt, scenario)
    true_mean, true_d = true_mean.reshape(-1, 2), true_d.reshape(-1, 2, 2)
    # Both scenarios share the initial design and innovation seeds. Save the
    # state after each complete replicate so a long EM run can be resumed.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "synthetic_checkpoint.json"
    signature_keys = ("synthetic_shape", "bins", "dt", "replicates", "sp_every", "point_bins",
                      "min_group_size", "n_components", "n_init", "reg_covar", "seed", "w2_cap",
                      "w2_points_per_component", "w2_refine_per_component", "w2_repeats",
                      "moment_atol", "moment_rtol")
    signature = json.loads(json.dumps({"schema": 2, "scenario": scenario,
                                        **{k: settings[k] for k in signature_keys}}))
    rows, w2_rows, start = [], [], 0
    if settings.get("resume", True) and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["signature"] != signature:
            raise ValueError(f"Checkpoint settings differ in {checkpoint}; use a new run tag or resume=False")
        rows, w2_rows, start = saved["rows"], saved["w2_rows"], saved["completed"]
        if not 0 <= start <= settings["replicates"] or len(rows) != start * len(bins):
            raise ValueError(f"Invalid checkpoint at {checkpoint}")
        rng.bit_generator.state = saved["rng_state"]
        print(f"Coefficient validation: {scenario}, resuming after {start} replicates", flush=True)
    np.savez(out_dir / "synthetic_design.npz", state=state, point_edges_0=edges[0], point_edges_1=edges[1],
             lipschitz=lipschitz, variance_bound=variance, scenario=scenario)
    for rep in range(start, settings["replicates"]):
        current = simulate_validation_step(state, rng, dt, scenario)
        valid = np.ones(shape, bool)
        point_a, point_raw, point_d = estimate_point_transition(state, current, valid, edges,
                                                               settings["min_group_size"], dt)
        point_ok = np.isfinite(point_a).all(axis=1) & np.isfinite(point_d).all(axis=1)
        estimates = {}
        for n in bins:
            grouped = prepare_transition_2d(state, current, n, valid)
            fit = rep % settings["sp_every"] == 0
            result = _estimate_grouped(grouped, n, settings, fit, rep == 0,
                                       np.random.default_rng(settings["seed"] + rep * 10000 + n), f"mc_{rep + 1}", w2_rows)
            exact, bound = _conditional_mse(grouped, n, state, dt, settings["min_group_size"], scenario)
            estimates[n] = (*result, exact, bound)
        shared = np.logical_and.reduce([np.isfinite(estimates[n][0]).all(axis=1) for n in bins])
        paired = shared & point_ok
        for n in bins:
            a, d, sp_a, sp_d, stats, exact, bound = estimates[n]
            diagonal = np.diagonal(d, axis1=-2, axis2=-1)
            true_diagonal = np.diagonal(true_d, axis1=-2, axis2=-1)
            rows.append(dict(replicate=rep + 1, N=n, **stats,
                             common_nodes=int(shared.sum()), paired_nodes=int(paired.sum()),
                             mse_first_moment=_mse(dt * a[shared], true_mean[shared]),
                             exact_conditional_mse=_mean(exact[shared]), theorem_bound=_mean(bound[shared]),
                             max_exact_minus_bound=float(np.max(exact[shared] - bound[shared])) if shared.any() else np.nan,
                             mse_A=_mse(a[paired], true_mean[paired] / dt),
                             mse_D=_mse(d[shared], true_d[shared]),
                             mse_D_diag=_mse(diagonal[paired], true_diagonal[paired]),
                             mse_D12=_mse(d[shared, 0, 1, None], true_d[shared, 0, 1, None]),
                             mse_SP_D12=_mse(sp_d[shared, 0, 1, None], true_d[shared, 0, 1, None]),
                             mse_NP_D12_sp_subset=_mse(d[shared, 0, 1, None], true_d[shared, 0, 1, None]) if stats["sp_fitted"] else np.nan,
                             mse_SP_A=_mse(sp_a[shared], true_mean[shared] / dt),
                             mse_SP_D=_mse(sp_d[shared], true_d[shared]),
                             mse_SP_A_paired=_mse(sp_a[paired], true_mean[paired] / dt),
                             mse_SP_D_diag_paired=_mse(np.diagonal(sp_d, axis1=-2, axis2=-1)[paired], true_diagonal[paired]),
                             mse_NP_A_sp_subset=_mse(a[paired], true_mean[paired] / dt) if stats["sp_fitted"] else np.nan,
                             mse_NP_D_diag_sp_subset=_mse(diagonal[paired], true_diagonal[paired]) if stats["sp_fitted"] else np.nan,
                             mse_point_A_sp_subset=_mse(point_a[paired], true_mean[paired] / dt) if stats["sp_fitted"] else np.nan,
                             mse_point_D_sp_subset=_mse(point_d[paired], true_diagonal[paired]) if stats["sp_fitted"] else np.nan,
                             mse_point_A=_mse(point_a[paired], true_mean[paired] / dt),
                             mse_point_D_centered=_mse(point_d[paired], true_diagonal[paired]),
                             mse_point_D_raw=_mse(point_raw[paired], true_diagonal[paired])))
        _write_json_atomic(checkpoint, dict(signature=signature, completed=rep + 1,
                                             rows=rows, w2_rows=w2_rows, rng_state=rng.bit_generator.state))
        print(f"Coefficient validation: {scenario} replicate {rep + 1}/{settings['replicates']}", flush=True)
    _write_rows(out_dir / "synthetic_replicates.csv", rows)
    _summarize(rows, ("N",), out_dir / "synthetic_summary.csv")
    _paired_tests(rows, bins, out_dir)
    if w2_rows:
        _write_rows(out_dir / "synthetic_w2.csv", w2_rows)
    return rows


def validate_era5(array0, array1, mask, first_date, out_dir, settings):
    """Compare actual NP/SP fits and a fixed-grid scalar point baseline.

    array0, array1 are aligned daily arrays (T,H,W); mask selects ocean;
    first_date is the date of index 0; out_dir receives CSV results;
    settings selects one year, months, date stride, and the estimator setup.
    The fixed scalar calibration grid uses all days of the requested months.
    """
    if array0.shape != array1.shape or array0.ndim != 3:
        raise ValueError("ERA5 fields must be aligned arrays (T,H,W)")
    mask = load_water_mask(mask, array0.shape[1:])
    dates, calibration = [], []
    for month in settings["months"]:
        start = date(settings["era5_year"], month, 1)
        stop = date(start.year + (month == 12), month % 12 + 1, 1)
        for offset in range((stop - start).days):
            day = start + timedelta(days=offset)
            t = (day - first_date).days
            if t < 1 or t >= len(array0):
                raise ValueError(f"Missing ERA5 transition ending on {day}")
            state = np.stack([array0[t], array1[t]], axis=-1)
            calibration.append(state[mask & np.isfinite(state).all(axis=-1)])
            if offset == 0:
                prev = np.stack([array0[t - 1], array1[t - 1]], axis=-1)
                calibration.append(prev[mask & np.isfinite(prev).all(axis=-1)])
            if offset % settings["day_stride"] == 0:
                dates.append((day, t))
    states = np.concatenate(calibration, axis=0)
    if not len(states):
        raise ValueError("No finite ERA5 calibration states")
    edges = point_quantile_edges(states, settings["point_bins"])
    del states, calibration
    np.savez(out_dir / "era5_point_edges.npz", edge0=edges[0], edge1=edges[1])
    rows, w2_rows, sampled_months = [], [], set()
    bins, dt = settings["bins"], settings["dt"]
    for day, t in dates:
        prev = np.stack([array0[t - 1], array1[t - 1]], axis=-1)
        curr = np.stack([array0[t], array1[t]], axis=-1)
        valid = mask & np.isfinite(prev).all(axis=-1) & np.isfinite(curr).all(axis=-1)
        point_a, raw_d, point_d = estimate_point_transition(prev, curr, valid, edges,
                                                            settings["min_group_size"], dt)
        estimates = {}
        for n in bins:
            grouped = prepare_transition_2d(prev, curr, n, valid)
            estimates[n] = _estimate_grouped(grouped, n, settings, True, day.month not in sampled_months,
                                             np.random.default_rng(settings["seed"] + t + n), day.isoformat(), w2_rows)
        sampled_months.add(day.month)
        _, _, ref_a, ref_d, _ = estimates[settings["reference_bin"]]
        shared = np.logical_and.reduce([np.isfinite(estimates[n][0]).all(axis=1) for n in bins])
        paired = shared & np.isfinite(point_a).all(axis=1) & np.isfinite(point_d).all(axis=1)
        for n in bins:
            a, d, sp_a, sp_d, stats = estimates[n]
            diagonal = np.diagonal(sp_d, axis1=-2, axis2=-1)
            rows.append(dict(date=day.isoformat(), month=day.month, N=n, **stats,
                             common_nodes=int(shared.sum()), paired_nodes=int(paired.sum()),
                             rmse_A_vs_reference=np.sqrt(_mse(sp_a[shared], ref_a[shared])),
                             rmse_D_vs_reference=np.sqrt(_mse(sp_d[shared], ref_d[shared])),
                             rmse_D12_vs_reference=np.sqrt(_mse(sp_d[shared, 0, 1, None], ref_d[shared, 0, 1, None])),
                             rmse_A_vs_point=np.sqrt(_mse(sp_a[paired], point_a[paired])),
                             rmse_D_diag_vs_point_centered=np.sqrt(_mse(diagonal[paired], point_d[paired])),
                             rmse_D_diag_vs_point_raw=np.sqrt(_mse(diagonal[paired], raw_d[paired]))))
        print(f"Coefficient validation: ERA5 transition {day}", flush=True)
    _write_rows(out_dir / "era5_daily.csv", rows)
    _summarize(rows, ("N",), out_dir / "era5_summary.csv")
    _summarize(rows, ("month", "N"), out_dir / "era5_monthly_summary.csv")
    if w2_rows:
        _write_rows(out_dir / "era5_w2.csv", w2_rows)
    return rows


def run_coefficient_validation(files_path_prefix, names=("sensible", "latent"), *,
                               period=(1979, 2026), mode="both", bins=(6, 12, 24),
                               reference_bin=12, synthetic_shape=(100, 100),
                               scenarios=("separable", "coupled"), run_tag="em10_v2", resume=True,
                               replicates=100, sp_every=1, era5_year=2025,
                               months=(1, 4, 7, 10), day_stride=7, point_bins=100,
                               min_group_size=5, n_components=3, n_init=10,
                               reg_covar=1e-6, dt=1., seed=1979, w2_cap=128,
                               w2_points_per_component=512, w2_refine_per_component=2048,
                               w2_repeats=3, moment_atol=1e-8, moment_rtol=1e-8,
                               mask=None, output_dir=None):
    """Run the compact dissertation validation and write reproducible CSV files.

    files_path_prefix, names, period identify the data root, paired variables
    and saved daily period. mode selects synthetic/era5/both. bins and
    reference_bin specify joint quantile resolutions and the ERA5 reference.
    synthetic_shape, replicates and sp_every control the fixed-design Monte
    Carlo and how often the full EM fit is repeated. scenarios selects the
    synthetic models; run_tag isolates outputs; resume enables checkpoints.
    era5_year, months and
    day_stride select dated transitions; point_bins is the scalar baseline's
    fixed grid size. min_group_size, n_components, n_init, reg_covar, dt and
    seed control the estimators. w2_cap limits empirical support; the
    W2 points/refinement parameters select Sobol support per component;
    w2_repeats controls independent scrambles. moment_atol/rtol are diagnostic tolerances. mask may override the ocean
    mask; output_dir may override the default Functional/Diagnostics location.
    """
    bins = tuple(sorted(set(int(n) for n in bins)))
    months = tuple(sorted(set(int(m) for m in months)))
    names = tuple(names)
    scenarios = tuple(dict.fromkeys(scenarios))
    if (not scenarios or any(s not in ("separable", "coupled") for s in scenarios)
            or not run_tag or Path(run_tag).name != run_tag or run_tag in (".", "..")):
        raise ValueError("Invalid synthetic scenarios or run tag")
    if mode not in ("both", "synthetic", "era5") or len(names) != 2 or not bins or min(bins) < 1:
        raise ValueError("Choose a valid mode, two names and positive quantile resolutions")
    if mode in ("era5", "both") and dt != 1.:
        raise ValueError("Daily ERA5 transitions require dt=1 day")
    if reference_bin not in bins:
        raise ValueError("reference_bin must be one of bins")
    if (len(synthetic_shape) != 2 or min(synthetic_shape) < 1 or min_group_size < 2
            or min(replicates, sp_every, point_bins, n_components, n_init, day_stride, w2_cap, w2_repeats) < 1
            or dt <= 0 or reg_covar <= 0 or not months or min(months) < 1 or max(months) > 12):
        raise ValueError("Invalid validation settings")
    for value in (w2_points_per_component, w2_refine_per_component):
        if not isinstance(value, int) or value < 2 or value & (value - 1):
            raise ValueError("W2 support sizes must be powers of two >= 2")
    if w2_refine_per_component < w2_points_per_component:
        raise ValueError("W2 refinement must not reduce the sample size")
    settings = dict(mode=mode, names=names, period=period, bins=bins, reference_bin=reference_bin,
                    synthetic_shape=synthetic_shape, scenarios=scenarios, run_tag=run_tag, resume=resume,
                    replicates=replicates, sp_every=sp_every,
                    era5_year=era5_year, months=months, day_stride=day_stride, point_bins=point_bins,
                    min_group_size=min_group_size, n_components=n_components, n_init=n_init,
                    reg_covar=reg_covar, dt=dt, seed=seed, w2_cap=w2_cap,
                    w2_points_per_component=w2_points_per_component,
                    w2_refine_per_component=w2_refine_per_component,
                    w2_repeats=w2_repeats, moment_atol=moment_atol, moment_rtol=moment_rtol,
                    synthetic_model="linear drift with bounded conditionally Gaussian correlated Euler increments",
                    point_method="scalar fixed-grid midpoint increments, raw and centered second moments",
                    real_data_inference="descriptive only",
                    w2="weighted discrete OT with stratified Sobol mixture draws; full-empirical label coupling")
    out_dir = Path(output_dir) if output_dir is not None else (
        Path(files_path_prefix) / "Functional" / "Diagnostics" / "coefficient_validation" /
        f"{names[0]}-{names[1]}" / f"{period[0]}-{period[1]}" / run_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Separate manifests allow synthetic/ERA5 runs to be launched independently.
    with threadpool_limits(limits=1):
        if mode in ("both", "synthetic"):
            for scenario in scenarios:
                target = out_dir / f"synthetic_{scenario}"
                validate_synthetic(target, settings, scenario)
                _write_json_atomic(target / "synthetic_config.json", {**settings, "scenario": scenario})
        if mode in ("both", "era5"):
            target = out_dir / "era5"
            target.mkdir(parents=True, exist_ok=True)
            a0 = load_field(files_path_prefix, names[0], *period)
            a1 = load_field(files_path_prefix, names[1], *period)
            keep = read_ocean_mask(files_path_prefix, a0.shape[1:]) if mask is None else mask
            validate_era5(a0, a1, keep, date(period[0], 1, 1), target, settings)
            _write_json_atomic(target / "era5_config.json", settings)
    return out_dir
