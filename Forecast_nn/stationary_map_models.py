"""Train-only marginal Fokker--Planck forecasts on seasonal flux anomalies.

State z = (X - climate(day, pixel))/scale(pixel) is fitted separately for
each flux in each spatial region. The stationary model is a 1D zero-current
diffusion, i.e. a marginal approximation, not the joint 2D FP solution.
Time is measured in days (daily observations).
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter1d
from scipy.special import exprel


@dataclass
class StationaryModel:
    """Store fitted moments, stationary mass, and transition operators."""
    grid: np.ndarray
    drift: np.ndarray
    diffusion: np.ndarray
    counts: np.ndarray
    pi: np.ndarray
    generator: np.ndarray
    transition: np.ndarray
    mean: float
    relaxation_rate: float
    conditional_means: np.ndarray
    prior_phi: float


def stationary_generator(grid, drift, diffusion):
    """Zero-current FP density and reversible, conservative generator.

    log p = integral(2*a/D) - log(D) + const.
    For equal cell widths, normalized density values are probability masses.
    Edge rates use exponential fitting with exact discrete detailed balance.
    Reflecting boundaries are represented by no transitions outside the grid.
    """
    grid, drift, diffusion = map(lambda x: np.asarray(x, dtype=float),
                                (grid, drift, diffusion))
    dx = np.diff(grid)
    if (grid.ndim != 1 or len(grid) < 3 or not np.isfinite(grid).all()
            or np.any(dx <= 0) or not np.allclose(dx, dx[0])
            or drift.shape != grid.shape or diffusion.shape != grid.shape
            or not np.isfinite(drift).all() or not np.isfinite(diffusion).all()
            or np.any(diffusion <= 0)):
        raise ValueError("Invalid uniform state grid or coefficients")
    dx = float(dx[0])
    integrand = 2 * drift / diffusion
    logp = np.r_[0., np.cumsum((integrand[1:] + integrand[:-1]) * dx / 2)]
    logp -= np.log(diffusion)
    logp -= logp.max()
    pi = np.exp(logp)
    pi /= pi.sum()
    # B(s)=1/exprel(s), B(-s)/B(s)=exp(s). Use stable limiting cases.
    ratio = np.diff(logp)
    def bernoulli(s):
        """Evaluate the Bernoulli function used by exponential edge fitting."""
        return 1. / exprel(s)
    face_d = 2 * diffusion[:-1] * diffusion[1:] / (diffusion[:-1] + diffusion[1:])
    rate = face_d / (2 * dx**2)
    q = np.zeros((len(grid), len(grid)))
    i = np.arange(len(grid)-1)
    q[i, i+1] = rate * bernoulli(-ratio)
    q[i+1, i] = rate * bernoulli(ratio)
    q[np.diag_indices_from(q)] = -q.sum(axis=1)
    if not np.isfinite(q).all():
        raise ValueError("Unstable stationary generator")
    if np.max(np.abs(pi @ q)) > 1e-8 * max(1., np.max(np.abs(q))):
        raise ValueError("Stationary balance failed")
    return pi, q


def fit_stationary(z, horizon, *, states=81, limit=6., prior_count=50.,
                   min_diffusion=.02, smooth=1., coefficient_moments=None):
    """Estimate lagged conditional increment moments from TRAIN anomalies.

    z is [time, wet pixel] for one channel. Independent pixel histories are
    pooled within a region, never concatenated across time boundaries.
    Optional supplied A and diag(BB^T) are in the same standardized units.
    Pool their first and raw second moments (D + A^2), then center.
    The Gaussian smoothing and linear mean-reverting pseudo-observations
    stabilize sparsely sampled tails. D is the centered conditional variance.
    """
    z = np.asarray(z, dtype=float)
    if (z.ndim != 2 or len(z) < 3 or z.shape[1] < 1
            or not np.isfinite(z).all() or states < 5 or limit <= 0
            or prior_count <= 0 or min_diffusion <= 0 or smooth < 0 or horizon < 1):
        raise ValueError("Invalid stationary training data/settings")
    grid = np.linspace(-limit, limit, states)
    x, y = z[:-1], z[1:]
    dx = y-x
    denom = np.sum(x*x)
    phi = float(np.clip(np.sum(x*y)/max(denom, 1e-12), -.999, .999))
    base_d = max(float(np.mean((y-phi*x)**2)), min_diffusion)
    # Use nearest uniform node for the completed training transition.
    # States outside the computational interval do not contribute moments.
    inside = (x >= grid[0]) & (x <= grid[-1])
    ids = np.clip(np.rint((x[inside]-grid[0])/(grid[1]-grid[0])).astype(int),
                  0, states-1)
    if coefficient_moments is None:
        first_moment, second_moment = dx, dx**2
    else:
        first_moment, variance = map(lambda v: np.asarray(v,dtype=float), coefficient_moments)
        if first_moment.shape != x.shape or variance.shape != x.shape:
            raise ValueError("Coefficient moments must align with TRAIN transitions")
        inside &= np.isfinite(first_moment) & np.isfinite(variance) & (variance >= 0)
        ids = np.clip(np.rint((x[inside]-grid[0])/(grid[1]-grid[0])).astype(int),
                      0, states-1)
        second_moment = variance+first_moment**2
    inc = first_moment[inside]
    counts = np.bincount(ids, minlength=states).astype(float)
    if not counts.sum():
        raise ValueError("No training states in FP domain")
    sums = np.bincount(ids, weights=inc, minlength=states)
    squares = np.bincount(ids, weights=second_moment[inside], minlength=states)
    if smooth:
        n, s, ss = [gaussian_filter1d(v, smooth, mode="constant")
                    for v in (counts, sums, squares)]
    else:
        n, s, ss = counts, sums, squares
    prior_a = (phi-1)*grid
    a = (s + prior_count*prior_a)/(n+prior_count)
    second = (ss + prior_count*(base_d+prior_a**2))/(n+prior_count)
    d = np.maximum(second-a*a, min_diffusion)
    pi, q = stationary_generator(grid, a, d)
    p = expm(q)  # exactly one day in fitted units
    if np.min(p) < -1e-9 or not np.allclose(p.sum(axis=1), 1., atol=1e-8):
        raise ValueError("Invalid one-day FP transition matrix")
    p = np.maximum(p, 0)
    p /= p.sum(axis=1, keepdims=True)
    if not np.allclose(pi @ p, pi, atol=1e-8):
        raise ValueError("Stationary mass not preserved by one-day transition")
    mu = float(pi @ grid)
    centered = grid-mu
    var = float(pi @ centered**2)
    # One-mode relaxation approximation from the stationary Dirichlet form.
    lam = max(0., float(-np.sum(pi*centered*(q @ centered))/max(var,1e-12)))
    means = [grid.copy()]
    for _ in range(horizon):
        means.append(p @ means[-1])
    return StationaryModel(grid, a, d, counts, pi, q, p, mu, lam,
                           np.stack(means), phi)


def stationary_forecasts(model, current, horizon, local_phi):
    """Return normalized anomaly forecasts [origin, lead, wet pixel].

    Outside the finite FP grid extend the boundary forecast continuously by
    a decaying excess, using the nonnegative part of local SAR persistence.
    This avoids hard clipping extreme current flux observations.
    """
    z = np.asarray(current, dtype=float)
    bounded = np.clip(z, model.grid[0], model.grid[-1])
    excess = z-bounded
    leads = np.arange(1, horizon+1)
    extension = excess[:, None, :] * np.clip(local_phi, 0, .999)[None, None, :]**leads[None,:,None]
    semigroup = np.stack([np.interp(bounded, model.grid, model.conditional_means[h])
                          for h in leads], axis=1) + extension
    relaxation = model.mean + (z[:,None,:]-model.mean)*np.exp(
        -model.relaxation_rate*leads[None,:,None])
    stationary_mean = np.full_like(semigroup, model.mean)
    # Deterministic Euler control using the identical fitted drift, no FP density.
    state = z.copy()
    drift_only = []
    for _ in leads:
        state = state + np.interp(state, model.grid, model.drift)
        drift_only.append(state.copy())
    return {"fp_semigroup": semigroup, "fp_relaxation": relaxation,
            "fp_stationary_mean": stationary_mean,
            "np_drift_euler": np.stack(drift_only, axis=1)}
