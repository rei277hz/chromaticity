"""Replay signed Appearance, including local sensitivities before display mapping."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_appearance as model, control_scores, control_slope_replay as slope, stages


def _pivot(options, theta):
    if any(k in model.saturation.OPTIONS for k in options):
        return model.saturation.pivot(options, theta)
    if "sat-muted-vivid" in options:
        return .5
    return float(theta[model.K if {"sat-unified", "sat-shared"}.intersection(options) else model.P])


@partial(jax.jit, static_argnums=0)
def _inspect(options, theta, points, probes, radii):
    rows = jnp.vstack((points, probes))
    mapped = model.apply(options, theta, rows)
    back = model.apply(options, theta, mapped, inverse=True)
    errors = jnp.max(jnp.abs(back - rows) / (1. + jnp.abs(rows)), axis=1)
    sign = jnp.all(jnp.sign(mapped[:, 0]) == jnp.sign(rows[:, 0]))
    # Centered chroma secants across knots and a one-sided secant at zero.
    samples = jnp.stack((jnp.full_like(radii, 100.), radii, jnp.zeros_like(radii)), axis=-1)
    chroma = model.apply(options, theta, samples)[..., 1]
    slopes = (chroma[1] - chroma[0]) / (radii[1] - radii[0])
    return errors, sign, slopes


@partial(jax.jit, static_argnums=0)
def _jacobian(options, theta, points, indices):
    def move(settings):
        return model.apply(options, theta.at[indices].set(settings), points)
    return jax.jacfwd(move)(theta[indices])


def _overlap(options, theta, points, weights):
    # Project the local change in signed (J_A, a, b) on the span of the other
    # active Appearance controls. Null directions have no defined overlap.
    base = model._BASE
    names, active = list(base.names()), base.mask("xyz")
    model.configure(options, names, base.reset.copy(), active)
    indices = np.asarray([i for i in (*model.prior.APPEARANCE_INDICES, model.HIGH) if active[i]])
    if not len(indices):
        return {}
    weights = np.ones(len(points)) if weights is None else np.asarray(weights)
    supported = weights > 0.
    jac = np.asarray(_jacobian(options, theta, np.asarray(points)[supported], indices))
    if not np.isfinite(jac).all():
        return None
    weighted = jac * np.sqrt(weights[supported, None, None] / weights.sum())
    columns = weighted.reshape(-1, len(indices))
    return {names[index]: control_scores.projected_share(columns[:, k], np.delete(columns, k, axis=1))
            for k, index in enumerate(indices)}


def screen(options, theta, points, *, weights=None):
    pivot = _pivot(options, theta)
    probes = np.vstack((slope.stress(65., float(theta[model.K])), slope.stress(65., pivot)))
    center = np.array([0., 100. * stages.chroma_slope.raw_saturation(pivot), 400.])
    radii = np.maximum(0., center + np.array([[-1.e-5], [1.e-5]]))
    err, sign, slopes = map(np.asarray, _inspect(options, theta, points, probes, radii))
    failed = ~np.isfinite(err) | (err > slope.TOLERANCE)
    overlap = _overlap(options, theta, points, weights)
    passed = not failed.any() and sign and np.isfinite(slopes).all() and overlap is not None
    return {
        "passed": bool(passed), "tested": len(err), "failures": int(failed.sum()),
        "max_error": float(err.max()) if np.isfinite(err).all() else None,
        "sign_preserved": bool(sign), "overlap": overlap,
        **{name: float(value) if np.isfinite(value) else None
           for name, value in zip(("neutral_slope", "pivot_slope", "high_slope"), slopes, strict=True)},
    }


def curves(options, theta):
    c = np.linspace(0., 400., 401)
    rows = jnp.column_stack((np.full_like(c, 100.), c, np.zeros_like(c)))
    final = model.apply(options, theta, rows)
    series = {"Final chroma": [c.tolist(), final[:, 1].tolist()],
              "Lightness shift": [c.tolist(), (final[:, 0] - 100.).tolist()]}
    if "compression-first" in options:
        shoulder = tuple(k for k in options if k in model.compression.OPTIONS)
        moved = model.compression.apply(shoulder, theta, rows)
        series["Before saturation"] = [c.tolist(), moved[:, 1].tolist()]
    elif "sat-unified" not in options:
        radial = model.radial(options, theta, rows)
        series["Before compression"] = [c.tolist(), radial[:, 1].tolist()]
    return series
