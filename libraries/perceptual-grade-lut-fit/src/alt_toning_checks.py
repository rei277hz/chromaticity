"""Signed Toning replay, join continuity and local influence on supported colors."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_toning as model, control_toning_select as prior


@partial(jax.jit, static_argnums=0)
def _inspect(options, theta, points, probes, levels):
    rows = jnp.vstack((points, probes))
    mapped = model.apply(options, theta, rows)
    back = model.apply(options, theta, mapped, inverse=True)
    errors = jnp.max(jnp.abs(back - rows) / (1. + jnp.abs(rows)), axis=1)
    # The full determinant equals the opponent submatrix determinant since
    # signed J_A is unchanged. Probe both branches and the zero plane.
    def move(point):
        return model.apply(options, theta, point)[1:]
    jac = jax.vmap(jax.jacfwd(move))(probes)[:, :, 1:]
    det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
    joins = jnp.stack((levels, jnp.zeros_like(levels), jnp.zeros_like(levels)), axis=-1)
    moved = model.apply(options, theta, joins)
    jump = jnp.max(jnp.abs(jnp.diff(moved[..., 1:], axis=1)))
    return errors, jnp.min(det), jump, jnp.all(mapped[:, 0] == rows[:, 0])


@partial(jax.jit, static_argnums=0)
def _influence(options, theta, points):
    """Local output a/b displacement per unit of each native Toning control."""
    def move(pairs):
        return model.apply(options, theta.at[model.PAIRS].set(pairs), points)[:, 1:]
    jac = jax.jacfwd(move)(theta[model.PAIRS])
    amount = None
    if "tint-shared" in options:
        # The last a slot is the sole amount coefficient. Use its full vector
        # response, without the two-axis averaging used for editable pairs.
        amount = jnp.linalg.norm(jac[:, :, -1, 0], axis=1)
    if any(key in options for key in model._REDUCED):
        jac = jac[:, :, :-1]
    return jnp.sqrt(.5 * jnp.sum(jac**2, axis=(1, 3))), amount


def _knots(options, theta):
    knots = model.KNOTS.copy()
    if "tint-peak" in options:
        knots[-1] = theta[model.PEAK]
    return knots


def screen(options, theta, points, *, weights=None):
    knots = _knots(options, theta)
    sides = knots[1:, None] + np.array([-1.e-7, 1.e-7])
    probes = np.vstack((prior.SIGNED_GRID, np.column_stack((sides.ravel(), np.zeros((sides.size, 2))))))
    err, det, jump, preserved = map(np.asarray, _inspect(options, theta, points, probes, sides))
    failed = ~np.isfinite(err) | (err > 1.e-8)
    weights = np.ones(len(points)) if weights is None else np.asarray(weights)
    supported = weights > 0.
    pairs, amount = _influence(options, theta, np.asarray(points)[supported])
    pairs = np.asarray(pairs)
    labels = ["Shadows", "Low midtones", "Midtones", "White", "Highlights"]
    finite = np.isfinite(pairs).all()
    if amount is not None:
        amount = np.asarray(amount)
        finite &= np.isfinite(amount).all()
    passed = finite and preserved and not failed.any() and np.isfinite(det) and det > 0. and jump < 1.e-3
    return {
        "passed": bool(passed), "tested": len(err), "failures": int(failed.sum()),
        "max_error": float(err.max()) if np.isfinite(err).all() else None,
        "min_determinant": float(det) if np.isfinite(det) else None,
        "max_join_jump": float(jump) if np.isfinite(jump) else None,
        "pair_labels": labels[:pairs.shape[1]],
        "mean_pair_sensitivity": np.average(pairs, axis=0, weights=weights[supported]).tolist() if finite else None,
        "peak_pair_sensitivity": pairs.max(axis=0).tolist() if finite else None,
        "mean_amount_sensitivity": (float(np.average(amount, weights=weights[supported]))
                                    if finite and amount is not None else None),
        "peak_amount_sensitivity": float(amount.max()) if finite and amount is not None else None,
    }


def curves(options, theta):
    x = np.unique(np.r_[np.arange(401.), _knots(options, theta)])
    neutral = jnp.column_stack((x, np.zeros((len(x), 2))))
    moved = model.apply(options, jnp.asarray(theta), neutral)
    return {f"Toning {name}": [x.tolist(), moved[:, index].tolist()]
            for index, name in enumerate(("a", "b"), 1)}
