"""Independently place the baseline Saturation (S) and chroma compression (C) stages."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import control_appearance as appearance, control_density, control_hue, control_landmarks
from . import control_scores, stages


_INDICES = {
    "S": np.array(appearance.APPEARANCE_INDICES[:2]),
    "C": np.array(appearance.APPEARANCE_INDICES[2:]),
}


def apply(token, theta, points, *, inverse=False):
    """Apply a single operation to signed J_A, a, b at its current location."""
    if token == "S":
        return appearance.radial(points, theta, control_hue.RESPONSE, inverse=inverse)
    if token == "C":
        return stages._shoulder(points[..., 0], points[..., 1:], theta[control_density.SHOULDER],
                                shadow=theta[control_landmarks.TRANSITION], inverse=inverse)
    raise ValueError(f"Unknown Appearance operation {token}")


def inverse(token, theta, points):
    return apply(token, theta, points, inverse=True)


@partial(jax.jit, static_argnums=0)
def _inspect(token, theta, rows):
    moved = apply(token, theta, rows)
    back = inverse(token, theta, moved)
    err = jnp.max(jnp.abs(back - rows) / (1. + jnp.abs(rows)), axis=-1)
    preserved = jnp.all(jnp.sign(moved[:, 0]) == jnp.sign(rows[:, 0]))
    return err, preserved


@partial(jax.jit, static_argnums=0)
def _jacobian(token, theta, points):
    indices = _INDICES[token]

    def move(controls):
        return apply(token, theta.at[indices].set(controls), points)
    return jax.jacfwd(move)(theta[indices])


def _overlap(token, theta, points, weights):
    # Compare only controls acting together at this location. Their inputs can
    # differ when other operations intervene or compression precedes saturation.
    weights = np.ones(len(points)) if weights is None else np.asarray(weights)
    supported = weights > 0.
    jac = np.asarray(_jacobian(token, theta, np.asarray(points)[supported]))
    if not np.isfinite(jac).all():
        return None
    weighted = jac * np.sqrt(weights[supported, None, None] / weights.sum())
    indices = _INDICES[token]
    columns = weighted.reshape(-1, len(indices))
    names = control_hue.RESPONSE.names()
    return {names[i]: control_scores.projected_share(columns[:, k], np.delete(columns, k, axis=1))
            for k, i in enumerate(indices)}


def screen(token, theta, points, *, weights=None):
    # The diagnostic replay constructs JAX ramps on import. Search workers
    # load the transform while tracing and must not initialize these ramps.
    from . import control_slope_replay as slope

    pivot = appearance.PIVOT if token == "S" else appearance.KNEE
    probes = slope.stress(float(theta[control_landmarks.TRANSITION]), float(theta[pivot]))
    err, sign = map(np.asarray, _inspect(token, theta, np.vstack((points, probes))))
    failed = ~np.isfinite(err) | (err > slope.TOLERANCE)
    overlap = _overlap(token, theta, points, weights)
    return {
        "passed": bool(not failed.any() and sign and overlap is not None),
        "chart": len(points), "synthetic": len(probes), "tested": len(err),
        "tolerance": slope.TOLERANCE, "failures": int(failed.sum()),
        "max_error": float(err.max()) if np.isfinite(err).all() else None,
        "sign_preserved": bool(sign), "overlap": overlap,
    }


def curves(token, theta):
    radius = np.linspace(0., 400., 401)
    rows = jnp.column_stack((np.full_like(radius, 100.), radius, np.zeros_like(radius)))
    moved = apply(token, theta, rows)
    return {"Final chroma": [radius.tolist(), moved[:, 1].tolist()],
            "Lightness shift": [radius.tolist(), (moved[:, 0] - 100.).tolist()]}
