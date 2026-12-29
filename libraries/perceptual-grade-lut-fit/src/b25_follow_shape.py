"""Measure actual Follow saturation along the output H–K brightness axis."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import b25_follow_model as model


WHITE = 100.
GUIDES = (.25, .5, .75)
SAMPLES = 257
SLOPE_TOLERANCE = 1.e-6
CURVATURE_TOLERANCE = 1.e-6
SECTIONS = ("Black–Low Midtones", "Low Midtones–Midtones", "Midtones–White",
            "White–Highlights", "Above Highlights")


def saturation(q, gain):
    """Apply Follow in normalized saturation coordinates at fixed H–K."""
    q = jnp.asarray(q)
    adjusted = q * gain
    return adjusted / jnp.hypot(jnp.sqrt((1. - q) * (1. + q)), adjusted)


@partial(jax.jit, static_argnames=("design",))
def _sample(theta, x, *, design):
    prepared = model.prepare(theta, design=design)
    q = jnp.asarray(GUIDES)

    def value(t):
        return saturation(q, model.follow_gain_at_output(WHITE * t, theta, prepared))

    def slope(t):
        return jax.jvp(value, (t,), (jnp.ones_like(t),))[1]

    def both(t):
        first, second = jax.jvp(slope, (t,), (jnp.ones_like(t),))
        return value(t), first, second

    return jax.vmap(both)(x)


def reversals(values):
    """Count resolved sign changes, skipping a near-zero curvature plateau."""
    v = np.asarray(values)
    cutoff = max(CURVATURE_TOLERANCE, 1.e-8 * np.max(np.abs(v), initial=0.))
    sign = np.sign(v[np.abs(v) > cutoff])
    return int(np.count_nonzero(np.diff(sign)))


def _boundary(points, width, sample):
    # Both offsets are inside the same analytic segment. Extrapolate the
    # inner half step to the knot to estimate the one-sided limit without
    # differentiating a piecewise branch exactly on its boundary.
    delta = width * 1.e-6
    probes = points[:, None] + delta[:, None] * np.array([1., .5])[None, :]
    value, slope, _ = sample(probes.ravel())
    return tuple(2. * a[1::2] - a[::2] for a in (value, slope))


def measure(sample, breaks):
    """Audit a sampled response given five ordered Tone destinations."""
    breaks = np.asarray(breaks, dtype=float) / WHITE
    if breaks.shape != (5,) or breaks[0] != 0. or not np.all(np.diff(breaks) > 0.):
        raise ValueError("Expected five increasing output Tone anchors")
    edges = np.r_[breaks, max(1.25, 1.15 * breaks[-1])]
    widths = np.diff(edges)
    unit = np.linspace(1.e-6, 1. - 1.e-6, SAMPLES)
    x = edges[:-1, None] + widths[:, None] * unit

    def checked(points):
        parts = tuple(np.asarray(a) for a in sample(points))
        if any(a.shape != (len(points), len(GUIDES)) or not np.isfinite(a).all() for a in parts):
            raise ValueError("Nonfinite Follow curve, slope or curvature")
        return parts

    y, _, second = (a.reshape(len(SECTIONS), SAMPLES, len(GUIDES)) for a in checked(x.ravel()))
    left_value, left_slope = _boundary(edges[1:-1], -widths[:-1], checked)
    right_value, right_slope = _boundary(edges[1:-1], widths[1:], checked)
    boundaries, intervals = [], []
    for i, name in enumerate(SECTIONS):
        a, b = y[i, 0], y[i, -1]
        overshoot = np.maximum(np.minimum(a, b) - y[i], y[i] - np.maximum(a, b))
        intervals.append(dict(name=name, lightness=(WHITE * edges[i:i + 2]).tolist(),
                              reversals=[reversals(second[i, :, j]) for j in range(len(GUIDES))],
                              max_curvature=np.max(np.abs(second[i]), axis=0).tolist(),
                              bow_beyond_endpoints=np.max(overshoot, axis=0).tolist()))
        if i < len(left_slope):
            boundaries.append(dict(lightness=float(WHITE * edges[i + 1]),
                                   left_slope=left_slope[i].tolist(), right_slope=right_slope[i].tolist(),
                                   slope_jump=(right_slope[i] - left_slope[i]).tolist(),
                                   value_jump=(right_value[i] - left_value[i]).tolist()))
    jumps = np.asarray([r["slope_jump"] for r in boundaries])
    return dict(intervals=intervals, knots=boundaries, input_saturation=list(GUIDES),
                curvature_reversals=sum(sum(r["reversals"]) for r in intervals),
                slope_jumps=int(np.count_nonzero(np.abs(jumps) > SLOPE_TOLERANCE)),
                maximum_slope_jump=float(np.max(np.abs(jumps))),
                maximum_value_jump=float(np.max(np.abs(right_value - left_value))),
                curves=dict(lightness=(WHITE * x[:, ::4]).tolist(), saturation=y[:, ::4].tolist()))


def audit(d, grades):
    """Use each grade's frozen controls, omitting later appearance stages."""
    result = {}
    for grade in grades:
        label, mode = grade["grade"], grade["mode"]
        z = np.asarray(grade["unit"])
        if z.shape != d.origin.shape or not np.all((z >= 0.) & (z <= 1.)):
            raise ValueError("Invalid fitted Follow controls")
        theta = model.decode(z, d.mask(mode), d)
        _, breaks, _, _ = model.prepare(theta, design=d)
        result[label] = measure(lambda x: _sample(theta, x, design=d), breaks)
    return result
