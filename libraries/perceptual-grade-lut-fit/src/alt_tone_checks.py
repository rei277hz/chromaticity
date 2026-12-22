"""Tone inverses, raw source separation and actual H–K mapping diagnostics."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_tone as model, control_toning as toning, stages, tone


_RATIONAL = model.EXACT - model.CUBIC
_TOLERANCE = 1.e-8


def _undo_rational(y, source, target, slopes):
    """Stable root of (s − B)t² + Bt − sy = 0 within the selected segment."""
    i = jnp.searchsorted(target[1:-1], y, side="right", method="compare_all")
    width, height = source[i + 1] - source[i], target[i + 1] - target[i]
    s = height / width
    unit = jnp.clip((y - target[i]) / height, 0., 1.)
    offset = slopes[i] * (1. - unit) - slopes[i + 1] * unit
    b = offset + 2. * s * unit
    a = s - b
    # Avoid subtracting two very large terms near the right endpoint of a
    # compressed source interval. Both terms of this discriminant are positive.
    root = jnp.sqrt(offset**2 + 4. * s**2 * unit * (1. - unit))
    t = jnp.where(b >= 0., 2. * s * unit / (b + root), (root - b) / (2. * a))
    return source[i] + width * t


def inverse(options, theta, y, *, target=None):
    """Invert the monotone magnitude before restoring the original chart ray."""
    _, source, default_target = model.landmarks_j(options, theta)
    if target is None:
        target = default_target
    elif not _RATIONAL.intersection(options):
        raise ValueError("Custom inverse knots require a rational Tone spline")
    rates = jnp.diff(target) / jnp.diff(source)
    if _RATIONAL.intersection(options):
        # Evaluate the native spline tangents before any Shadow Contrast reshape.
        slopes = jax.jvp(lambda x: model._exact(options, theta, source, target, x),
                         (source,), (jnp.ones_like(source),))[1]
        v = y
        if not {"tone-kernel-direct", "tone-kernel-tangent"}.intersection(options):
            shape = jnp.ones_like(target).at[1].set(jnp.exp2(theta[model.SHADOW]))
            v = _undo_rational(v, target, target, shape)
        result = _undo_rational(v, source, target, slopes)
        distance = jnp.maximum(0., y - target[-1])
        if "tone-tail-unit" in options:
            b = rates[-1] * source[-1] - distance
            c = source[-1] * distance
            root = jnp.sqrt(b**2 + 4. * c)
            tail = jnp.where(b >= 0., 2. * c / (b + root), .5 * (root - b))
        else:
            tail = distance / rates[-1]
        return jnp.where(y > target[-1], source[-1] + tail, result)

    # The integrated windows stay above the floor beyond peak. A terminal
    # extension can also approach unit slope. Both bound the bisection bracket.
    minimum = jnp.minimum(1., rates.min())
    if {"tone-floor-zero", "tone-floor-free"}.intersection(options):
        minimum *= 1.e-5
    elif "tone-floor-half" in options:
        minimum *= .5
    upper = source[-1] + jnp.maximum(0., y - target[-1]) / minimum

    def halve(_, bounds):
        left, right = bounds
        mid = .5 * (left + right)
        lower = model.curve(options, theta, mid) < y
        return jnp.where(lower, mid, left), jnp.where(lower, right, mid)

    result = .5 * sum(jax.lax.fori_loop(0, 62, halve, (jnp.zeros_like(y), upper)))
    return jnp.where(y == 0., 0., result)


def _mapping(options, theta, x):
    return jax.jvp(lambda h: model.curve(options, theta, h), (x,), (jnp.ones_like(x),))


@partial(jax.jit, static_argnums=0)
def _measure(options, theta, points):
    raw, source, target = model.landmarks_j(options, theta)
    near = source[1:, None] + jnp.array([-1.e-9, 0., 1.e-9])
    levels = jnp.r_[0., 1.e-5, raw, near.ravel(), jnp.linspace(0., 2. * source[-1], 129)]
    ja = jnp.repeat(jnp.r_[-levels, levels], 3)
    c = jnp.tile(jnp.array([0., 1., 120.]), 2 * len(levels))
    probes = jnp.column_stack((ja, .6 * c, -.8 * c))
    rows = jnp.vstack((points, probes))
    toned, elasticity = model.apply(options, theta, rows)
    y = toning.brightness(toned)
    h = inverse(options, theta, y)
    gain = tone.ray_gain(toned[:, 0], tone.HK * stages._chroma(toned[:, 1:]),
                         jnp.where(y == 0., 1., h), y == 0.)
    errors = jnp.max(jnp.abs(toned * gain[:, None] - rows) / (1. + jnp.abs(rows)), axis=1)
    failures = jnp.sum(~jnp.isfinite(errors) | (errors > _TOLERANCE))
    mapped, slope = _mapping(options, theta, near)
    joins = jnp.maximum(jnp.ptp(mapped, axis=1) / (1. + mapped[:, 1]),
                        jnp.ptp(slope, axis=1) / (1. + slope[:, 1])).max()

    # Slider sensitivity is measured at fixed input brightness, in H–K per EV.
    ramp = jnp.linspace(0., 100., 401)
    def sensitivity(index):
        d = jnp.zeros_like(theta).at[index].set(theta[index] * jnp.log(2.))
        return jax.jvp(lambda v: model.curve(options, v, ramp), (theta,), (d,))[1]
    influence = jnp.stack((sensitivity(9), sensitivity(10)))
    grad = jax.grad(lambda v: model.curve(options, v, levels).sum())(theta)
    finite = (jnp.isfinite(grad).all() & jnp.isfinite(influence).all() & jnp.isfinite(elasticity).all())
    actual = model.curve(options, theta, raw)
    effective = model.curve(options, theta, source)
    return (jnp.max(errors), failures, joins, jnp.min(elasticity), finite, len(probes),
            raw, source, target, actual, effective, influence)


def screen(options, theta, points):
    (worst, failures, jump, elasticity, gradients, probes, raw, source,
     target, actual, effective, influence) = map(np.asarray, _measure(options, theta, points))
    gap = model._gap(options)
    spacing = float(raw[2] - raw[1])
    exact = bool(model.EXACT.intersection(options))
    # The source spacing guard can move Midtones. An interpolating spline
    # must hit its effective knots, even when the requested inputs coincide.
    raw_error = float(np.max(np.abs(actual - target)))
    effective_error = float(np.max(np.abs(effective - target)))
    rms = np.sqrt(np.mean(influence**2, axis=1))
    similarity = np.mean(influence[0] * influence[1]) / np.prod(rms) if np.prod(rms) > 0. else None
    passed = (not int(failures) and bool(gradients) and float(jump) < 1.e-4
              and float(elasticity) > 0. and (gap is None or spacing >= gap - 1.e-9)
              and (not exact or effective_error < _TOLERANCE))
    return {"passed": bool(passed), "chart": len(points), "synthetic": int(probes),
            "tolerance": _TOLERANCE, "max_error": float(worst) if np.isfinite(worst) else None,
            "failures": int(failures), "gradient_finite": bool(gradients),
            "inverse": "analytic" if _RATIONAL.intersection(options) else "bisection",
            "min_elasticity": float(elasticity), "max_join_variation": float(jump),
            "source_nits": [float(v) for v in tone.input_nits(theta[9:12])],
            "guarded": bool(source[2] > raw[2]),
            "raw_max_knot_error": raw_error, "effective_max_knot_error": effective_error,
            "source_hk": raw.tolist(), "effective_hk": source.tolist(),
            "target_hk": target.tolist(), "mapped_hk": actual.tolist(), "effective_mapped_hk": effective.tolist(),
            "source_gap_ev": float(np.log2(theta[10] / theta[9])), "source_gap": spacing,
            "effective_gap": float(source[2] - source[1]), "mapped_gap": float(actual[2] - actual[1]),
            "slider_rms_per_ev": rms.tolist(), "slider_cosine": None if similarity is None else float(similarity)}


def curves(options, theta):
    x = jnp.linspace(0., 400., 401)
    y, slope = _mapping(options, theta, x)
    elasticity = jnp.where(x == 0., 1., x * slope / y)
    return {"Mapped H–K": [x.tolist(), y.tolist()], "Tone slope": [x.tolist(), slope.tolist()],
            "Tone elasticity": [x.tolist(), elasticity.tolist()]}
