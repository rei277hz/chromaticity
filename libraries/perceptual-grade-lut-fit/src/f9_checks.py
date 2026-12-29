"""Replay F9 variants on their actual signed stage inputs and domain-specific probes."""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_diagnostics, alt_order_knots, alt_tone
from . import balance_checks, balance_pipeline, f9_model as model, full, warp_checks as replay, warp_pipeline
from .a02_highlights import A02_1000, ROUNDTRIP_TOLERANCE


@lru_cache(maxsize=1)
def analytic(design):
    inverse = partial(model.grade, design=design, inverse=True)
    graph = jax.make_jaxpr(inverse)(jnp.asarray(design.reset), jnp.zeros((1, 3)))
    return not balance_checks._has_iteration(graph.jaxpr)


@partial(jax.jit, static_argnums=0)
def _tone(design, theta):
    """Test the exact knots on both signs, the terminal ray and every interval's slope."""
    knots = alt_order_knots.knots(design.locations)
    _, source, _ = alt_tone.landmarks_j(warp_pipeline._TONE, theta)
    target = knots[0]
    x = jnp.r_[source, 2. * source[-1] - source[-2]]
    expected = jnp.r_[target, 2. * target[-1] - target[-2]]
    rows = jnp.stack((x, jnp.zeros_like(x), jnp.zeros_like(x)), axis=-1)
    result = model.advance("T", theta, jnp.concatenate((rows, -rows)), knots, design)
    expected = jnp.concatenate((expected, -expected))
    error = jnp.max(jnp.abs(result[:, 0] - expected) / (1. + jnp.abs(expected)))
    samples = jnp.linspace(x[:-1], x[1:], 129).ravel()
    curve = lambda h: model.tone_curve(theta, h, target, design.shapes[1])
    _, derivative = jax.jvp(curve, (samples,), (jnp.ones_like(samples),))
    return error, jnp.min(derivative), jnp.all(jnp.isfinite(derivative))


@partial(jax.jit, static_argnums=0)
def _black(design, level):
    m, q = design.locations[6], design.locations[9]
    # Sample the predicted minimum exactly. It lies at the center of the
    # positive interval for the unit-tangent spline and at black otherwise.
    samples = m * jnp.r_[jnp.linspace(-1., 1., 1025), q]
    curve = lambda x: model.black_j(design, x, level, m, q)
    _, slopes = jax.jvp(curve, (samples,), (jnp.ones_like(samples),))
    return slopes.min(), jnp.all(jnp.isfinite(slopes))


def _verify_black(design, effective, record, *, signed=False):
    level = float(effective[alt_black.LEVEL])
    minimum = model.minimum(design, abs(level) if signed else level)
    cap = model.maximum(design)
    measured, finite = _black(design, level)
    record.update(min_slope=minimum, slope_bound=design.floor, measured_min_slope=float(measured),
                  level=level, max_level=cap, gradient_finite=bool(finite),
                  inverse_amplification=1. / minimum if minimum > 0. else None)
    valid = abs(level) if signed else level
    record["passed"] &= bool(finite and 0. <= valid <= cap + 1.e-10 and minimum >= design.floor - 1.e-10
                             and abs(float(measured) - minimum) < 1.e-10)


def _verify_warp(design, theta, screens):
    # Use the selected range family in both the admission certificate and EV
    # check. The geometry still has to wind once, with strictly positive gain.
    h, dest, gain, ev = balance_pipeline.ramp(design, theta)
    rate = np.diff(dest) / np.diff(h)
    hue = screens["hue_density"]
    cert = design.certified(np.asarray(theta[full.WARP]))
    hue.update(turn=float(dest[-1] - dest[0]), min_rate=float(rate.min()), max_rate=float(rate.max()),
               min_gain=float(gain.min()), max_gain=float(gain.max()), certified=cert)
    hue["passed"] &= bool(cert and rate.min() > 0. and abs(hue["turn"] - 360.) < 1.e-8 and gain.min() > 0.)
    exposure = screens["exposure"]
    bound = 2. if "warp-exposure" in design.ranges else 1.
    exposure.update(min_ev=float(ev.min()), max_ev=float(ev.max()), bound_ev=bound)
    exposure["passed"] &= bool(np.abs(ev).max() <= bound + 1.e-12)


def screen(design, theta, scene, mode, weights, *, tolerance=None):
    """Cover every retained chart row, including the rows without photo mass."""
    scene = np.asarray(scene, dtype=float)
    count = len(scene)
    if (mode not in ("aces", "xyz") or not count or scene.shape != (count, 3)
            or weights is not None and np.shape(weights) != (count,)):
        raise ValueError("Expected a nonempty F9 chart and one weight per row")
    theta = jnp.asarray(theta)
    forward, backward, stage = replay._programs(design, model)

    def roundtrip(rows):
        rgb = forward(theta, rows)
        return rgb, replay._error(backward(theta, rgb), rows)

    rgb, error = replay._blocks(roundtrip, scene)
    # Keep historical comparisons on their original round-trip threshold.
    if tolerance is None:
        tolerance = ROUNDTRIP_TOLERANCE if design == A02_1000 else replay.slope.TOLERANCE
    record = replay._summary(scene, count, error, tolerance=tolerance)
    record["analytic_inverse"] = analytic(design)
    record["passed"] &= record["analytic_inverse"]
    screens = {"open_roundtrip": record}
    points, = replay._blocks(lambda rows: (replay._ENTER(theta, rows),), scene)
    effective = model.settings(theta, alt_order_knots.knots(design.locations), design)
    for token in design.order:
        probes = balance_checks._stress(token, design, effective)
        rows = np.vstack((points, probes))
        moved, errors, drift = replay._blocks(lambda block: stage(token, effective, block), rows)
        failed = ~np.isfinite(drift) | (drift > 1.e-10)
        if token != "B":
            failed |= np.sign(rows[:, 0]) != np.sign(moved[:, 0])
        record = replay._summary(rows, count, errors, tolerance=tolerance, extra=failed)
        if token in "XE":
            record["max_ray_error" if token == "E" else "max_brightness_error"] = float(drift.max())
        if token == "B":
            _verify_black(design, effective, record)
        if token == "T":
            error, slope, finite = _tone(design, effective)
            record.update(max_landmark_error=float(error), min_slope=float(slope), gradient_finite=bool(finite))
            record["passed"] &= bool(finite and slope > 0. and error <= replay.slope.TOLERANCE)
        screens[replay._NAMES[token]] = record
        points = moved[:count]
    _verify_warp(design, theta, screens)
    if mode == "aces":
        screens["output"] = replay._display(design, theta, rgb, options=design.output)
    balance_checks.hue_diagnostics(design, theta, screens)
    return {name: alt_diagnostics._safe(result, {})[0] for name, result in screens.items()}


curves = balance_checks.curves
