"""Recover input hue, saturation and signed lightness for a fitted Warp."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_warp as model, control_warp_tone as geometry, full, stages, warp


def _invert_rational(u, secant, left, right):
    # Reflect about the nearer endpoint to avoid cancellation close to a knot.
    reverse = u > .5
    y = jnp.where(reverse, 1. - u, u)
    d = jnp.where(reverse, right, left)
    b = d - (left + right - 2. * secant) * y
    a = secant - b
    c = y * secant
    root = jnp.sqrt(jnp.maximum(b * b + 4. * a * c, 0.))
    t = jnp.where(b >= 0., 2. * c / jnp.where(b >= 0., root + b, 1.),
                  (root - b) / (2. * jnp.where(b < 0., a, 1.)))
    return jnp.where(reverse, 1. - t, t)


def _source(options, anchors, output_hue):
    offsets = anchors[:, 2]
    gaps = jnp.mod(60. + jnp.roll(offsets, -1) - offsets, 360.)
    starts = jnp.cumsum(jnp.r_[0., gaps[:-1]])
    rel = jnp.mod(output_hue - (30. + offsets[0]), 360.)
    i = jnp.searchsorted(starts[1:], rel, side="right", method="compare_all")
    y = jnp.clip(rel - starts[i], 0., gaps[i])
    if "hue-cubic" in options:
        def step(_, bounds):
            low, high = bounds
            mid = (low + high) * .5
            lower = model.hue_segment(options, anchors, i, mid) <= y
            return jnp.where(lower, mid, low), jnp.where(lower, high, mid)
        low, high = jax.lax.fori_loop(0, 54, step, (jnp.zeros_like(y), jnp.ones_like(y)))
        return i, .5 * (low + high)
    rates = gaps / 60.
    split = .5 + .005 * anchors[:, 4]
    first, last = 2. * rates * split, 2. * rates * (1. - split)
    middle = model._average(options, first, last)
    primary = model._average(options, jnp.roll(rates, 1), rates)
    fraction = y / gaps[i]
    upper = fraction >= split[i]
    u = jnp.where(upper, (fraction - split[i]) / (1. - split[i]), fraction / split[i])
    t = _invert_rational(u, jnp.where(upper, last[i], first[i]), jnp.where(upper, middle[i], primary[i]),
                         jnp.where(upper, primary[(i + 1) % 6], middle[i]))
    return i, jnp.where(upper, .5 + .5 * t, .5 * t)


def _inverse_weight(options, output, half, gain):
    scale = jnp.max(jnp.abs(output), axis=-1)
    ja, x, y = jnp.moveaxis(output / jnp.where(scale > 0., scale, 1.)[..., None], -1, 0)
    a, b = (half * ja)**2, x**2 + y**2
    if "density-protect" in options:
        # For z = (C / (half J))² solve a z² + (a − b/g²) z − b = 0.
        # Choose the conjugate root for z or 1/z, then evaluate w = z/(1+z).
        q = a - b / gain**2
        root = jnp.sqrt(q**2 + 4. * a * b)
        other = root + jnp.abs(q)
        num = jnp.where(q >= 0., 2. * b, other)
        den = other + 2. * jnp.where(q >= 0., b, a)
        return num / jnp.where(den > 0., den, 1.)
    return b / jnp.where(b > 0., b + a * gain**2, 1.)


def inverse(options, theta, output):
    controls = theta[full.WARP]
    anchors = controls[:-1].reshape(6, 5)
    chroma = stages._chroma(output[..., 1:])
    hue = jnp.rad2deg(jnp.arctan2(output[..., 2], jnp.where(chroma > 0., output[..., 1], 1.)))
    i, t = _source(options, anchors, hue)
    gain, stops = model.shape(options, anchors, i, t)
    w = _inverse_weight(options, output, controls[-1], gain)
    if "density-protect" in options:
        gain = 1. / jnp.sqrt(1. - w + w / gain**2)
    angle = jnp.deg2rad(30. + 60. * (i + t))
    scale = jnp.exp2(-stops * w)
    ab = (chroma * scale / gain)[..., None] * jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)
    unscaled = scale[..., None] * output
    return model.compensate(options, unscaled[..., 0], unscaled[..., 1:], ab, inverse=True)


@partial(jax.jit, static_argnums=0)
def _recover(options, theta, inputs):
    output = model.apply(options, theta, inputs)
    recovered = inverse(options, theta, output)
    errors = jnp.abs(recovered - inputs) / (1. + jnp.abs(inputs))
    sign = jnp.all(jnp.sign(inputs[..., 0]) == jnp.sign(output[..., 0]))
    failed = ~jnp.isfinite(errors) | (errors > 1.e-8)
    return jnp.max(errors), jnp.sum(jnp.any(failed, axis=-1)), sign


@partial(jax.jit, static_argnums=0)
def _ramp(options, theta):
    anchors = theta[full.WARP][:-1].reshape(6, 5)
    hue = jnp.linspace(0., 360., 7201)
    i, t = warp.sector_fraction(hue)
    span = jnp.mod(60. + jnp.roll(anchors[:, 2], -1) - anchors[:, 2], 360.)
    start = jnp.cumsum(jnp.r_[0., span[:-1]]) + anchors[0, 2] + 30.
    dest = start[i] + model.hue_segment(options, anchors, i, t) - jnp.where(hue < 30., 360., 0.)
    gain, stops = model.shape(options, anchors, i, t)
    influence = model._bell(options, t)
    return hue, dest, gain, stops, influence


def _probes():
    h, j, c = np.meshgrid(np.deg2rad(np.arange(24) * 15.), [-120., -1., 0., 1., 120.],
                          [0., 1.e-6, .2, 1., 50., 200.], indexing="ij")
    return np.column_stack((j.ravel(), (c * np.cos(h)).ravel(), (c * np.sin(h)).ravel()))


def screen(options, theta, points):
    rows = np.vstack((points, _probes()))
    err, count, sign = _recover(options, theta, rows)
    h, dest, gain, stops, bell = map(np.asarray, _ramp(options, theta))
    rates = np.diff(dest) / np.diff(h)
    sweep = float(dest[-1] - dest[0])
    anchors = np.arange(600, 7200, 1200)
    actual = dest[anchors] - h[anchors]
    target = theta[full.WARP][2:-1:5]
    drift = np.max(np.abs((actual - target + 180.) % 360. - 180.))
    finite = bool(np.isfinite(err) and np.isfinite([dest, gain, stops, bell]).all())
    passed = bool(finite and sign and err <= 1.e-8 and gain.min() > 0. and rates.min() > 0.
                  and abs(sweep - 360.) < 1.e-8 and drift < 1.e-8 and geometry.BOUNDS["midpoint"][0][-1]
                  <= theta[full.WARP][-1] <= 1.)
    def value(x):
        return float(x) if np.isfinite(x) else None

    return {"passed": passed, "max_error": value(err),
            "failures": int(count), "sign_preserved": bool(sign), "tested": len(rows),
            "turn": value(sweep), "min_rate": value(rates.min()), "max_rate": value(rates.max()),
            "min_gain": value(gain.min()), "max_gain": value(gain.max()),
            "bell_fwhm_deg": float(np.count_nonzero(bell[600:1800] >= .5) * .05)}


def curves(options, theta):
    h, dest, gain, stops, bell = map(np.asarray, _ramp(options, theta))
    shift = dest - h
    shift -= 360. * np.rint(np.median(shift) / 360.)
    rates = np.gradient(dest, h)
    return {key: [h[::20].tolist(), values[::20].tolist()] for key, values in (
        ("Hue shift (°)", shift), ("Hue rate", rates), ("Radial gain", gain),
        ("Exposure (EV)", stops), ("Midpoint weight", bell))}
