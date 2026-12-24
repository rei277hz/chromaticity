"""Periodic interpolation, brightness and neutral-protection trials on six named Warp hues."""
import jax.numpy as jnp
import numpy as np

from . import control_density as density, control_protection, control_toning
from . import control_warp_tone as geometry, full, stages, tone, warp


OPTIONS = {
    "exposure-smooth": ("exposure-kernel", "Smooth Exposure", "Interpolate stops with t²(3 − 2t).", 1),
    "exposure-cubic": ("exposure-kernel", "Cubic Exposure", "Periodic monotone Hermite interpolation of stops.", 2),
    "exposure-1": ("exposure-range", "Exposure ±1 EV", "Double the six Exposure ranges.", 0),
    "exposure-2": ("exposure-range", "Exposure ±2 EV", "Quadruple the six Exposure ranges.", 0),
    "density-linear": ("density-base", "Linear gain", "Interpolate primary gains linearly.", -3),
    "density-smooth": ("density-base", "Smooth gain", "Interpolate primary gains with t²(3 − 2t).", -2),
    "density-cubic": ("density-base", "Cubic gain", "Periodic monotone Hermite interpolation of gains.", -1),
    "density-rational": ("density-base", "Rational gain", "Blend primary gains with t² / (t² + (1 − t)²).", -1),
    "bell-quadratic": ("density-bell", "Quadratic bell", "Two joined quadratic ramps on each half sector.", 1),
    "bell-narrow": ("density-bell", "Narrow bell", "Square the original quartic bell B.", 1),
    "bell-broad": ("density-bell", "Broad bell", "Replace the quartic bell B with B(2 − B).", 1),
    "density-multiply": ("density-trim", "Rational midpoint", "With d = trim × bell, multiply by 1 + d if d ≥ 0 or 1/(1 − d) otherwise.", -1),
    "hue-cubic": ("hue-base", "Cubic hue", "Monotone Hermite halves with slopes limited to twice each adjacent rate.", 3),
    "hue-geometric": ("hue-slopes", "Geometric derivatives", "Use √(ab) at primary and midpoint knots.", 0),
    "hue-arithmetic": ("hue-slopes", "Limited arithmetic derivatives", "Use min((a + b)/2, 2 min(a, b)) at all knots.", 0),
    "compensation-half": ("compensation", "Half compensation", "Restore the average of original and edited H–K squared.", 1),
    "compensation-none": ("compensation", "No compensation", "Preserve J_A during radial edits.", -5),
    "compensation-quadratic": ("compensation", "Quadratic brightness", "Preserve J_A² + 0.66 C².", -2),
    "density-protect": ("protection", "Protect Density", "With Exposure weight w, use gain 1/√(1 − w + w/g²).", 3),
}
# Retain these measurements for comparison. All candidate designs must
# preserve the established H–K brightness during a Density edit.
DIAGNOSTIC = ("compensation-half", "compensation-none", "compensation-quadratic")
_EXPOSURES = slice(full.WARP.start, full.WARP.stop - 1, 5)
_ANGLES = np.arange(30., 360., 60.)


def compatible(options):
    return True


def configure(options, names, reset, active):
    pass


def _multiplier(options):
    return 2. if "exposure-1" in options else 4. if "exposure-2" in options else 1.


def start(options, z, origin):
    if _multiplier(options) != 1.:
        z[_EXPOSURES] = .5 + (z[_EXPOSURES] - .5) / _multiplier(options)


def decode(options, z, theta):
    # The host Warp certificate expects normalized ±0.5 exposure slots.
    return theta


def physical(options, theta):
    result = np.array(theta)
    result[_EXPOSURES] *= _multiplier(options)
    return result


def _smooth(t):
    return t * t * (3. - 2. * t)


def _hermite(t, left, right, slope_l, slope_r):
    return left + _smooth(t) * (right - left) + t * (1. - t) * ((1. - t) * slope_l - t * slope_r)


def _periodic(values, i, j, t):
    a = values - jnp.roll(values, 1)
    b = jnp.roll(values, -1) - values
    # Equal-spacing monotone Hermite slopes vanish at a local extremum.
    tangent = jnp.where(a * b > 0., 2. * a * b / jnp.where(a * b > 0., a + b, 1.), 0.)
    return _hermite(t, values[i], values[j], tangent[i], tangent[j])


def _average(options, a, b):
    if "hue-geometric" in options:
        return jnp.sqrt(a * b)
    if "hue-arithmetic" in options:
        return jnp.minimum(.5 * (a + b), 2. * jnp.minimum(a, b))
    return geometry._harmonic(a, b)


def hue_segment(options, anchors, i, t):
    """Unwrapped destination degrees from the left primary."""
    j = (i + 1) % 6
    gaps = jnp.mod(60. + jnp.roll(anchors[:, 2], -1) - anchors[:, 2], 360.)
    rates = gaps / 60.
    split = .5 + .005 * anchors[:, 4]
    first, last = 2. * rates * split, 2. * rates * (1. - split)
    middle = _average(options, first, last)
    primary = _average(options, jnp.roll(rates, 1), rates)
    cubic = "hue-cubic" in options
    if cubic:
        primary = jnp.minimum(primary, 2. * jnp.minimum(jnp.roll(last, 1), first))
        middle = jnp.minimum(middle, 2. * jnp.minimum(first, last))
    upper = t >= .5
    x = jnp.where(upper, 2. * t - 1., 2. * t)
    slope_l = jnp.where(upper, middle[i], primary[i])
    slope_r = jnp.where(upper, primary[j], middle[i])
    rate = jnp.where(upper, last[i], first[i])
    y = (_hermite(x, 0., 1., slope_l / rate, slope_r / rate) if cubic
         else geometry._rational(x, rate, slope_l, slope_r))
    return gaps[i] * jnp.where(upper, split[i] + (1. - split[i]) * y, split[i] * y)


def _bell(options, t):
    if "bell-quadratic" in options:
        u = 2. * jnp.minimum(t, 1. - t)
        return jnp.where(u < .5, 2. * u * u, 1. - 2. * (1. - u)**2)
    bell = 16. * (t * (1. - t))**2
    if "bell-narrow" in options:
        return bell * bell
    if "bell-broad" in options:
        return bell * (2. - bell)
    return bell


def _radial(options, anchors, i, j, t):
    gains = 1. + .01 * anchors[:, 1]
    delta = anchors[i, 3] * _bell(options, t)
    if "density-cubic" in options:
        base = _periodic(gains, i, j, t)
    elif "density-linear" in options:
        base = gains[i] + t * (gains[j] - gains[i])
    elif "density-rational" in options:
        f = t**2 / (t**2 + (1. - t)**2)
        base = gains[i] + f * (gains[j] - gains[i])
    elif "density-smooth" in options:
        base = gains[i] + _smooth(t) * (gains[j] - gains[i])
    else:
        logs = jnp.log2(gains)
        log_base = logs[i] + (logs[j] - logs[i]) * t**2 * (3. - 2. * t)
        if "density-multiply" not in options:
            return jnp.exp2(log_base + delta)
        base = jnp.exp2(log_base)
    if "density-multiply" in options:
        return base * jnp.where(delta >= 0., 1. + delta, 1. / jnp.maximum(1. - delta, 1.))
    return base * jnp.exp2(delta)


def shape(options, anchors, i, t):
    """Return the unprotected radial gain and exposure in physical EV."""
    j = (i + 1) % 6
    stops = anchors[:, 0]
    if "exposure-cubic" in options:
        exposure = _periodic(stops, i, j, t)
    else:
        u = _smooth(t) if "exposure-smooth" in options else t
        exposure = stops[i] + u * (stops[j] - stops[i])
    return _radial(options, anchors, i, j, t), exposure * _multiplier(options)


def compensate(options, ja, before, after, *, inverse=False):
    """Restore the chosen brightness before applying the common Exposure gain."""
    if "compensation-none" in options:
        return jnp.concatenate((ja[..., None], after), axis=-1)
    if "compensation-quadratic" in options:
        num = ja**2 + .66 * jnp.sum(before**2, axis=-1)
        den = ja**2 + .66 * jnp.sum(after**2, axis=-1)
        factor = jnp.sqrt(jnp.where(den > 0., num / jnp.where(den > 0., den, 1.), 1.))
    elif "compensation-half" in options:
        c, d = stages._chroma(before), stages._chroma(after)
        mean = .5 * (c + d)
        target, source = (c, mean) if inverse else (mean, d)
        black = (ja == 0.) & (c == 0.)
        brightness = jnp.sqrt(jnp.where(black, 1., ja**2 + tone.HK * target))
        factor = tone.ray_gain(ja, tone.HK * source, brightness, black)
    else:
        return density.preserve(ja, before, after)
    return jnp.concatenate((ja[..., None], after), axis=-1) * factor[..., None]


def apply(options, theta, points):
    angles = jnp.asarray(_ANGLES)
    if not options:
        return control_toning.warp_opened(theta, points, angles=angles)
    controls = theta[full.WARP]
    anchors = controls[:-1].reshape(6, 5)
    a, b = points[..., 1], points[..., 2]
    chromatic = (a != 0.) | (b != 0.)
    h = jnp.rad2deg(jnp.arctan2(b, jnp.where(chromatic, a, 1.)))
    i, t = warp.sector_fraction(h, angles)
    gain, stops = shape(options, anchors, i, t)
    weight = control_protection.weight(points, controls[-1], "current")
    if "density-protect" in options:
        # Interpolate 1/g². This leaves a strictly increasing saturation
        # map even for g < exp(-2), where log gain times weight would fold.
        gain = 1. / jnp.sqrt(1. - weight + weight / gain**2)
    angle = jnp.deg2rad(anchors[i, 2] + (hue_segment(options, anchors, i, t) - 60. * t))
    x, y = gain * jnp.cos(angle), gain * jnp.sin(angle)
    ab = jnp.stack((x * a - y * b, y * a + x * b), axis=-1)
    edited = compensate(options, points[..., 0], points[..., 1:], ab)
    return edited * jnp.exp2(stops * weight)[..., None]
