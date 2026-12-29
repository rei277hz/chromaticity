"""B02 saturation by plotted H–K lightness, with a closed-form inverse."""
import math
from typing import NamedTuple

import jax.numpy as jnp

from . import alt_saturation, b02_tone, control_appearance, control_toning, stages, tone


LIMIT = .9
_SCALE = stages.chroma_slope.SATURATION_AXIS_SCALE
_OFFSET = .5 * (math.hypot(1., .15) - 1.)
_KNEE = .075 - _OFFSET


def _axis(peak):
    def shoulder(t):
        return .5 * (t - 1. + jnp.hypot(t - 1., .15)) - _OFFSET

    def derivative(t):
        return .5 * (1. + (t - 1.) / jnp.hypot(t - 1., .15))

    p = peak / 100.
    m = (1. - .8 * p) / (shoulder(p) - p * _KNEE)
    left = .8 - m * _KNEE
    # The derivative is monotone. Near a peak of 100 J the fixed 80% White
    # constraint would fold the axis. Blend toward the secant just enough to
    # retain 1% of the mean slope, with both endpoints unchanged.
    minimum = left + jnp.minimum(m * derivative(0.), m * derivative(p))
    fraction = .99 / jnp.maximum(.99, 1. - p * minimum)
    return p, fraction, left, m, shoulder


def position(h, peak):
    """Blender's normalized lightness axis, with monotone continuation for extreme peaks."""
    p, fraction, left, m, shoulder = _axis(peak)
    t = h / 100.
    return t / p + fraction * (left * t + m * shoulder(t) - t / p)


def height(v, peak):
    """Inverse plot coordinate on [0, 1]. Use the increasing quadratic root."""
    p, fraction, left, m, _ = _axis(peak)
    a, b = (1. - fraction) / p + fraction * left, fraction * m
    # x = shoulder(t) + offset, t = 1 + x - d/x
    d = .075**2
    w = jnp.asarray(v) - a + b * _OFFSET
    root = jnp.sqrt(w**2 + 4. * (a + b) * a * d)
    x = jnp.where(w < 0., 2. * a * d / jnp.where(w < 0., root - w, 1.),
                  (w + root) / jnp.where(w < 0., 1., 2. * (a + b)))
    return jnp.clip(100. * (1. + x - d / x), 0., peak)


class _Smooth(NamedTuple):
    """JAX retains this static ramp choice through prepared-stage calls."""
    target: object
    levels: object
    bands: object


def prepare(theta, prepared, family, color, *, levels=None):
    source, target, slope = b02_tone.landmarks(prepared, family)
    k = theta[control_appearance.FOLLOW]
    if color in (1, 2):
        indices = jnp.array([1, 2, 4])
        x, y = source[indices], target[indices]
        if color == 1:
            squared = (x * slope[indices] / y)**2
            bands = k * (squared - 1.) / (squared + 1.)
        else:
            bands = k * (y - x) / (y + x)
    elif color == 3:
        bands = jnp.array([0., k, 0.])
    elif color == 4:
        bands = jnp.array([-k, 0., k])
    elif color in (5, 7):
        bands = jnp.array([k, 0., theta[-2]])
    elif color in (6, 8):
        bands = jnp.array([k, theta[-2], theta[-1]])
    elif color == 0:
        bands = jnp.zeros(3)
    else:
        raise ValueError("Unknown B02 color law")
    axis = position(target, target[-1]) if levels is None else jnp.asarray(levels)
    if color in (7, 8):
        return _Smooth(target, axis, bands)
    return target, axis, bands


def _ramp(a, b, c, v):
    # The only curvature change is at b, a nominal anchor. Use the same
    # computed v and knot coordinates at both ends for exact flat extensions.
    left = jnp.maximum(v - a, 0.)**2 / ((b - a) * (c - a))
    right = jnp.maximum(c - v, 0.)**2 / ((c - b) * (c - a))
    return jnp.where(v < b, left, 1. - right)


def _smooth_ramp(a, b, c, v, geometry=0):
    # Integrating smoothstep gives zero curvature at endpoints and bend.
    # Both halves reach the same derivative 2/(c-a) at b.
    def area(t):
        t = jnp.maximum(t, 0.)
        if geometry == 8:
            return t**4 * (5. + t * (-6. + 2. * t))
        if geometry == 9:
            return t**3 * (10. / 3. + t * (-5. + t * (4. - 4. / 3. * t)))
        return t**3 * (2. - t)

    left = (b - a) * area((v - a) / (b - a))
    right = (c - b) * area((c - v) / (c - b))
    return jnp.where(v < b, left / (c - a), 1. - right / (c - a))


def amount(h, prepared, *, geometry=0):
    target, levels, bands = prepared
    v = position(jnp.clip(h, 0., target[-1]), target[-1])
    if isinstance(prepared, _Smooth):
        lower = _smooth_ramp(*levels[:3], v, geometry)
        upper = _smooth_ramp(*levels[-3:], v, geometry)
    else:
        lower = _ramp(*levels[:3], v)
        upper = _ramp(*levels[2:], v)
    return bands[0] + lower * (bands[1] - bands[0]) + upper * (bands[2] - bands[1])


def saturation(points):
    c = stages._chroma(points[..., 1:])
    norm2 = c**2 + (_SCALE * points[..., 0])**2
    return c / jnp.sqrt(stages._denominator(norm2))


def _appearance(theta, knots, points, inverse):
    return alt_saturation.radial(("sat-gain-contrast",), theta, points, inverse=inverse, pivot=knots[4][1])


def guides(theta, knots, h, prepared, *, geometry=0, skew=None):
    """Actual isolated quarter, pivot and three-quarter guides before Compression."""
    q = jnp.array([.25, .5, .75])
    rows = jnp.stack((jnp.ones_like(q), stages._decode_saturation(q), jnp.zeros_like(q)), axis=1)
    u = saturation(_appearance(theta, knots, rows, False))[:, None]
    d = amount(h, prepared, geometry=geometry)
    if skew is not None:
        d = d / _weight(u, skew)
    return u + d * u * (1. - u)


def _weight(u, skew):
    return 1. + jnp.maximum(-skew, 0.) + skew * u


def gain(u, d, inverse, *, skew=None):
    # D(u) = u + d u (1-u). Its derivative is at least 1 - |d|.
    # Factor 1-D(u)=(1-u)(1-du) to avoid dividing by zero at either rim.
    if skew is not None:
        if inverse:
            # Solve (k-d)u² + (a+d-kv)u - av = 0. The positive
            # derivative picks the root, even at k=d and either rim.
            v = u
            a = 1. + jnp.maximum(-skew, 0.)
            b = a + d - skew * v
            root = jnp.sqrt(b**2 + 4. * (skew - d) * a * v)
            u = jnp.where(b >= 0., 2. * a * v / jnp.where(b >= 0., b + root, 1.),
                          (root - b) / (2. * jnp.where(b < 0., skew - d, 1.)))
        d = d / _weight(u, skew)
    if inverse and skew is None:
        v = u
        u = 2. * v / (1. + d + jnp.sqrt((1. + d)**2 - 4. * d * v))
    elif not inverse:
        v = u + d * u * (1. - u)
    scale = (1. + d * (1. - u)) * jnp.sqrt((1. + u) / ((1. - d * u) * (1. + v)))
    return 1. / scale if inverse else scale


def apply(theta, points, knots, prepared, stage, *, inverse=False, geometry=0, skew=None):
    """Early conjugation uses only saturation ratios. Both stages preserve H–K and hue."""
    h = control_toning.brightness(points)
    adjusted = _appearance(theta, knots, points, False) if stage == "early" else points
    factor = gain(saturation(adjusted), amount(h, prepared, geometry=geometry), inverse, skew=skew)
    moved = jnp.concatenate((points[..., :1], adjusted[..., 1:] * factor[..., None]), axis=-1)
    if stage == "early":
        moved = _appearance(theta, knots, moved, True)
    ray = tone.ray_gain(points[..., 0], tone.HK * stages._chroma(moved[..., 1:]),
                        stages._denominator(h), h == 0.)
    return moved * ray[..., None]
