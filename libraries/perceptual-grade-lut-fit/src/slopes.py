"""Rational compression in absolute chroma, with fixed or hue-dependent slope."""
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from color_tools.color_core.output_focus import HUE_STEPS, cusp_table, direct_focus_j, focus_j, focus_slope
from . import ap1_guard, chart


WHITE = ap1_guard._WHITE_J


@lru_cache(maxsize=3)
def cusps(gamut):
    return cusp_table(chart.FL, chart.AW, ap1_guard.boundary_matrix(gamut))


def _focus(hue, handles, gamut, direct):
    position = (hue - 30.) / 60.
    i = jnp.floor(position).astype(int)
    t = position - i
    left = handles[i % 6]
    value = left + t * t * (3. - 2. * t) * (handles[(i + 1) % 6] - left)
    if direct:
        return value, WHITE - value
    u = value / 100.
    knots, heights = map(jnp.asarray, cusps(gamut))
    i = jnp.minimum(jnp.floor(hue * (HUE_STEPS / 360.)).astype(int), HUE_STEPS - 1)
    i = i + jnp.where(hue < knots[i], -1, jnp.where(hue > knots[i + 1], 1, 0))
    t = (hue - knots[i]) / (knots[i + 1] - knots[i])
    base = heights[i] + t * (heights[i + 1] - heights[i])
    left, right = (1. + u) * base, (1. - u) * (WHITE - base)
    return WHITE * (left / (left + right)), WHITE * (right / (left + right))


def _focus_slope(axis, chroma, focus, gap, maximum, distance, shadow, highlight):
    # Y(F) = p/q with q zero at either endpoint. The signed numerator
    # preserves the derivative at focus and the endpoint slopes are exact.
    span = WHITE - highlight
    q = jnp.minimum(1., jnp.minimum(focus / shadow, gap / span))
    p = jnp.where(focus < shadow, 2. * focus - shadow,
                  jnp.where(focus > highlight, (highlight - span) * q + span, focus))
    x = q * axis - p
    w, a = q * (54. * distance), q * maximum * chroma
    scale = jnp.maximum(jnp.abs(x), w + a)
    x, w, a = x / scale, w / scale, a / scale
    b = jnp.abs(x) + w
    return maximum * (2. * x / (b + a + jnp.sqrt((b - a)**2 + 4. * w * a)))


def _intersect(position, rate, shadow, highlight):
    """Solve Y(L) - rate L = position with distance-to-white in the upper tail."""
    low = position < (1. - rate) * shadow
    high = position > (1. - rate) * highlight
    width = jnp.where(high, WHITE - highlight, shadow)
    p = jnp.where(high, (1. - rate) * WHITE - position, position)
    b = 2. * width - jnp.where(low | high, p, 0.)
    d = 2. * width**2 / (b + jnp.sqrt(b**2 - 4. * rate * width**2))
    return jnp.where(low, d, jnp.where(high, WHITE - d, position / (1. - rate)))


def output(physical, controls, *, focus=False, direct=False, gamut="ap1"):
    knee, amount, parameter = controls[:3]
    ja, ab = physical[..., 0], physical[..., 1:]
    height = jnp.abs(ja)
    square = jnp.sum(ab * ab, axis=-1)
    chroma = jnp.where(square > 0., jnp.sqrt(jnp.where(square > 0., square, 1.)), 0.)
    active = chroma > knee * height
    shadow, highlight = controls[3:5]
    interior = (height > 0.) & (height < WHITE)
    level = jnp.where(interior, height, shadow)
    axis = jnp.where(level < shadow, 2. * shadow - shadow**2 / level,
                     jnp.where(level > highlight, WHITE - 2. * (WHITE - highlight)
                               + (WHITE - highlight)**2 / (WHITE - level), level))
    slope = parameter
    if focus or direct:
        hue = jnp.degrees(jnp.arctan2(ab[..., 1], jnp.where(square > 0., ab[..., 0], 1.))) % 360.
        f, gap = _focus(hue, controls[6:], gamut, direct)
        slope = _focus_slope(axis, chroma, f, gap, parameter, controls[5], shadow, highlight)
    position = axis - slope * chroma
    start = knee * jnp.where(interior, _intersect(position, slope * knee, shadow, highlight), height)
    excess = jnp.where(active, chroma - start, 0.)
    removed = excess * (amount * excess / (100. + amount * excess))
    mapped = jnp.where(interior, _intersect(axis - slope * removed, 0., shadow, highlight), height)
    gain = 1. - removed / jnp.where(chroma > 0., chroma, 1.)
    result = jnp.where(active, jnp.sign(ja) * mapped, ja)
    return jnp.concatenate((result[..., None], ab * gain[..., None]), axis=-1)


def _reference_fixed(height, chroma, knee, amount, slope, shadow, highlight):
    """Solve the knee intersection with endpoint residuals on each interval."""
    interior = (height > 0.) & (height < WHITE)
    level = np.where(interior, height, shadow)
    span = WHITE - highlight
    axis = np.where(level < shadow, shadow + shadow * (level - shadow) / level,
                    np.where(level > highlight, highlight + span * (level - highlight) / (WHITE - level),
                             level))
    position = axis - slope * chroma
    rate = slope * knee
    low = position < shadow * (1. - rate)
    high = position > highlight * (1. - rate)
    left = np.where(low, 0., np.where(high, highlight, shadow))
    right = np.where(low, shadow, np.where(high, WHITE, highlight))

    def residual(value):
        q = position + rate * value
        return np.where(low, (shadow - q) * value + shadow * (value - shadow),
                        np.where(high, (highlight - q) * (WHITE - value) + span * (value - highlight),
                                 value - q))

    start = np.maximum(-residual(left), 0.)
    end = np.maximum(residual(right), 0.)
    middle = 4. * residual((left + right) / 2.) + start - end
    radical = np.hypot(middle, 2. * np.sqrt(start * end))
    fraction = np.where(middle >= 0., 2. * start / np.maximum(2. * start + radical + middle, 1.e-300),
                        1. - 2. * end / np.maximum(2. * end + radical - middle, 1.e-300))
    c0 = knee * np.where(interior, left + fraction * (right - left), height)
    delta = np.maximum(chroma - c0, 0.)
    radius = c0 + delta / (1. + amount * delta / 100.)
    p = position + slope * radius
    mapped = np.where(p < shadow, shadow**2 / (shadow + np.maximum(shadow - p, 0.)),
                      np.where(p > highlight, WHITE - span**2 / (span + np.maximum(p - highlight, 0.)), p))
    return np.where(interior, mapped, height), radius


def reference_output(physical, controls, *, focus=False, direct=False, gamut="ap1"):
    knee, amount, parameter = controls[:3]
    ja, ab = physical[..., 0], physical[..., 1:]
    height = np.abs(ja)
    chroma = np.hypot(ab[..., 0], ab[..., 1])
    active = chroma > height * knee
    if not amount or not np.any(active):
        return physical
    shadow, highlight = controls[3:5]
    slope = parameter
    if focus or direct:
        hue = np.degrees(np.arctan2(ab[..., 1], ab[..., 0]))
        f = direct_focus_j(hue, controls[6:]) if direct else focus_j(cusps(gamut), hue, controls[6:], WHITE)
        slope = focus_slope(height, chroma, f, parameter, controls[5], shadow, highlight, WHITE)
    mapped, radius = _reference_fixed(height, chroma, knee, amount, slope, shadow, highlight)
    gain = np.divide(radius, chroma, out=np.ones_like(chroma), where=active)
    return np.concatenate((np.where(active, np.copysign(mapped, ja), ja)[..., None],
                           ab * gain[..., None]), axis=-1)
