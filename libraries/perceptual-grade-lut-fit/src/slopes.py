"""Differentiable forward paths for the three signed-slope Output DCTLs."""
import jax
import jax.numpy as jnp
import numpy as np

from . import ap1_guard, stages

WHITE = ap1_guard._WHITE_J


def _sat_height(height, chroma, radius, slope, soft_knee, shadow, highlight):
    interior = (height > 0.) & (height < WHITE)
    level = jnp.where(interior, height, shadow)

    def factor(value):
        saturation = value / level
        excess = jnp.maximum(saturation - soft_knee, 0.)
        softened = jnp.minimum(saturation, soft_knee) + excess / (1. + excess / (2.25 - soft_knee))
        return 1. - slope * softened

    span = WHITE - highlight
    lower, upper = jnp.log(shadow), jnp.log(highlight)
    position = jnp.where(level < shadow, lower + 1. - shadow / level,
                         jnp.where(level > highlight, upper + span / highlight
                                   * (level - highlight) / (WHITE - level), jnp.log(level)))
    position += jnp.log(factor(chroma) / factor(radius))
    below = jnp.maximum(lower - position, 0.)
    above = jnp.maximum(position - upper, 0.)
    mapped = jnp.where(position < lower, shadow / (1. + below),
                       jnp.where(position > upper, highlight + span * above / (span / highlight + above),
                                 jnp.exp(jnp.minimum(position, upper))))
    return jnp.where(interior, mapped, height)


def _axis(level, shadow, highlight):
    return jnp.where(level < shadow, 2. * shadow - shadow**2 / level,
                     jnp.where(level > highlight, highlight + (WHITE - highlight)
                               * (level - highlight) / (WHITE - level), level))


def _taper(distance):
    return distance / (1. + jnp.maximum(distance, 0.) / 100.)


@jax.custom_jvp
def _intersect(position, weight, shadow, highlight, offset, rate):
    """Solve Y(L) - weight V(offset + rate L) = position on its increasing branch."""
    low = position < shadow - weight * _taper(offset + rate * shadow)
    high = position > highlight - weight * _taper(offset + rate * highlight)
    span = WHITE - highlight
    neutral = jnp.where(position < shadow, shadow**2 / (shadow + jnp.maximum(shadow - position, 0.)),
                        jnp.where(position > highlight,
                                  WHITE - span**2 / (span + jnp.maximum(position - highlight, 0.)),
                                  position))
    tapered = offset + rate * neutral > 0.

    # Use distance from white in the upper branch so neither pole causes cancellation.
    base = jnp.where(high, offset + rate * WHITE, offset)
    delta = jnp.where(high, -rate, rate)
    scale = jnp.where(tapered, 1. + base / 100., 1.)
    change = jnp.where(tapered, delta / 100., 0.)
    intercept = jnp.where(low, -shadow**2, jnp.where(high, -span**2, -position))
    gradient = jnp.where(low, 2. * shadow - position,
                         jnp.where(high, position + WHITE - 2. * highlight, 1.))
    outer = low | high
    signed_weight = jnp.where(high, -weight, weight)
    quadratic = gradient * change - jnp.where(outer, signed_weight * delta, 0.)
    linear = gradient * scale + intercept * change - signed_weight * jnp.where(outer, base, delta)
    constant = intercept * scale - jnp.where(outer, 0., signed_weight * base)
    radical = jnp.sqrt(jnp.maximum(linear**2 - 4. * quadratic * constant, 0.))
    root = jnp.where(linear >= 0., -2. * constant / jnp.where(linear >= 0., linear + radical, 1.),
                     (radical - linear) / jnp.where(linear < 0., 2. * quadratic, 1.))
    return jnp.where(high, WHITE - root, root)


@_intersect.defjvp
def _intersection_derivative(primals, tangents):
    """Differentiate the path constraint, including at linear/quadratic transitions."""
    position, weight, shadow, highlight, offset, rate = primals
    d_position, d_weight, d_shadow, d_highlight, d_offset, d_rate = tangents
    level = _intersect(*primals)
    distance = offset + rate * level
    taper_grad = (1. + jnp.maximum(distance, 0.) / 100.) ** -2
    lower = jnp.maximum(shadow / level, 1.)
    upper = jnp.maximum((WHITE - highlight) / (WHITE - level), 1.)
    axis_grad = lower**2 + upper**2 - 1.
    motion = (d_position + d_weight * _taper(distance) + weight * taper_grad * (d_offset + level * d_rate)
              + 2. * ((lower - 1.) * d_shadow + (upper - 1.) * d_highlight))
    return level, motion / (axis_grad - weight * taper_grad * rate)


def output(physical, controls, curve, chroma_mode):
    slope, knee, amount, soft_knee, shadow, highlight = controls
    ja, opponents = physical[..., 0], physical[..., 1:]
    height, chroma = jnp.abs(ja), stages._chroma(opponents)
    active = chroma > height * knee
    if chroma_mode:
        interior = (height > 0.) & (height < WHITE)
        level = jnp.where(interior, height, shadow)
        weight = slope / (1. - slope * soft_knee)
        position = _axis(level, shadow, highlight) - weight * _taper(chroma - soft_knee * level)
        start = knee * jnp.where(interior, _intersect(position, weight, shadow, highlight,
                                                       0., knee - soft_knee), height)
        excess = jnp.maximum(chroma - start, 0.)
        radius = start + excess / (1. + amount * excess / 100.)
        mapped = _intersect(position, weight, shadow, highlight, radius, -soft_knee)
        mapped = jnp.where(interior, mapped, height)
    else:
        excess = jnp.maximum(chroma - height * knee, 0.)
        scaled = excess / stages._denominator(height)
        shoulder = (scaled / (1. + amount * scaled) if curve == "rational"
                    else stages._exponential_rolloff(scaled, amount))
        radius = jnp.where((height == 0.) & (amount == 0.), chroma, height * (knee + shoulder))
        mapped = _sat_height(height, chroma, radius, slope, soft_knee, shadow, highlight)
        radius *= jnp.where(height > 0., mapped / stages._denominator(height), 1.)
    gain = jnp.where(active, radius / stages._denominator(chroma), 1.)
    result = jnp.where(active, jnp.sign(ja) * mapped, ja)
    return jnp.concatenate((result[..., None], opponents * gain[..., None]), axis=-1)


def _reference_chroma(height, chroma, slope, knee, amount, soft_knee, shadow, highlight):
    """Vectorized NumPy solution in interval coordinates, independent of the JAX root."""
    weight = slope / (1. - slope * soft_knee)
    interior = (height > 0.) & (height < WHITE)
    level = np.where(interior, height, shadow)

    def axis(value):
        return np.where(value < shadow, shadow + shadow * (value - shadow) / value,
                        np.where(value > highlight, highlight + (WHITE - highlight)
                                 * (value - highlight) / (WHITE - value), value))

    def taper(value):
        return value / (1. + np.maximum(value, 0.) * .01)

    position = axis(level) - weight * taper(chroma - soft_knee * level)

    def solve(offset, rate):
        low = position < shadow - weight * taper(offset + rate * shadow)
        high = position > highlight - weight * taper(offset + rate * highlight)
        left = np.where(low, 0., np.where(high, highlight, shadow))
        right = np.where(low, shadow, np.where(high, WHITE, highlight))
        if rate < 0.:
            transition = offset / -rate
            crossing = (left < transition) & (transition < right)
            before = position < axis(np.where(crossing, transition, shadow))
            left = np.where(crossing & ~before, transition, left)
            right = np.where(crossing & before, transition, right)

        def residual(value):
            den = np.where(low, value, np.where(high, WHITE - value, 1.))
            num = np.where(low, (shadow - position) * den + shadow * (value - shadow),
                           np.where(high, (highlight - position) * den + (WHITE - highlight)
                                    * (value - highlight), value - position))
            distance = offset + rate * value
            return num * (1. + np.maximum(distance, 0.) / 100.) - weight * distance * den

        start = np.maximum(-residual(left), 0.)
        end = np.maximum(residual(right), 0.)
        middle = 4. * residual((left + right) / 2.) + start - end
        radical = np.hypot(middle, 2. * np.sqrt(start * end))
        fraction = np.where(middle >= 0., 2. * start / np.maximum(2. * start + radical + middle, 1.e-300),
                            1. - 2. * end / np.maximum(2. * end + radical - middle, 1.e-300))
        return left + fraction * (right - left)

    start = knee * np.where(interior, solve(0., knee - soft_knee), height)
    delta = np.maximum(chroma - start, 0.)
    radius = start + delta / (1. + amount * delta / 100.)
    return np.where(interior, solve(radius, -soft_knee), height), radius


def reference_output(physical, controls, curve, chroma_mode):
    slope, knee, amount, soft_knee, shadow, highlight = controls
    ja, opponents = physical[..., 0], physical[..., 1:]
    height = np.abs(ja)
    chroma = np.hypot(*np.moveaxis(opponents, -1, 0))
    active = chroma > height * knee
    if not amount or not np.any(active):
        return physical
    if chroma_mode:
        mapped, radius = _reference_chroma(height, chroma, *controls)
    else:
        level = np.where(height > 0., height, 1.)
        source = chroma / level
        delta = np.maximum(source - knee, 0.)
        target = knee + (delta / (1. + amount * delta) if curve == "rational"
                         else -np.expm1(-amount * delta) / amount)
        mapped = height.copy()
        middle = (height > 0.) & (height < WHITE) & active
        values = height[middle]
        span = WHITE - highlight
        position = np.log(values)
        low, high = values < shadow, values > highlight
        position[low] = np.log(shadow) + 1. - shadow / values[low]
        position[high] = np.log(highlight) + span / highlight * (values[high] - highlight) / (WHITE - values[high])
        for saturation, sign in ((source[middle], 1.), (target[middle], -1.)):
            excess = np.maximum(saturation - soft_knee, 0.)
            softened = np.minimum(saturation, soft_knee) + excess / (1. + excess / (2.25 - soft_knee))
            position += sign * np.log1p(-slope * softened)
        low, high = position < np.log(shadow), position > np.log(highlight)
        restored = np.exp(np.minimum(position, np.log(highlight)))
        restored[low] = shadow / (1. + np.log(shadow) - position[low])
        delta = position[high] - np.log(highlight)
        restored[high] = highlight + span * delta / (span / highlight + delta)
        mapped[middle] = restored
        radius = target * mapped
    gain = np.divide(radius, chroma, out=np.ones_like(chroma), where=active)
    return np.concatenate((np.where(active, np.copysign(mapped, ja), ja)[..., None],
                           opponents * gain[..., None]), axis=-1)
