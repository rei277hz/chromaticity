"""Adaptance and Appearance stages."""
import jax
import jax.numpy as jnp
import numpy as np

from color_tools.color_core import chroma_slope
from .history.stages import (
    AdaptanceSettings, AdaptanceStage, AppearanceSettings, AppearanceStage,
    ToneStage, ToneStageSettings,
)

from . import ap1_guard, chart


SHOULDER_NAMES = tuple(chroma_slope.LIMITS)
NAMES = (
    *(f"adaptance_{level}_{axis}" for level in ("shadows", "midtones", "white", "highlights")
      for axis in ("a", "b")),
    "saturation_contrast", "saturation_pivot",
    "shadow_chroma", "highlight_chroma", "tone_crossover", "tone_crossover_width",
    *SHOULDER_NAMES,
)
FIXED_SETTINGS = {"saturation_gain": 1.}
DEFAULTS = np.array([*([0.] * 8), 1., .5, 0., 0., .45, 1.,
                     *(getattr(AppearanceSettings, name) for name in SHOULDER_NAMES)])
LOWER = np.array([*([-100.] * 8), .1, .01, -4., -4., .1, .25,
                  *(lo for lo, _ in chroma_slope.LIMITS.values())])
UPPER = np.array([*([100.] * 8), 4., .99, 4., 4., 1.4, 2.,
                  *(hi for _, hi in chroma_slope.LIMITS.values())])
OUTPUT_NAMES = (
    "output_cyan_threshold", "output_magenta_threshold", "output_yellow_threshold",
    "output_cyan_limit", "output_magenta_limit", "output_yellow_limit", "output_roll_off",
)
OUTPUT_DEFAULTS = np.array([.8, .8, .8, 1., 1., 1., 1.2])
OUTPUT_LOWER = np.array([0., 0., 0., 1., 1., 1., .5])
OUTPUT_UPPER = np.array([1., 1., 1., 2., 2., 2., 4.])
_ADAPTANCE = slice(0, 8)
_APPEARANCE = slice(_ADAPTANCE.stop, len(NAMES))

_TONE = ToneStage(ToneStageSettings(peak_nits=1000))
_ANCHORS = np.r_[0., 100. * _TONE.target[1:]]
_SHOULDER = NAMES.index("chroma_compression_strength")
_KNEE = NAMES.index("saturation_knee")
_SLOPE = NAMES.index("compression_slope")


def _decode_saturation(position):
    return chroma_slope.SATURATION_AXIS_SCALE * position / jnp.sqrt((1. - position) * (1. + position))


def from_unit(z):
    """Decode the unit box into native slider values."""
    z = jnp.asarray(z, dtype=jnp.float64)
    values = (1. - z) * LOWER + z * UPPER
    # Scale the signed slope by the admissible interval for this decoded knee.
    bound = .9 / jnp.maximum(.9, _decode_saturation(values[_KNEE]))
    return values.at[_SLOPE].multiply(bound)


def to_unit(theta):
    """Encode native controls after checking their slider ranges."""
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (len(NAMES),) or not np.isfinite(theta).all()
            or np.any(theta < LOWER) or np.any(theta > UPPER)):
        raise ValueError(f"Expected {len(NAMES)} in-range Adaptance and Appearance sliders")
    bound = chroma_slope.slope_limit(theta[_KNEE])
    if abs(theta[_SLOPE]) > bound + 1.e-12:
        raise ValueError("Compression Slope exceeds the limit for this Saturation Knee")
    unit = (theta - LOWER) / (UPPER - LOWER)
    unit[_SLOPE] = .5 * (1. + np.clip(theta[_SLOPE] / bound, -1., 1.))
    return unit


def _denominator(x):
    return jnp.where(x > 0., x, 1.)


def _chroma(ab):
    square = jnp.sum(ab * ab, axis=-1)
    return jnp.where(square > 0., jnp.sqrt(_denominator(square)), 0.)


def _adapt(height, ab, settings, *, anchors=_ANCHORS):
    anchors = jnp.asarray(anchors)
    fraction = jnp.clip((height[..., None] - anchors[:-1]) / jnp.diff(anchors), 0., 1.)
    targets = jnp.concatenate((jnp.zeros((1, 2)), settings.reshape(len(anchors) - 1, 2)))
    return ab + fraction @ jnp.diff(targets, axis=0)


def _contrast(height, ab, contrast, pivot):
    chroma = _chroma(ab)
    pivot_radius = height * _decode_saturation(pivot)
    ratio = jnp.minimum(chroma, pivot_radius) / _denominator(jnp.maximum(chroma, pivot_radius))
    blend = contrast * (1. - ratio) + ratio
    multiplier = jnp.where(chroma < pivot_radius, 1. / blend, blend)
    return chroma, multiplier


def _appearance(height, ab, settings):
    contrast, pivot, shadows, highlights, crossover, width = settings
    chroma, multiplier = _contrast(height, ab, contrast, pivot)

    offset = (height / (100. * crossover) - 1.) / width
    t = jnp.minimum(jnp.abs(offset), 1.)
    amount = jnp.where(offset < 0., shadows, highlights) * t * t * (3. - 2. * t)
    radius = chroma * multiplier
    tonal_weight = radius / _denominator(radius + (35. / 675.) * height)
    multiplier *= jnp.exp2(amount * tonal_weight)
    return ab * multiplier[..., None]


def _slope_axis(level, shadow, shape):
    if shape == 1.:
        return jnp.where(level < shadow, 2. * shadow - shadow**2 / level, level)
    return level - shape * jnp.maximum(shadow - level, 0.)**2 / level


def _slope_root(position, shadow, shape, rate=None):
    """Solve F(j) - rate*j = position. The second solve has zero rate."""
    if rate is None and shape == 1.:
        return jnp.where(position < shadow, shadow**2 / (shadow + jnp.maximum(shadow - position, 0.)), position)
    rate = 0. if rate is None else rate
    gain = 1. - rate
    transition = gain * shadow
    low = position < transition
    # Compiled comparisons can round differently at the join. Keep the
    # unused shadow root at the common endpoint so either branch gives
    # the same result there, even when the knee and transition coincide.
    p = jnp.where(low, position, transition)
    if shape == 1.:
        b = 2. - p / shadow
        distance = (2. * shadow / b) / (1. + jnp.sqrt(1. - 4. * rate / b / b))
    else:
        root = jnp.sqrt(p**2 + 4. * shape * shadow * (gain * shadow - p))
        distance = 2. * shape * shadow**2 / (2. * shape * shadow - p + root)
    return jnp.where(low, distance, position / gain)


def _shoulder(ja, ab, controls, *, retention=None, shadow=chroma_slope.SHADOW_J, shape=1., inverse=False,
              compression="rational"):
    strength, position, slope = controls
    knee = _decode_saturation(position)
    height, chroma = jnp.abs(ja), _chroma(ab)
    active = chroma > knee * height
    interior = active & (height > 0.)
    # Keep inactive branches finite without masking the derivative at slope zero.
    level = jnp.where(interior, height, shadow)
    axis = _slope_axis(level, shadow, shape)

    # Intersect F(j) - slope*C with C = knee*j using the stable shadow root.
    offset = axis - slope * chroma
    rate = slope * knee
    intersection = _slope_root(offset, shadow, shape, rate)
    join = jnp.where(interior, intersection, height)
    start = knee * join

    # Express the change directly to retain the one-sided derivative at strength zero.
    excess = jnp.where(active, chroma - start, 0.)
    if compression == "algebraic":
        # The fit coordinate is q², so the gradient at q² = 0 is finite and
        # nonzero. Rationalize sqrt(1 ± u) - 1 to avoid cancellation at reset.
        u = strength * (excess / 100.)**2
        if inverse:
            u = jnp.where(u < 1., -u, jnp.nan)
        weight = u / (1. + jnp.sqrt(1. + u))
    elif compression == "scaled":
        # The knee intersection is invariant along the compression path.
        weight = strength * (excess / (50. + .5 * join))
    elif compression == "rational":
        weight = strength * (excess / 100.)
    else:
        raise ValueError("Unknown chroma compression curve")
    if inverse:
        if retention is not None:
            raise ValueError("Inverse replay does not support retention")
        if compression != "algebraic":
            # A compressed excess at or beyond the asymptote has no preimage.
            weight = jnp.where(weight < 1., -weight, jnp.nan)
    removed = excess * (weight / (1. + weight))
    if retention is not None:
        # The experimental shoulder retains this fraction of the original excess.
        removed *= 1. - retention
    shifted = axis - slope * removed
    mapped = _slope_root(shifted, shadow, shape)
    # Undo reciprocal-tail roundoff at reset without suppressing the derivative.
    mapped += jax.lax.stop_gradient(jnp.where(slope * removed == 0., level - mapped, 0.))
    output_ja = jnp.where(interior, jnp.sign(ja) * mapped, ja)
    # (start + excess / (1 + weight)) / chroma, stable even for very large excess.
    gain = (1. + weight * (start / _denominator(chroma))) / (1. + weight)
    if retention is not None:
        gain = retention + (1. - retention) * gain
    return jnp.concatenate((output_ja[..., None], ab * gain[..., None]), axis=-1)


def apply(open_chart, theta, *, retention=None):
    """Apply Adaptance and Appearance to post-Tone chart rows."""
    points = jnp.asarray(open_chart, dtype=jnp.float64)
    theta = jnp.asarray(theta, dtype=jnp.float64)
    height = jnp.abs(points[..., 0])
    adapted = _adapt(height, points[..., 1:], theta[_ADAPTANCE])
    shaped = _appearance(height, adapted, theta[_ADAPTANCE.stop:_SHOULDER])
    return _shoulder(points[..., 0], shaped, theta[_SHOULDER:], retention=retention)


def reference_apply(open_chart, theta):
    """Independent NumPy replay of the original study stages."""
    theta = np.asarray(theta, dtype=np.float64)
    adapted = AdaptanceStage(AdaptanceSettings(theta[_ADAPTANCE].reshape(4, 2)), _TONE)
    appearance_fields = dict(zip(NAMES[_APPEARANCE], theta[_APPEARANCE], strict=True))
    appearance = AppearanceStage(AppearanceSettings(**appearance_fields))
    state = chart.reference_state(np.asarray(open_chart, dtype=np.float64))
    result = adapted.apply_state(state)
    result = appearance.apply_state(result)
    points = np.concatenate((result.ja[..., None], result.q[..., 1:]), axis=-1)
    return points


def _validate_output(limit_to_gamut, gamut):
    if type(limit_to_gamut) is not bool or gamut not in ap1_guard.GAMUTS:
        raise ValueError("Expected a boolean limit_to_gamut and a known output gamut")


def output_from_unit(z):
    z = jnp.asarray(z, dtype=jnp.float64)
    return (1. - z) * OUTPUT_LOWER + z * OUTPUT_UPPER


def output_to_unit(theta):
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (len(OUTPUT_NAMES),) or not np.isfinite(theta).all()
            or np.any(theta < OUTPUT_LOWER) or np.any(theta > OUTPUT_UPPER)):
        raise ValueError("Expected seven in-range Output compression controls")
    return (theta - OUTPUT_LOWER) / (OUTPUT_UPPER - OUTPUT_LOWER)


def _output_parts(settings):
    values = jnp.asarray(settings, dtype=jnp.float64)
    if values.shape != (len(OUTPUT_NAMES),):
        raise ValueError("Expected seven native Output compression controls")
    return values[:3], values[3:6], values[6]


def output(physical, settings=OUTPUT_DEFAULTS, *, limit_to_gamut=True, gamut="ap1"):
    _validate_output(limit_to_gamut, gamut)
    values = jnp.asarray(physical, dtype=jnp.float64)
    if not limit_to_gamut:
        return ap1_guard.decode(values)
    thresholds, limits, roll_off = _output_parts(settings)
    return ap1_guard.apply(values, gamut, thresholds, limits, roll_off)


def reference_output(physical, settings=OUTPUT_DEFAULTS, *, limit_to_gamut=True, gamut="ap1"):
    _validate_output(limit_to_gamut, gamut)
    values = np.asarray(physical, dtype=np.float64)
    if not limit_to_gamut:
        return ap1_guard.reference_decode(values)
    settings = np.asarray(settings, dtype=np.float64)
    if (settings.shape != (len(OUTPUT_NAMES),) or not np.isfinite(settings).all()
            or np.any(settings < OUTPUT_LOWER) or np.any(settings > OUTPUT_UPPER)):
        raise ValueError("Expected seven in-range Output compression controls")
    return ap1_guard.reference_apply(values, gamut, settings[:3], settings[3:6], settings[6])
