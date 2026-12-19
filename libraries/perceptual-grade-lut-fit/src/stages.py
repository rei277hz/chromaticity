"""Adaptance and Appearance stages."""
import jax
import jax.numpy as jnp
import numpy as np

from color_tools.color_core import chroma_slope
from color_tools.perceptual_grade_reference.dctl_stages import (
    AdaptanceSettings, AdaptanceStage, AppearanceSettings, AppearanceStage,
    ToneStage, ToneStageSettings,
)

from . import ap1_guard, chart


SHOULDER_NAMES = tuple(chroma_slope.LIMITS)
NAMES = (
    *(f"adaptance_{level}_{axis}" for level in ("shadows", "midtones", "white", "highlights")
      for axis in ("a", "b")),
    "adaptance_half_influence_saturation",
    "saturation_contrast", "saturation_pivot",
    "shadow_chroma", "highlight_chroma", "tone_crossover", "tone_crossover_width",
    *SHOULDER_NAMES,
)
FIXED_SETTINGS = {"saturation_gain": 1.}
DEFAULTS = np.array([*([0.] * 8), .25, 1., .5, 0., 0., .45, 1.,
                     *(getattr(AppearanceSettings, name) for name in SHOULDER_NAMES)])
LOWER = np.array([*([-100.] * 8), .05, .1, .01, -4., -4., .1, .25,
                  *(lo for lo, _ in chroma_slope.LIMITS.values())])
UPPER = np.array([*([100.] * 8), 1., 4., .99, 4., 4., 1.4, 2.,
                  *(hi for _, hi in chroma_slope.LIMITS.values())])
OUTPUT_NAMES = (
    "output_cyan_threshold", "output_magenta_threshold", "output_yellow_threshold",
    "output_cyan_limit", "output_magenta_limit", "output_yellow_limit", "output_roll_off",
)
OUTPUT_DEFAULTS = np.array([.8, .8, .8, 1., 1., 1., 1.2])
OUTPUT_LOWER = np.array([0., 0., 0., 1., 1., 1., .5])
OUTPUT_UPPER = np.array([1., 1., 1., 2., 2., 2., 4.])
_ADAPTANCE = slice(0, 9)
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
    values = values.at[_SLOPE].multiply(bound)
    # Keep at least one slider step between transitions, including at the box faces.
    floor = values[-2] + 1.
    return values.at[-1].set(floor + z[-1] * (UPPER[-1] - floor))


def to_unit(theta):
    """Encode native controls after checking their slider ranges."""
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (len(NAMES),) or not np.isfinite(theta).all()
            or np.any(theta < LOWER) or np.any(theta > UPPER)):
        raise ValueError(f"Expected {len(NAMES)} in-range Adaptance and Appearance sliders")
    bound = chroma_slope.slope_limit(theta[_KNEE])
    if abs(theta[_SLOPE]) > bound + 1.e-12:
        raise ValueError("Compression Slope exceeds the limit for this Saturation Knee")
    lower = LOWER.copy()
    lower[-1] = theta[-2] + 1.
    if theta[-1] < lower[-1]:
        raise ValueError("Slope transitions need at least one unit of separation")
    unit = np.divide(theta - lower, UPPER - lower, out=np.zeros_like(theta), where=UPPER > lower)
    unit[_SLOPE] = .5 * (1. + np.clip(theta[_SLOPE] / bound, -1., 1.))
    return unit


def _denominator(x):
    return jnp.where(x > 0., x, 1.)


def _chroma(ab):
    square = jnp.sum(ab * ab, axis=-1)
    return jnp.where(square > 0., jnp.sqrt(_denominator(square)), 0.)


def _adapt(height, ab, settings):
    anchors = jnp.asarray(_ANCHORS)
    fraction = jnp.clip((height[..., None] - anchors[:-1]) / jnp.diff(anchors), 0., 1.)
    targets = jnp.concatenate((jnp.zeros((1, 2)), settings[:8].reshape(4, 2)))
    target = fraction @ jnp.diff(targets, axis=0)
    reach = settings[8] * height
    # Translation at a zero tint still has a derivative for each target slider.
    # The product's zero-tint fast path would suppress it during fitting.
    target_sq = jnp.sum(target * target, axis=-1)
    middle = ab + .5 * target
    denominator = reach**2 + target_sq + jnp.sum(middle * middle, axis=-1)
    weight = (reach**2 + 1.25 * target_sq) / _denominator(denominator)
    return ab + target * weight[..., None]


def _appearance(height, ab, settings):
    contrast, pivot, shadows, highlights, crossover, width = settings
    chroma = _chroma(ab)
    pivot_radius = height * _decode_saturation(pivot)
    ratio = jnp.minimum(chroma, pivot_radius) / _denominator(jnp.maximum(chroma, pivot_radius))
    blend = contrast * (1. - ratio) + ratio
    multiplier = jnp.where(chroma < pivot_radius, 1. / blend, blend)

    offset = (height / (100. * crossover) - 1.) / width
    t = jnp.minimum(jnp.abs(offset), 1.)
    amount = jnp.where(offset < 0., shadows, highlights) * t * t * (3. - 2. * t)
    radius = chroma * multiplier
    tonal_weight = radius / _denominator(radius + (35. / 675.) * height)
    multiplier *= jnp.exp2(amount * tonal_weight)
    return ab * multiplier[..., None]


def _shoulder(ja, ab, controls):
    strength, position, slope, shadow, highlight = controls
    white = chroma_slope.WHITE_J
    knee = _decode_saturation(position)
    height, chroma = jnp.abs(ja), _chroma(ab)
    active = chroma > knee * height
    interior = active & (height > 0.) & (height < white)
    # Keep all inactive branches finite for reverse-mode differentiation.
    level = jnp.where(interior, height, shadow)
    span = white - highlight
    axis = jnp.where(level < shadow, 2. * shadow - shadow**2 / level,
                     jnp.where(level > highlight, white - 2. * span + span**2 / (white - level), level))

    # Intersect Y(L) - slope*C with C = knee*L using the stable quadratic root.
    offset = axis - slope * chroma
    rate = slope * knee
    low = offset < (1. - rate) * shadow
    high = offset > (1. - rate) * highlight
    width = jnp.where(high, span, shadow)
    p = jnp.where(high, (1. - rate) * white - offset, offset)
    b = 2. - jnp.where(low | high, p, 0.) / width
    distance = (2. * width / b) / (1. + jnp.sqrt(1. - 4. * rate / b / b))
    intersection = jnp.where(low, distance, jnp.where(high, white - distance, offset / (1. - rate)))
    start = knee * jnp.where(interior, intersection, height)

    # Express the change directly to retain the one-sided derivative at strength zero.
    excess = jnp.where(active, chroma - start, 0.)
    weight = strength * (excess / 100.)
    removed = excess * (weight / (1. + weight))
    shifted = axis - slope * removed
    mapped = jnp.where(shifted < shadow, shadow**2 / (shadow + jnp.maximum(shadow - shifted, 0.)),
                       jnp.where(shifted > highlight,
                                 white - span**2 / (span + jnp.maximum(shifted - highlight, 0.)), shifted))
    # Undo reciprocal-tail roundoff at reset without suppressing the derivative.
    mapped += jax.lax.stop_gradient(jnp.where(slope * removed == 0., level - mapped, 0.))
    output_ja = jnp.where(interior, jnp.sign(ja) * mapped, ja)
    # (start + excess / (1 + weight)) / chroma, stable even for very large excess.
    gain = (1. + weight * (start / _denominator(chroma))) / (1. + weight)
    return jnp.concatenate((output_ja[..., None], ab * gain[..., None]), axis=-1)


def apply(open_chart, theta):
    """Apply Adaptance and Appearance to post-Tone chart rows."""
    points = jnp.asarray(open_chart, dtype=jnp.float64)
    theta = jnp.asarray(theta, dtype=jnp.float64)
    height = jnp.abs(points[..., 0])
    adapted = _adapt(height, points[..., 1:], theta[_ADAPTANCE])
    shaped = _appearance(height, adapted, theta[_ADAPTANCE.stop:_SHOULDER])
    return _shoulder(points[..., 0], shaped, theta[_SHOULDER:])


def reference_apply(open_chart, theta):
    """Independent replay using the reference model's prepared stage classes."""
    theta = np.asarray(theta, dtype=np.float64)
    adapted = AdaptanceStage(AdaptanceSettings(theta[:8].reshape(4, 2), theta[8]), _TONE)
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
