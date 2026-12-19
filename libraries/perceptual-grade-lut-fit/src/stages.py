"""Adaptance and Appearance stages."""
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_reference.dctl_stages import (
    AdaptanceSettings, AdaptanceStage, AppearanceSettings, AppearanceStage,
    ToneStage, ToneStageSettings,
)

from . import ap1_guard, chart


NAMES = (
    *(f"adaptance_{level}_{axis}" for level in ("shadows", "midtones", "white", "highlights")
      for axis in ("a", "b")),
    "adaptance_half_influence_saturation",
    "saturation_contrast", "saturation_pivot",
    "shadow_chroma", "highlight_chroma", "tone_crossover", "tone_crossover_width",
)
FIXED_SETTINGS = {"saturation_gain": 1.}
DEFAULTS = np.array([*([0.] * 8), .25, 1., .5, 0., 0., .45, 1.])
LOWER = np.array([*([-100.] * 8), .05, .1, .01, -4., -4., .1, .25])
UPPER = np.array([*([100.] * 8), 1., 4., .99, 4., 4., 1.4, 2.])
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
_PICKER_SCALE = 34.09902169100728 / 75.


def from_unit(z):
    """Decode the unit box into native slider values."""
    z = jnp.asarray(z, dtype=jnp.float64)
    return (1. - z) * LOWER + z * UPPER


def to_unit(theta):
    """Encode native controls after checking their slider ranges."""
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (len(NAMES),) or not np.isfinite(theta).all()
            or np.any(theta < LOWER) or np.any(theta > UPPER)):
        raise ValueError(f"Expected {len(NAMES)} in-range Adaptance and Appearance sliders")
    return np.divide(theta - LOWER, UPPER - LOWER)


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
    pivot_radius = height * _PICKER_SCALE * pivot / jnp.sqrt((1. - pivot) * (1. + pivot))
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


def apply(open_chart, theta):
    """Apply Adaptance and Appearance to post-Tone chart rows."""
    points = jnp.asarray(open_chart, dtype=jnp.float64)
    theta = jnp.asarray(theta, dtype=jnp.float64)
    height = jnp.abs(points[..., 0])
    adapted = _adapt(height, points[..., 1:], theta[_ADAPTANCE])
    shaped = _appearance(height, adapted, theta[_APPEARANCE])
    return jnp.concatenate((points[..., :1], shaped), axis=-1)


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
