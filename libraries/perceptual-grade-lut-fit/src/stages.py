"""Adaptance, Appearance, and Slope Chroma Rational output."""
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_reference.dctl_stages import (
    AdaptanceSettings, AdaptanceStage, AppearanceSettings, AppearanceStage,
    ToneStage, ToneStageSettings,
)

from . import ap1_guard, chart, slopes


NAMES = (
    *(f"adaptance_{level}_{axis}" for level in ("shadows", "midtones", "white", "highlights")
      for axis in ("a", "b")),
    "adaptance_half_influence_saturation",
    "saturation_contrast", "saturation_pivot",
    "shadow_chroma", "highlight_chroma", "tone_crossover", "tone_crossover_width",
    "saturation_knee", "chroma_compression_strength", "slope", "slope_shadow_ja", "slope_highlight_ja",
    "gamut_softness",
)
FIXED_SETTINGS = {"saturation_gain": 1.}
DEFAULTS = np.array([*([0.] * 8), .25, 1., .5, 0., 0., .45, 1., .4, 2., 0., 10., 985., 0.])
LOWER = np.array([*([-100.] * 8), .05, .1, .01, -4., -4., .1, .25, 0., 0., -1., 1., 2., 0.])
UPPER = np.array([*([100.] * 8), 1., 4., .99, 4., 4., 1.4, 2., 2., 4., 1., 1093., 1094., .5])
_ADAPTANCE = slice(0, 9)
_APPEARANCE = slice(_ADAPTANCE.stop, NAMES.index("saturation_knee"))
OUTPUT = _APPEARANCE.stop

_TONE = ToneStage(ToneStageSettings(peak_nits=1000))
_ANCHORS = np.r_[0., 100. * _TONE.target[1:]]
_PICKER_SCALE = 34.09902169100728 / 75.


def slope_limit(knee):
    """Keep the knee intersection derivative at least 0.10 for either sign."""
    return .9 / jnp.maximum(.9, knee)


def slope_fraction(knee, slope):
    limit = .9 / max(.9, knee)
    if abs(slope) > limit + 1.e-12:
        raise ValueError("Slope magnitude times saturation knee exceeds 0.90")
    return np.clip(slope / limit, -1., 1.)


def from_unit(z):
    """Decode the unit box into native slider values."""
    z = jnp.asarray(z, dtype=jnp.float64)
    values = (1. - z) * LOWER + z * UPPER
    values = values.at[OUTPUT + 2].multiply(slope_limit(values[OUTPUT]))
    floor = values[-3] + 1.
    return values.at[-2].set(floor + z[-2] * (UPPER[-2] - floor))


def to_unit(theta):
    """Encode native controls after checking their slider ranges."""
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (len(NAMES),) or not np.isfinite(theta).all()
            or np.any(theta < LOWER) or np.any(theta > UPPER)):
        raise ValueError(f"Expected {len(NAMES)} in-range Adaptance, Appearance, and Output sliders")
    lower = LOWER.copy()
    lower[-2] = theta[-3] + 1.
    if theta[-2] < lower[-2]:
        raise ValueError("Unordered slope transitions")
    unit = np.divide(theta - lower, UPPER - lower, out=np.zeros_like(theta), where=UPPER > lower)
    unit[OUTPUT + 2] = .5 * (1. + slope_fraction(theta[OUTPUT], theta[OUTPUT + 2]))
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
    controls = theta[_APPEARANCE.start:_APPEARANCE.start + 6]
    shaped = _appearance(height, adapted, controls)
    return jnp.concatenate((points[..., :1], shaped), axis=-1)


def reference_apply(open_chart, theta):
    """Independent replay using the reference model's prepared stage classes."""
    theta = np.asarray(theta, dtype=np.float64)
    adapted = AdaptanceStage(AdaptanceSettings(theta[:8].reshape(4, 2), theta[8]), _TONE)
    controls = theta[_APPEARANCE.start:_APPEARANCE.start + 6]
    appearance_fields = dict(zip(NAMES[_APPEARANCE.start:_APPEARANCE.start + 6], controls, strict=True))
    appearance = AppearanceStage(AppearanceSettings(**appearance_fields))
    state = chart.reference_state(np.asarray(open_chart, dtype=np.float64))
    result = adapted.apply_state(state)
    result = appearance.apply_state(result)
    points = np.concatenate((result.ja[..., None], result.q[..., 1:]), axis=-1)
    return points


def output(physical, theta, *, limit_to_gamut=True):
    values = slopes.output(jnp.asarray(physical), theta[OUTPUT:-1])
    return ap1_guard.soft_map(values, theta[-1]) if limit_to_gamut else values


def reference_output(physical, theta, *, limit_to_gamut=True):
    to_unit(theta)
    values = slopes.reference_output(np.asarray(physical), theta[OUTPUT:-1])
    return ap1_guard.reference_soft_map(values, theta[-1]) if limit_to_gamut else values
