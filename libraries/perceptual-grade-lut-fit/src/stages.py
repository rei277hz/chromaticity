"""Adaptance, Appearance, saturation compression, and output density."""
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
    "subtractive_density", "saturation_knee", "saturation_compression_strength", "gamut_softness",
)
FIXED_SETTINGS = {"saturation_gain": 1.}
DEFAULTS = np.array([*([0.] * 8), .25, 1., .5, 0., 0., .45, 1., 0., .4, 2., 0.])
LOWER = np.array([*([-100.] * 8), .05, .1, .01, -4., -4., .1, .25, -.3, 0., 0., 0.])
UPPER = np.array([*([100.] * 8), 1., 4., .99, 4., 4., 1.4, 2., .3, 2., 4., .5])
_ADAPTANCE = slice(0, 9)
_APPEARANCE = slice(_ADAPTANCE.stop, len(NAMES) - 4)
_OUTPUT = slice(_APPEARANCE.stop, None)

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
        raise ValueError(f"Expected {len(NAMES)} in-range Adaptance, Appearance, and Output sliders")
    return (theta - LOWER) / (UPPER - LOWER)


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


def _exponential_rolloff(excess, amount):
    """Return the exponential excess response with a stable zero-amount limit."""
    x = amount * excess
    small_x = jnp.minimum(x, 1.e-3)
    small_x2 = small_x * small_x
    series = 1. - .5 * small_x + small_x2 / 6. - small_x2 * small_x / 24. + small_x2 * small_x2 / 120.
    denominator = jnp.where(x > 1.e-3, x, 1.)
    ratio = jnp.where(x > 1.e-3, -jnp.expm1(-x) / denominator, series)
    return excess * ratio


def output(physical, theta, saturation_curve="rational", *, limit_to_gamut=True):
    """Apply saturation compression, shoulder density, and optional gamut mapping."""
    if saturation_curve not in ("rational", "exponential"):
        raise ValueError(f"Unknown saturation curve {saturation_curve}")
    points = jnp.asarray(physical, dtype=jnp.float64)
    density, knee, amount, softness = jnp.asarray(theta, dtype=jnp.float64)[_OUTPUT]
    ja = points[..., 0]
    ab = points[..., 1:]
    chroma = _chroma(ab)

    height = jnp.abs(ja)
    start = height * knee
    excess = jnp.maximum(0., chroma - start)
    saturation_excess = excess / _denominator(height)
    if saturation_curve == "rational":
        compressed_excess = saturation_excess / (1. + amount * saturation_excess)
    else:
        compressed_excess = _exponential_rolloff(saturation_excess, amount)
    removed = saturation_excess - compressed_excess
    radius = jnp.maximum(start, chroma - height * removed)
    compressed = (chroma > start) & ((height > 0.) | (amount > 0.))
    shoulder_gain = jnp.where(compressed, radius / _denominator(chroma), 1.)
    shoulder_gain = jnp.where(compressed & (height == 0.), 0., shoulder_gain)
    shoulder_chroma = chroma * shoulder_gain
    # Density is driven only by the explicit saturation shoulder. This keeps
    # density inactive at compression strength zero and avoids a per-pixel
    # feedback solve through gamut mapping.
    weight = jnp.where(chroma > 0.,
                       jnp.clip(1. - shoulder_chroma / jnp.where(chroma > 0., chroma, 1.), 0., 1.),
                       0.)
    gain = jnp.power(10., -density * weight)
    output_chart = jnp.concatenate(((ja * gain)[..., None],
                                    ab * (shoulder_gain * gain)[..., None]), axis=-1)
    return (ap1_guard.soft_map(output_chart, softness, saturation_curve)
            if limit_to_gamut else output_chart)


def reference_apply(open_chart, theta):
    """Independent replay using the reference model's prepared stage classes."""
    theta = np.asarray(theta, dtype=np.float64)
    adapted = AdaptanceStage(AdaptanceSettings(theta[:8].reshape(4, 2), theta[8]), _TONE)
    controls = theta[_APPEARANCE.start:_APPEARANCE.start + 6]
    appearance_fields = dict(zip(NAMES[_APPEARANCE.start:_APPEARANCE.start + 6], controls, strict=True))
    appearance = AppearanceStage(AppearanceSettings(**appearance_fields))
    state = chart.reference_state(np.asarray(open_chart, dtype=np.float64))
    result = adapted.apply_state(state)
    points = np.concatenate((result.ja[..., None], result.q[..., 1:]), axis=-1)
    result = appearance.apply_state(result)
    points = np.concatenate((result.ja[..., None], result.q[..., 1:]), axis=-1)
    return points


def reference_output(physical, theta, saturation_curve="rational", *, limit_to_gamut=True):
    """Independent NumPy replay of output saturation and optional AP1 mapping."""
    if saturation_curve not in ("rational", "exponential"):
        raise ValueError(f"Unknown saturation curve {saturation_curve}")
    theta = np.asarray(theta, dtype=np.float64)
    to_unit(theta)
    points = np.asarray(physical, dtype=np.float64)
    density, knee, amount, softness = theta[_OUTPUT]
    ja = points[..., 0]
    ab = points[..., 1:]
    chroma = np.hypot(ab[..., 0], ab[..., 1])
    height = np.abs(ja)
    start = height * knee
    excess = np.maximum(chroma - start, 0.)
    saturation_excess = np.divide(excess, height, out=np.zeros_like(excess), where=height > 0.)
    if saturation_curve == "rational":
        compressed_excess = saturation_excess / (1. + amount * saturation_excess)
    else:
        x = amount * saturation_excess
        small_x = np.minimum(x, 1.e-3)
        small_x2 = small_x * small_x
        series = 1. - .5 * small_x + small_x2 / 6. - small_x2 * small_x / 24. + small_x2 * small_x2 / 120.
        denominator = np.where(x > 1.e-3, x, 1.)
        ratio = np.where(x > 1.e-3, -np.expm1(-x) / denominator, series)
        compressed_excess = saturation_excess * ratio
    removed = saturation_excess - compressed_excess
    radius = np.maximum(start, chroma - height * removed)
    compressed = (chroma > start) & ((height > 0.) | (amount > 0.))
    shoulder_gain = np.divide(radius, chroma, out=np.ones_like(chroma), where=chroma > 0.)
    shoulder_gain = np.where(compressed, shoulder_gain, 1.)
    shoulder_gain = np.where(compressed & (height == 0.), 0., shoulder_gain)
    shoulder_chroma = chroma * shoulder_gain
    direction = np.divide(ab, chroma[..., None], out=np.zeros_like(ab),
                          where=chroma[..., None] > 0.)
    weight = np.where(chroma > 0.,
                      np.clip(1. - shoulder_chroma / np.where(chroma > 0., chroma, 1.), 0., 1.),
                      0.)
    gain = 10. ** (-density * weight)
    candidate = np.concatenate(((ja * gain)[..., None],
                                direction * (shoulder_chroma * gain)[..., None]), axis=-1)
    return (ap1_guard.reference_soft_map(candidate, softness, saturation_curve)
            if limit_to_gamut else candidate)
