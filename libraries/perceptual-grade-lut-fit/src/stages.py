"""Adaptance, Appearance, and the two physical-chart Output effects."""
import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_reference.dctl_stages import (
    AdaptanceSettings, AdaptanceStage, AppearanceSettings, AppearanceStage,
    ToneStage, ToneStageSettings,
)
from color_tools.perceptual_grade_reference.export import (
    OutputCompressionSettings, OutputDensitySettings, apply_output_effects,
)

from . import chart


NAMES = (
    *(f"adaptance_{level}_{axis}" for level in ("shadows", "midtones", "white", "highlights")
      for axis in ("a", "b")),
    "adaptance_half_influence_saturation",
    "saturation_contrast", "saturation_pivot",
    "shadow_chroma", "highlight_chroma", "tone_crossover", "tone_crossover_width",
    "subtractive_density", "density_pivot", "saturation_knee", "saturation_ceiling",
)
FIXED_SETTINGS = {"saturation_gain": 1.}
DEFAULTS = np.array([*([0.] * 8), .25, 1., .5, 0., 0., .45, 1., .05, .7, .7, .9])
LOWER = np.array([*([-100.] * 8), .05, .1, .01, -4., -4., .1, .25, 0., .05, 0., 0.])
UPPER = np.array([*([100.] * 8), 1., 4., .99, 4., 4., 1.4, 2., 1., 2., 2., 2.])
_ADAPTANCE = slice(0, 9)
_APPEARANCE = slice(_ADAPTANCE.stop, len(NAMES) - 4)
_OUTPUT = slice(_APPEARANCE.stop, None)

_TONE = ToneStage(ToneStageSettings(peak_nits=1000))
_ANCHORS = np.r_[0., 100. * _TONE.target[1:]]
_PICKER_SCALE = 34.09902169100728 / 75.
_MAX_KNEE = np.nextafter(2., 0.)
_MIN_NORMAL = np.finfo(np.float64).tiny


def from_unit(z):
    """Decode the unit box while enforcing a strictly positive shoulder width."""
    z = jnp.asarray(z, dtype=jnp.float64)
    native = (1. - z[:-2]) * LOWER[:-2] + z[:-2] * UPPER[:-2]
    knee = _MAX_KNEE * z[-2]
    fixed = jax.lax.stop_gradient(knee)
    # nextafter is discrete. Keep the feasible-side derivative of the bound;
    # XLA CPU can flush a subnormal width at zero, so use a normal minimum.
    minimum = knee + (jnp.maximum(jnp.nextafter(fixed, 2.), _MIN_NORMAL) - fixed)
    ceiling = minimum + (2. - minimum) * z[-1]
    return jnp.concatenate((native, jnp.stack((knee, ceiling))))


def to_unit(theta):
    """Encode native controls, rejecting illegal saturation intervals."""
    theta = np.asarray(theta, dtype=np.float64)
    if (theta.shape != (len(NAMES),) or not np.isfinite(theta).all()
            or np.any(theta < LOWER) or np.any(theta > UPPER)):
        raise ValueError(f"Expected {len(NAMES)} in-range Adaptance, Appearance, and Output sliders")
    knee, ceiling = theta[-2:]
    if knee >= ceiling:
        raise ValueError("Saturation compression requires knee < ceiling")
    minimum = max(np.nextafter(knee, 2.), _MIN_NORMAL)
    if ceiling < minimum:
        raise ValueError("Saturation ceiling is below the CPU's representable interval")
    width = (ceiling - minimum) / (2. - minimum) if minimum < 2. else 0.
    return np.r_[(theta[:-2] - LOWER[:-2]) / (UPPER[:-2] - LOWER[:-2]), knee / _MAX_KNEE, width]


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
    """Apply Adaptance and Appearance to post-Tone (J_A, a, b) rows."""
    points = jnp.asarray(open_chart, dtype=jnp.float64)
    theta = jnp.asarray(theta, dtype=jnp.float64)
    height = jnp.abs(points[..., 0])
    adapted = _adapt(height, points[..., 1:], theta[_ADAPTANCE])
    return jnp.concatenate((points[..., :1], _appearance(height, adapted, theta[_APPEARANCE])), axis=-1)


def output(physical, theta):
    """Apply density then enabled saturation compression after H–K repair."""
    points = jnp.asarray(physical, dtype=jnp.float64)
    density, pivot, knee, ceiling = jnp.asarray(theta, dtype=jnp.float64)[_OUTPUT]
    ja = points[..., 0]
    ab = points[..., 1:]
    chroma = _chroma(ab)
    chroma_sq = jnp.sum(ab * ab, axis=-1)
    weight = chroma_sq / _denominator(chroma_sq + (pivot * ja)**2)
    ja = ja * jnp.exp2(-np.log2(10.) * density * weight)

    start = jnp.abs(ja) * knee
    span = jnp.abs(ja) * (ceiling - knee)
    excess = jnp.maximum(0., chroma - start)
    radius = start + span * (excess / _denominator(span + excess))
    gain = jnp.where(chroma > start, radius / _denominator(chroma), 1.)
    return jnp.concatenate((ja[..., None], ab * gain[..., None]), axis=-1)


def reference_apply(open_chart, theta):
    """Independent replay using the reference model's prepared stage classes."""
    theta = np.asarray(theta, dtype=np.float64)
    adapted = AdaptanceStage(AdaptanceSettings(theta[:8].reshape(4, 2), theta[8]), _TONE)
    appearance_fields = dict(zip(NAMES[_APPEARANCE], theta[_APPEARANCE], strict=True))
    appearance = AppearanceStage(AppearanceSettings(**FIXED_SETTINGS, **appearance_fields))
    state = chart.reference_state(np.asarray(open_chart, dtype=np.float64))
    result = appearance.apply_state(adapted.apply_state(state))
    return np.concatenate((result.ja[..., None], result.q[..., 1:]), axis=-1)


def reference_output(physical, theta):
    amount, pivot, knee, ceiling = theta[_OUTPUT]
    state = chart.reference_state(np.asarray(physical, dtype=np.float64))
    result = apply_output_effects(state, OutputDensitySettings(amount, pivot),
                                  OutputCompressionSettings(True, knee, ceiling))
    return np.concatenate((result.ja[..., None], result.q[..., 1:]), axis=-1)
