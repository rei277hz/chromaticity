"""Differentiable forward Warp on the opened (J_A, a, b) grading chart."""
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_reference.warp6 import (
    ANCHOR_DEGREES, Warp6, Warp6Settings, certificate,
)


_FIELDS = ("exposure_stops", "radial_spread", "radial_hue_offset",
           "perpendicular_spread", "perpendicular_hue_offset")
NAMES = tuple(f"warp_{field}_{int(degrees)}" for degrees in ANCHOR_DEGREES for field in _FIELDS) + (
    "warp_half_influence_saturation",)
LOWER = np.r_[np.tile([-.5, -100., -180., -95., -90.], 6), .05]
UPPER = np.r_[np.tile([.5, 150., 180., 150., 90.], 6), 1.]
DEFAULTS = np.r_[np.zeros(30), Warp6Settings().half_influence_saturation]

_ANGLES = np.radians(ANCHOR_DEGREES)
_RADIAL = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=-1)
_TANGENT = np.stack((-np.sin(_ANGLES), np.cos(_ANGLES)), axis=-1)
_BASES = np.stack((_RADIAL, _TANGENT), axis=-1)


def _settings(theta):
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (31,):
        raise ValueError("Expected 31 native Warp sliders")
    fields = dict(zip(_FIELDS, theta[:-1].reshape(6, 5).T, strict=True))
    return Warp6Settings(**fields, half_influence_saturation=float(theta[-1]))


def certified(theta):
    """Check slider limits, one-turn winding and sector invertibility on the host."""
    try:
        settings = _settings(theta)
    except ValueError:
        return False
    return certificate(settings) is not None


def _matrix_changes(anchors):
    radial_gain, tangent_gain = 1. + .01 * anchors[:, 1], 1. + .01 * anchors[:, 3]
    radial_angle, tangent_angle = jnp.deg2rad(anchors[:, 2]), jnp.deg2rad(anchors[:, 4])
    # Local matrix minus identity. This form is exactly zero at reset and
    # still carries all four geometric partial derivatives at each anchor.
    radial_column = jnp.stack((radial_gain * jnp.cos(radial_angle) - 1.,
                               radial_gain * jnp.sin(radial_angle)), axis=-1)
    tangent_column = jnp.stack((-tangent_gain * jnp.sin(tangent_angle),
                                tangent_gain * jnp.cos(tangent_angle) - 1.), axis=-1)
    local = jnp.stack((radial_column, tangent_column), axis=-1)
    return _BASES @ local @ _BASES.transpose(0, 2, 1)


def apply(open_chart, theta):
    """Map a batch using native controls previously certified on the host."""
    chart = jnp.asarray(open_chart, dtype=jnp.float64)
    theta = jnp.asarray(theta, dtype=jnp.float64)
    anchors = theta[:-1].reshape(6, 5)
    ja, a, b = jnp.moveaxis(chart, -1, 0)
    chromatic = (a != 0.) | (b != 0.)
    hue = jnp.rad2deg(jnp.arctan2(b, jnp.where(chromatic, a, 1.)))
    position = jnp.mod(hue - 30., 360.) / 60.
    sector = jnp.minimum(jnp.floor(position).astype(jnp.int32), 5)
    following = (sector + 1) % 6
    fraction = position - sector
    changes = _matrix_changes(anchors)
    left = changes[sector]
    blended = left + fraction[..., None, None] * (changes[following] - left)
    opponent = chart[..., 1:]
    mapped = opponent + jnp.einsum("...ij,...j->...i", blended, opponent)

    # The exposure weight depends on input saturation. Normalize its ratios
    # before squaring, including signed J_A, and give exact black a safe divisor.
    scale = jnp.max(jnp.abs(chart), axis=-1)
    scale = jnp.where(scale > 0., scale, 1.)
    chroma2 = (a / scale)**2 + (b / scale)**2
    half2 = (theta[-1] * (ja / scale))**2
    weight = chroma2 / jnp.where(chromatic, chroma2 + half2, 1.)
    stops = anchors[:, 0]
    gain = jnp.exp2(weight * (stops[sector] + fraction * (stops[following] - stops[sector])))
    result = jnp.concatenate((ja[..., None], mapped), axis=-1) * gain[..., None]
    return jnp.where(chromatic[..., None], result, chart)


def reference_apply(open_chart, theta):
    """Independent NumPy replay using the product reference's certified Warp."""
    stage = Warp6(_settings(theta))
    if not stage.settings.active:
        return np.asarray(open_chart, dtype=np.float64)
    return stage.forward(open_chart)
