"""PG 0.1 open Grade, forward Relative Chroma and OpenDRT fitting backend."""
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from hashlib import sha256
from importlib.resources import files
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import b02_color, b25_model, b26_white_model, control_appearance, control_toning, linear
from . import pg01_linear, pg01_spec as spec, stages, tone
from .b16_capacity import capacity
from .b22_capacity import _shoulder
from .b22_model import STRENGTH, DENSITY, KNEE
from .b26_white_model import (
    Backend, CONTRAST, controls, decode, grade, output, predict, prepare, prepare_stage, render, render_ap1,
)
from .pg01_spec import DENSITY_MIN, DENSITY_MAX, KNEE_MAX


VIEW = "opendrt-1.1.0-standard"
OUTPUT_LAW = "relative-chroma"
REGIONAL_LAW = "raw-saturation-stops"
LINEAR_LAW = "linear-rec709-cbcr"
_BAR_AXES = linear.opponent_axes(pg01_linear.AXES)
_PIVOT_STUDY_AXES = linear.axis_basis(
    linear.WHITE_XY + .25 * (np.asarray(pg01_linear.references()) - linear.WHITE_XY))


def calibration_sha256():
    return sha256(files(__package__).joinpath("b16_cone.npy").read_bytes()).hexdigest()


def compress(points, knee, density, strength, gamut="ap1"):
    """Apply the shoulder at the incoming lightness, then keep its fraction of capacity."""
    points = jnp.asarray(points, dtype=jnp.float64)
    ja, ab = points[..., 0], points[..., 1:]
    c = stages._chroma(ab)
    hue = jnp.rad2deg(jnp.arctan2(ab[..., 1], jnp.where(c > 0., ab[..., 0], 1.)))
    b = capacity(hue, ja, gamut, xp=jnp)
    start = knee * b
    excess = jnp.maximum(c - start, 0.)
    retained = _shoulder(excess, (1. - knee) * b)
    u = (1. - strength) * c + strength * jnp.minimum(b, start + retained)
    safe = stages._denominator
    # Subtract the compact chromas algebraically to retain small displacements.
    delta = -((c - u) / safe(c + b)) * (b / safe(u + b))
    light = ja * jnp.exp2(4. * density * delta)
    moved = capacity(hue, light, gamut, xp=jnp)
    gain = jnp.where(b > 0., (u / safe(c)) * (moved / safe(b)), 1. - strength)
    result = jnp.concatenate((light[..., None], ab * gain[..., None]), axis=-1)
    # Exact bypass without cutting off the one-sided Strength derivative at reset.
    result += jax.lax.stop_gradient(jnp.where((u >= c)[..., None], points - result, 0.))
    return jnp.where((c > start)[..., None], result, points)


def _global_saturation(theta, points, pivot, inverse):
    """Apply contrast at C = pivot × |J_A|, followed by the global stop gain."""
    ab = points[..., 1:]
    contrast = theta[control_appearance.CONTRAST]
    # The legacy optimizer vector stores global stops in this slot.
    gain = jnp.exp2(theta[control_appearance.PIVOT])
    if inverse:
        ab = ab / gain
        contrast = 1. / contrast
    c = stages._chroma(ab)
    p = jnp.abs(points[..., 0]) * pivot
    ratio = jnp.minimum(c, p) / stages._denominator(jnp.maximum(c, p))
    blend = contrast * (1. - ratio) + ratio
    factor = jnp.where(c < p, 1. / blend, blend)
    if not inverse:
        factor *= gain
    return jnp.concatenate((points[..., :1], ab * factor[..., None]), axis=-1)


def _regional_saturation(points, prepared, inverse):
    """Scale C/|J_A| in stops, then recover the same H–K magnitude along the new ray."""
    h = control_toning.brightness(points)
    stops = b02_color.amount(h, prepared)
    gain = jnp.exp2(-stops if inverse else stops)
    ja, ab = points[..., 0], points[..., 1:]
    c = stages._chroma(ab)
    ray = tone.ray_gain(ja, spec.HK * c * gain, stages._denominator(h), h == 0.)
    moved = jnp.concatenate((points[..., :1], ab * gain[..., None]), axis=-1) * ray[..., None]
    # Keep reset exact without discarding derivatives with respect to both sliders.
    moved += jax.lax.stop_gradient(jnp.where((stops == 0.)[..., None], points - moved, 0.))
    return jnp.where(((ja == 0.) | (c == 0.))[..., None], points, moved)


@dataclass(frozen=True)
class Design(b26_white_model.Design):
    saturation_pivot: float = spec.SATURATION_PIVOT
    linear_law: str = LINEAR_LAW

    @property
    def linear_axes(self):
        if self.linear_law == LINEAR_LAW:
            return _BAR_AXES
        if self.linear_law == "xy-quarter":
            return _PIVOT_STUDY_AXES
        raise ValueError("Unknown Linear reference geometry")

    @property
    def key(self):
        return spec.MODEL

    def fields(self):
        return dict(super().fields(), saturation_pivot=self.saturation_pivot, linear_law=self.linear_law)

    @cached_property
    def origin(self):
        unit = super().origin.copy()
        unit[DENSITY] = -DENSITY_MIN / (DENSITY_MAX - DENSITY_MIN)
        return unit

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        # The archived regional controls were displacements with a different range.
        indices = jnp.array(self.regional_indices)
        low, high = spec.LIMITS["shadow_saturation"]
        stops = low + (high - low) * z[indices]
        theta = theta.at[indices].set(jnp.where(jnp.asarray(active)[indices], stops, theta[indices]))
        density = DENSITY_MIN + (DENSITY_MAX - DENSITY_MIN) * z[DENSITY]
        return theta.at[DENSITY].set(jnp.where(active[DENSITY], density, self.reset[DENSITY]))

    def appearance_stage(self, token, theta, points, knots, prepared, *, inverse):
        if token == "F":
            return _regional_saturation(points, prepared[1], inverse)
        if token == "S":
            return _global_saturation(theta, points, self.saturation_pivot, inverse)
        raise ValueError("Compression belongs to forward Output only")

    def finish_chart(self, theta, points, knots):
        return compress(points, theta[KNEE], theta[DENSITY], theta[STRENGTH])


def predict_at_pivot(theta, scene, *, mode, design, pivot):
    """Trace a continuous raw pivot through the same prediction used in production."""
    return predict(theta, scene, mode=mode, design=replace(design, saturation_pivot=pivot))


def design(*, pivot=spec.SATURATION_PIVOT):
    if not math.isfinite(pivot) or pivot <= 0.:
        raise ValueError("Expected a finite positive raw saturation pivot")
    base = b25_model.design()
    # Slots 5 and 10 are inactive in PG. The raw pivot has its own field.
    locations = (*spec.TONE_J[:2], *spec.TONING_J[:3], base.locations[5],
                 spec.BLACK_ENDPOINT, spec.TONE_J[-1], spec.TONING_J[-1], 0., base.locations[10])
    fields = asdict(base)
    fields.update(law="precision", locations=locations, saturation=spec.SATURATION,
                  regional_peak=spec.REGIONAL_PEAK, saturation_pivot=pivot)
    return Design(**fields)


def pivot_study_design(*, pivot):
    """Replay the raw-pivot study using its original 25% CIE xy references."""
    return replace(design(pivot=pivot), linear_law="xy-quarter")
