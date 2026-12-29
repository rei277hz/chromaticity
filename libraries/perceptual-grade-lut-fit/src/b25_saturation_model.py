"""Alternate global saturation stages on the same B25 T17 and B22 Output."""
from dataclasses import asdict, dataclass
from functools import cached_property

import jax
import jax.numpy as jnp

from . import alt_order_knots, alt_saturation, b02_color, b02_model, b02_tone, b15_model, b25_model
from . import control_appearance, control_density, control_model, control_toning, f9_model, stages, tone
from .b25_model import OUTPUT, controls, decode


PIVOT_VARIANTS = ("legacy-pivot", "rational-ja", "rational-hk")
LGG = "lgg-ja"
VARIANTS = (*PIVOT_VARIANTS, LGG)
CONTRAST = control_appearance.CONTRAST
GAIN = control_appearance.PIVOT
PIVOT = -3
PIVOT_MIN, PIVOT_MAX = .025, .95
CONTRAST_MIN, CONTRAST_MAX = -2., 2.
LIFT, GAMMA = CONTRAST, PIVOT
LGG_CONTROLS = (LIFT, GAMMA, GAIN)
LGG_ANCHORS = (.15, .45)
LGG_RANGE = 3.


@dataclass(frozen=True)
class Design(b25_model.Design):
    saturation_variant: str = "legacy-pivot"

    def __post_init__(self):
        super().__post_init__()
        if self.saturation_variant not in VARIANTS or super().mask("xyz")[PIVOT]:
            raise ValueError("Invalid saturation variant or pivot slot")
        if self.saturation_variant in PIVOT_VARIANTS and not PIVOT_MIN <= self.locations[10] <= PIVOT_MAX:
            raise ValueError("Inherited saturation pivot is outside its editable range")

    @property
    def key(self):
        return "B25-" + self.saturation_variant

    def fields(self):
        return dict(super().fields(), saturation_variant=self.saturation_variant)

    def mask(self, mode):
        active = super().mask(mode)
        active[PIVOT] = True
        return active

    def names(self):
        names = list(super().names())
        if self.saturation_variant == LGG:
            for i, name in zip(LGG_CONTROLS, ("lift", "gamma", "gain"), strict=True):
                names[i] = f"saturation_{name}_stops"
        else:
            names[PIVOT] = "saturation_pivot"
            if self.saturation_variant != "legacy-pivot":
                names[CONTRAST] = "saturation_contrast_stops"
        return tuple(names)

    @cached_property
    def reset(self):
        theta = super().reset.copy()
        if self.saturation_variant == LGG:
            theta[list(LGG_CONTROLS)] = 0.
            return theta
        theta[PIVOT] = self.locations[10]
        if self.saturation_variant != "legacy-pivot":
            theta[CONTRAST] = 0.
        return theta

    @cached_property
    def origin(self):
        z = super().origin.copy()
        if self.saturation_variant == LGG:
            z[list(LGG_CONTROLS)] = .5
            return z
        z[PIVOT] = (self.reset[PIVOT] - PIVOT_MIN) / (PIVOT_MAX - PIVOT_MIN)
        if self.saturation_variant != "legacy-pivot":
            z[CONTRAST] = -CONTRAST_MIN / (CONTRAST_MAX - CONTRAST_MIN)
        return z

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        if self.saturation_variant == LGG:
            ids = jnp.array(LGG_CONTROLS)
            value = LGG_RANGE * (2. * z[ids] - 1.)
            return theta.at[ids].set(jnp.where(jnp.asarray(active)[ids], value, self.reset[list(LGG_CONTROLS)]))
        pivot = PIVOT_MIN + (PIVOT_MAX - PIVOT_MIN) * z[PIVOT]
        theta = theta.at[PIVOT].set(jnp.where(active[PIVOT], pivot, self.reset[PIVOT]))
        if self.saturation_variant != "legacy-pivot":
            contrast = CONTRAST_MIN + (CONTRAST_MAX - CONTRAST_MIN) * z[CONTRAST]
            theta = theta.at[CONTRAST].set(jnp.where(active[CONTRAST], contrast, self.reset[CONTRAST]))
        return theta

    def appearance_stage(self, token, theta, points, knots, prepared, *, inverse):
        if token == "S":
            return apply_saturation(theta, points, design=self, inverse=inverse)
        if token == "F":
            return apply_regional(theta, points, prepared[1], design=self, inverse=inverse)
        return super().appearance_stage(token, theta, points, knots, prepared, inverse=inverse)

    def guides(self, theta, knots, h, prepared):
        q = jnp.array([.25, .5, .75])
        rows = jnp.stack((jnp.ones_like(q), stages._decode_saturation(q), jnp.zeros_like(q)), axis=1)
        u = b02_color.saturation(apply_saturation(theta, rows, design=self))[:, None]
        d, skew = self.regional_response(h, prepared)
        if skew is not None:
            d = d / b02_color._weight(u, skew)
        return u + d * u * (1. - u)


def design_from(parent, variant):
    return Design(**asdict(parent), saturation_variant=variant)


def design(variant="legacy-pivot"):
    return design_from(b25_model.design(), variant)


def _rational_gain(chroma, p, low, high, *, inverse):
    # Work in homogeneous coordinates to keep the quadratic discriminant
    # well conditioned near black and at very large finite chart values.
    scale = stages._denominator(jnp.maximum(chroma, p))
    c, knee = chroma / scale, p / scale
    if not inverse:
        return jnp.where(c + knee > 0., (low * knee + high * c) / stages._denominator(c + knee), high)
    # H*x² + (L*p − y)*x − y*p = 0. The conjugate yields finite gain
    # at neutral. Give both branches safe denominators for JAX derivatives.
    black = (c + knee) == 0.
    c = jnp.where(black, 1., c)
    b = low * knee - c
    root = jnp.sqrt(b**2 + 4. * high * c * knee)
    use_conjugate = b >= 0.
    from_neutral = 2. * knee / jnp.where(use_conjugate, b + root, 1.)
    from_chroma = (root - b) / (2. * high * jnp.where(use_conjugate, 1., c))
    return jnp.where(use_conjugate, from_neutral, from_chroma)


def _lgg_gain(chroma, height, slopes, *, inverse):
    """Integrate the three slopes and invert the selected quadratic interval."""
    lift, gamma, gain = slopes
    radii = stages._decode_saturation(jnp.asarray(LGG_ANCHORS))
    a = height * radii[0]
    width = height * (radii[1] - radii[0])
    b = a + width
    mapped_a = a * .5 * (lift + gamma)
    mapped_b = mapped_a + width * .5 * (gamma + gain)
    gamma_side = chroma >= (mapped_a if inverse else a)
    gain_side = chroma >= (mapped_b if inverse else b)
    source = jnp.where(gain_side, b, jnp.where(gamma_side, a, 0.))
    target = jnp.where(gain_side, mapped_b, jnp.where(gamma_side, mapped_a, 0.))
    first = jnp.where(gain_side, gain, jnp.where(gamma_side, gamma, lift))
    last = jnp.where(gamma_side, gain, gamma)
    span = jnp.where(gamma_side, width, a)
    offset = chroma - (target if inverse else source)
    # Normalize within the selected interval. Avoid dividing a tail offset
    # by arbitrarily small lightness when evaluating the linear extension.
    t = jnp.where(gain_side, 0., offset) / stages._denominator(span)
    change = last - first
    if inverse:
        # The conjugate quadratic root also works when the slope is constant.
        local = 2. / (first + jnp.sqrt(first**2 + 2. * change * t))
    else:
        local = first + .5 * change * t
    moved = (source if inverse else target) + offset * local
    return jnp.where(~gamma_side | (height == 0.), local, moved / stages._denominator(chroma))


def _fixed_ja(theta, points, design, *, inverse, pivot):
    variant = getattr(design, "saturation_variant", "legacy-pivot")
    if variant == "legacy-pivot":
        return alt_saturation.radial(("sat-gain-contrast",), theta, points, inverse=inverse, pivot=pivot)
    j, ab = points[..., 0], points[..., 1:]
    c, h = stages._chroma(ab), jnp.abs(j)
    if variant == LGG:
        factor = _lgg_gain(c, h, jnp.exp2(theta[jnp.array(LGG_CONTROLS)]), inverse=inverse)
    else:
        gain, contrast = theta[GAIN], theta[CONTRAST]
        low, high = jnp.exp2(gain - contrast), jnp.exp2(gain + contrast)
        p = h * stages._decode_saturation(pivot) * jnp.exp2(contrast)
        factor = _rational_gain(c, p, low, high, inverse=inverse)
    return jnp.concatenate((j[..., None], ab * factor[..., None]), axis=-1)


def pivot_value(theta, design):
    if getattr(design, "saturation_variant", None) == LGG:
        return None
    return theta[PIVOT] if isinstance(design, Design) else design.locations[10]


def apply_saturation(theta, points, *, design, inverse=False, pivot=None):
    """Apply the global ratio map with fixed signed J_A or H–K brightness."""
    rows = _fixed_ja(theta, points, design, inverse=inverse, pivot=pivot_value(theta, design) if pivot is None else pivot)
    if getattr(design, "saturation_variant", None) == "rational-hk":
        return control_density.preserve(points[..., 0], points[..., 1:], rows[..., 1:])
    return rows


def apply_regional(theta, points, prepared, *, design, inverse=False):
    """Use the same regional response, conjugated by the global ratio map."""
    h = control_toning.brightness(points)
    pivot = pivot_value(theta, design)
    adjusted = _fixed_ja(theta, points, design, inverse=False, pivot=pivot)
    d, skew = design.regional_response(h, prepared)
    factor = b02_color.gain(b02_color.saturation(adjusted), d, inverse, skew=skew)
    rows = jnp.concatenate((points[..., :1], adjusted[..., 1:] * factor[..., None]), axis=-1)
    moved = _fixed_ja(theta, rows, design, inverse=True, pivot=pivot)
    ray = tone.ray_gain(points[..., 0], tone.HK * stages._chroma(moved[..., 1:]),
                        stages._denominator(h), h == 0.)
    return moved * ray[..., None]


def prepare(theta, *, design, knots=None, shapes=None):
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    curve = b15_model.prepare(theta, knots[0], design.variant, design.shadow_j)
    levels, peak = (design.saturation, design.regional_peak) if shapes is None else (jnp.r_[shapes[:4], 1.], shapes[4])
    color = b02_color.prepare(theta, curve, design.family, design.color, levels=levels)
    return curve, color._replace(target=color.target.at[-1].set(peak))


def before_saturation(theta, scene, *, design, knots=None, shapes=None):
    """Trace opened chart values at the input of the forward global stage."""
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    curve, regional = prepare(theta, design=design, knots=knots, shapes=shapes)
    theta = f9_model.settings(theta, knots, design)
    points = control_model.enter(theta, scene)
    for token in design.order.split("S")[0]:
        if token == "T":
            points = b02_tone.apply(theta, points, curve, design.family)
        else:
            points = b02_model.advance(token, theta, points, knots, design, prepared=(curve, regional))
    return points


grade = b25_model.grade
predict = b25_model.predict
render = b25_model.render
Backend = b25_model.Backend
Placement = Backend
