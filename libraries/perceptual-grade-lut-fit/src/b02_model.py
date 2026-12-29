"""B02 exact Tone controls and isolated reversible color stages."""
from dataclasses import dataclass, replace
from functools import cached_property, partial
import sys

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_tone, b01_model, b02_color, b02_tone
from . import control_appearance as appearance, control_landmarks, control_model, control_toning, f9_model, tone
from .a02_highlights import A02_1000, CODE as REFERENCE
from .f9_model import physical, settings


_COLORS = ((), ("contrast_color",), ("brightness_color",), ("midtone_color",), ("color_balance",),
           ("shadow_color", "highlight_color"), ("shadow_color", "midtone_color", "highlight_color"))
_COLORS += _COLORS[5:7]  # B03 smooth variants use the same physical controls.
_BASE = len(A02_1000.origin)
_TONE = (9, 10, 11, alt_tone.SHADOW, alt_tone.FIT, _BASE)
_COLOR = (appearance.FOLLOW, _BASE + 1, _BASE + 2)


def counts(family, color):
    return (4 if family == 2 else 6 if family in (4, 6, 8, 10) else 5), len(_COLORS[color])


def numbers(design):
    n, k = counts(design.family, design.color)
    return _TONE[:n] + _COLOR[:k]


def _mid_floor(shadow):
    return max(tone.LOWER[1], float(control_toning.nits(control_landmarks.neutral(shadow) + .1)))


def _mid_unit(shadow, mid):
    lo = _mid_floor(shadow)
    return np.clip(np.log(mid / lo) / np.log(tone.UPPER[1] / lo), 0., 1.)


@dataclass(frozen=True)
class Design:
    family: int
    color: int
    stage: str
    locations: tuple = A02_1000.locations
    shapes: tuple = A02_1000.shapes

    # Retain the original rational Black and all non-Tone controls. No location ties.
    black, floor, ties, ranges = "rational", .1, (), A02_1000.ranges
    output, choice, hue = A02_1000.output, A02_1000.choice, A02_1000.hue
    f9, edits = True, ()

    def __post_init__(self):
        if (self.family not in range(1, 9) or self.color not in range(7)
                or self.stage not in (("early", "late") if self.color else ("none",))
                or sum(counts(self.family, self.color)) > 8 or self.shapes != A02_1000.shapes):
            raise ValueError("Unknown B02 design or control budget")
        if tuple(self.locations) != self.base.locations:
            raise ValueError("Noncanonical B02 layout")
        object.__setattr__(self, "locations", self.base.locations)

    @cached_property
    def base(self):
        return replace(b01_model.FIXED, locations=self.locations)

    @property
    def key(self):
        return f"B02-T{self.family}-C{self.color}-{self.stage}"

    @property
    def order(self):
        if self.stage == "none":
            return self.base.order
        after = "T" if self.stage == "early" else "S"
        return self.base.order.replace(after, after + "F")

    def fields(self):
        return dict(family=self.family, color=self.color, stage=self.stage, locations=list(self.locations))

    @classmethod
    def read(cls, fields):
        return cls(**fields)

    def names(self):
        names = list(self.base.names()) + ["white_contrast", "extra_color_1", "extra_color_2"]
        if self.family == 8:
            names[alt_tone.FIT], names[_BASE] = "lower_bend", "upper_bend"
        elif self.family != 1:
            names[alt_tone.FIT] = "midtone_contrast"
        for i, label in zip(_COLOR, _COLORS[self.color]):
            names[i] = label
        return tuple(names)

    def mask(self, mode):
        active = np.r_[self.base.mask(mode), np.zeros(3, bool)]
        active[list(_TONE + _COLOR)] = False
        active[list(numbers(self))] = True
        return active

    @cached_property
    def reset(self):
        return np.r_[self.base.reset, np.zeros(3)]

    @cached_property
    def origin(self):
        z = np.r_[self.base.origin, np.full(3, .5)]
        z[10] = _mid_unit(*self.reset[9:11])
        z[list(_TONE[3:] + _COLOR)] = .5
        return z

    def transfer(self, unit, source, *, tangent=False):
        """Keep physical inputs, Black Level and common sliders when transporting a warm start."""
        z = np.r_[f9_model.remap(unit, source, self.base), np.full(3, .5)]
        shadow = tone.LOWER[0] * (tone.UPPER[0] / tone.LOWER[0])**z[9]
        low = max(tone.LOWER[1], np.nextafter(shadow, np.inf))
        z[10] = _mid_unit(shadow, low * (tone.UPPER[1] / low)**z[10])
        if self.family != 1:
            z[alt_tone.SHADOW] = .5 + (z[alt_tone.SHADOW] - .5) * (2. / 3.)
        if not tangent or self.family != 1:
            z[alt_tone.FIT] = .5
        if self.color not in (1, 2):
            z[appearance.FOLLOW] = .5
        return z

    def start(self, mode, point):
        z = self.transfer(self.base.start(mode, point), self.base, tangent=True)
        return np.where(self.mask(mode), z, self.origin)

    def warp_values(self, unit):
        return self.base.warp_values(unit)

    def certified(self, values, *, widths=60.):
        return self.base.certified(values, widths=widths)


def candidates():
    return [Design(t, c, stage) for t in range(1, 9) for c in range(7)
            if sum(counts(t, c)) <= 8 for stage in (("early", "late") if c else ("none",))]


def entry(selection, index):
    row = selection["next"][index]
    code = row["code"]
    if code in (REFERENCE, b01_model.CONTINUOUS_CODE):
        design = f9_model.Design.read(row["design"])
        reference = code == REFERENCE
        expected = A02_1000 if reference else replace(b01_model.FIXED, locations=design.locations)
        if design != expected:
            raise ValueError("Wrong B02 reference")
        return code, design, f9_model if reference else b01_model
    design = Design.read(row["design"])
    if design.key != code:
        raise ValueError("B02 model does not match frozen code")
    return code, design, sys.modules[__name__]


def decode(z, active, design):
    z = jnp.asarray(z)
    theta = f9_model.decode(z[:-3], active[:-3], design.base)
    if hasattr(design, "source_floor") and design.source_floor != tone.LOWER[0]:
        # A wider source box does not move the neutral destination. Decode
        # Shadows before computing the coupled lower bound for Midtones.
        lower = design.source_floor
        shadow = lower * jnp.exp(z[9] * jnp.log(tone.UPPER[0] / lower))
        theta = theta.at[9].set(shadow)
    # Encode the minimum separation in the control itself. The curve must
    # always pass through the point that the operator actually requested.
    low = jnp.maximum(tone.LOWER[1], tone._nits_from_j(tone._neutral_j(theta[9]) + .001))
    mid = low * jnp.exp(z[10] * jnp.log(tone.UPPER[1] / low))
    theta = jnp.r_[theta.at[10].set(mid), jnp.zeros(3)]
    if design.family != 1:
        theta = theta.at[jnp.array(_TONE[3:])].set(6. * (z[jnp.array(_TONE[3:])] - .5))
    limit = getattr(design, "limit", b02_color.LIMIT)
    theta = theta.at[jnp.array(_COLOR)].set(2. * limit * (z[jnp.array(_COLOR)] - .5))
    return jnp.where(active, theta, design.reset)


def prepare_tone(theta, target, design):
    if hasattr(design, "tone_curve"):
        return design.tone_curve.prepare(theta, target, design)
    source, dest, rates, slopes, *extra = b02_tone.prepare(theta, target, design.family)
    endpoint = getattr(design, "endpoint", None)
    if endpoint is not None:
        slopes = slopes.at[endpoint].multiply(jnp.exp2(theta[-1]))
    return source, dest, rates, slopes, *extra


def prepare(theta, knots, design, *, saturation=None):
    fit = prepare_tone(theta, knots[0], design)
    if saturation is None:
        saturation = getattr(design, "saturation", None)
    if hasattr(design, "effective_levels"):
        saturation = design.effective_levels(theta, saturation)
    return fit, b02_color.prepare(theta, fit, design.family, design.color, levels=saturation)


def color_options(design, skew=None):
    return dict(geometry=getattr(design, "geometry", 0),
                skew=(design.skew if skew is None else skew) if getattr(design, "response", 0) in (4, 5, 6) else None)


def advance(token, theta, points, knots, design, choice=None, prepared=None, *, inverse=False):
    if hasattr(design, "appearance_stage") and token in "FSC":
        if token == "F" and prepared is None:
            prepared = prepare(theta, knots, design)
        return design.appearance_stage(token, theta, points, knots, prepared, inverse=inverse)
    if token in ("T", "F"):
        if prepared is None:
            prepared = prepare(theta, knots, design)
        if token == "T":
            if hasattr(design, "tone_curve"):
                return design.tone_curve.apply(theta, points, prepared[0], inverse=inverse)
            return b02_tone.apply(theta, points, prepared[0], design.family, inverse=inverse)
        return b02_color.apply(theta, points, knots, prepared[1], design.stage, inverse=inverse,
                               **color_options(design))
    return f9_model.advance(token, theta, points, knots, design.base, choice, inverse=inverse)


def grade(theta, scene, prepared=None, *, design, display=False, inverse=False, knots=None, skew=None):
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    if prepared is None:
        prepared = prepare(theta, knots, design)
    if hasattr(design, "appearance_stage"):
        return f9_model.grade(theta, scene, design=design, display=display, inverse=inverse, knots=knots,
                              stage=partial(advance, prepared=prepared))
    return f9_model.grade(theta, scene, design=design, display=display, inverse=inverse, knots=knots,
                          tone_stage=partial(b02_tone.apply, prepared=prepared[0], family=design.family),
                          color_stage=partial(b02_color.apply, knots=knots, prepared=prepared[1], stage=design.stage,
                                              **color_options(design, skew)))


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    result = grade(theta, scene, design=design, display=mode == "aces", knots=knots)
    return control_model.score_rgb(result, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


@dataclass(frozen=True)
class backend:
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
    grade = staticmethod(grade)
    advance = staticmethod(advance)
