"""B15 rational Tone with adjustable Low Midtones and three contrast placements."""
from dataclasses import dataclass
from functools import cached_property
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_tone, b02_color, b02_model, b02_tone, b13_model
from . import control_landmarks, control_model, control_toning, f9_model, tone
from .b13_model import OUTPUT, REGIONAL_PEAK, decode


FAMILIES = ("T15", "T16", "T17", "T17-matched")
TARGETS = (0, 1, 7)
_RATIONAL = 12
_GAP_J = .1


def _ordered_inputs(units, shadow_j):
    """Logarithmic source positions with the required separation in raw J_A."""
    low = b13_model.LOW[0]
    if shadow_j is not None:
        low = jnp.maximum(low, tone._nits_from_j((shadow_j + _GAP_J) / 100.))
    first = low * jnp.exp(units[0] * jnp.log(b13_model.HIGH[0] / low))
    floor = jnp.maximum(b13_model.LOW[1], tone._nits_from_j(tone._neutral_j(first) + _GAP_J / 100.))
    mid = floor * jnp.exp(units[1] * jnp.log(b13_model.HIGH[1] / floor))
    return jnp.stack((first, mid))


@dataclass(frozen=True)
class Design(b13_model.Design):
    variant: str = "T15"
    shadow_j: Optional[float] = None

    def __post_init__(self):
        super().__post_init__()
        if self.variant not in FAMILIES or self.shared_nits:
            raise ValueError("Expected a B15 variant with physical source bounds")
        if self.variant == "T16":
            if self.shadow_j is None or not 0. < self.shadow_j <= self.locations[0] - _GAP_J + 1.e-10:
                raise ValueError("T16 needs a fixed Shadows position below Low Midtones")
        elif self.shadow_j is not None:
            raise ValueError("Only T16 has a separate Shadows anchor")

    @property
    def key(self):
        return "B15-" + self.variant

    def names(self):
        names = list(super().names())
        names[9] = "input_low_midtones_nits"
        names[alt_tone.SHADOW] = "toe_contrast" if self.variant == "T15" else "shadow_contrast"
        return tuple(names)

    def input_bounds(self):
        """Full physical bounds before conditioning Midtones on Low Midtones."""
        low = b13_model.LOW.copy()
        if self.shadow_j is not None:
            low[0] = max(low[0], control_toning.nits(self.shadow_j + _GAP_J))
        return low, b13_model.HIGH.copy()

    @cached_property
    def ev_limits(self):
        low, high = self.input_bounds()
        return np.log2(low / self.reset[9:12]), np.log2(high / self.reset[9:12])

    def input_units(self, ev):
        low, high = self.input_bounds()
        values = np.clip(self.reset[9:12] * np.exp2(ev), low, high)
        low[1] = max(low[1], control_toning.nits(control_landmarks.neutral(values[0]) + _GAP_J))
        return np.clip(np.log(values / low) / np.log(high / low), 0., 1.)

    @cached_property
    def origin(self):
        unit = super().origin.copy()
        unit[9:12] = self.input_units(np.zeros(3))
        return unit

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        return theta.at[9:11].set(_ordered_inputs(z[9:11], self.shadow_j))

    def travel(self, theta):
        """Remaining log-nit travel with every neighboring slider held fixed."""
        low, high = self.input_bounds()
        span = np.log(high / low)
        nits = np.asarray(theta[9:12])
        first, mid = control_landmarks.neutral(nits[:2])
        high[0] = min(high[0], control_toning.nits(mid - _GAP_J))
        low[1] = max(low[1], control_toning.nits(first + _GAP_J))
        return np.maximum(0., np.column_stack((np.log(nits / low), np.log(high / nits))) / span[:, None])


def prepare(theta, target, variant, shadow_j=None):
    """Return source, destination, secants and derivatives in raw J_A."""
    if variant not in FAMILIES or (variant == "T16") != (shadow_j is not None):
        raise ValueError("Unexpected B15 contrast placement")
    target = jnp.asarray(target)
    source = alt_tone.landmarks_j(("tone-gap-01",), theta)[1]
    if variant == "T16":
        # The extra position is shared by every grade. Its input always
        # equals its destination, even when either neighboring slope moves.
        source = jnp.r_[source[0], shadow_j, source[1:]]
        target = jnp.r_[target[0], shadow_j, target[1:]]
    widths = jnp.diff(source)
    rates = jnp.diff(target) / widths
    a, b = widths[:-1], widths[1:]
    inner = 3. * (a + b) / ((a + 2. * b) / rates[:-1] + (2. * a + b) / rates[1:])
    inner = inner.at[-1].set(jnp.sqrt(rates[-2] * rates[-1]))
    inner = inner.at[-2].multiply(jnp.exp2(theta[alt_tone.FIT]))
    slopes = jnp.r_[rates[0], inner, rates[-1]]
    # Index 1 is Shadows in T16 and Low Midtones in T17.
    index = 0 if variant == "T15" else 1
    slopes = slopes.at[index].multiply(jnp.exp2(theta[alt_tone.SHADOW]))
    return source, target, rates, slopes


def remap(h, prepared, *, inverse=False):
    return b02_tone.remap(h, prepared, _RATIONAL, inverse=inverse)


def grade(theta, scene, *, design, inverse=False, display=False, knots=None, shadow_j=None, regional=None):
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    if shadow_j is None:
        shadow_j = design.shadow_j
    curve = prepare(theta, knots[0], design.variant, shadow_j)
    levels, peak = (design.saturation, REGIONAL_PEAK) if regional is None else regional
    color = b02_color.prepare(theta, curve, _RATIONAL, design.color, levels=levels)
    color = color._replace(target=color.target.at[-1].set(peak))

    def stage(token, theta, points, knots, design, *, inverse):
        if token == "T":
            return b02_tone.apply(theta, points, curve, _RATIONAL, inverse=inverse)
        return b02_model.advance(token, theta, points, knots, design, prepared=(curve, color),
                                 inverse=inverse)

    return f9_model.grade(theta, scene, design=design, display=display, inverse=inverse,
                          knots=knots, stage=stage)


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    shadow = shapes[0] if design.variant == "T16" and shapes is not None else design.shadow_j
    rgb = grade(theta, scene, design=design, display=mode == "aces", knots=knots, shadow_j=shadow)
    return control_model.score_rgb(rgb, mode)


class Placement:
    """F9 passes the shared coordinates only after decoding each grade."""
    @staticmethod
    def decode(unit, active, design):
        return decode(unit, active, design), unit[9:11]

    @staticmethod
    def predict(decoded, scene, *, mode, design, knots, shapes):
        theta, units = decoded
        if design.variant == "T16":
            # Moving Shadows also moves both ordered source bounds. Include
            # those derivatives in the placement loss and curvature.
            theta = theta.at[9:11].set(_ordered_inputs(units, shapes[0]))
        return predict(theta, scene, mode=mode, design=design, knots=knots, shapes=shapes)


render = jax.jit(predict, static_argnames=("mode", "design"))


@dataclass(frozen=True)
class Backend:
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
