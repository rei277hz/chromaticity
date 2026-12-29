"""Four-anchor rational Tone with a controllable derivative at Black."""
from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_tone, b02_color, b02_model, b02_tone, b13_model
from . import control_model, f9_model, tone
from .b13_model import OUTPUT, REGIONAL_PEAK, decode


FAMILIES = ("matched", "T14")
TARGETS = (1, 7)
_RATIONAL = 12


@dataclass(frozen=True)
class Design(b13_model.Design):
    variant: str = "T14"

    @property
    def key(self):
        return "B14-" + self.variant

    def mask(self, mode):
        active = super().mask(mode)
        active[9] = False
        return active

    def names(self):
        names = list(super().names())
        names[alt_tone.SHADOW] = "toe_contrast"
        return tuple(names)

    @cached_property
    def ev_limits(self):
        """Keep the B13 M/H box wherever the new destinations admit it."""
        targets = self.reset[None, 9:12]
        if self.shared_nits:
            targets = np.vstack((self.shared_nits, targets))
        low = np.log2(b13_model.LOW / targets).max(axis=0)
        high = np.log2(b13_model.HIGH / targets).min(axis=0)
        if np.any(low[1:] > 0.) or np.any(high[1:] < 0.):
            raise ValueError("T14 input ranges must allow reset")
        return low, high

    def input_units(self, ev):
        # Retain the archived vector layout for paired draws. Slot 9 has
        # no effect on the Midtones domain, interpolant or travel penalty.
        low, high = self.ev_limits
        units = (np.asarray(ev)[1:] - low[1:]) / (high[1:] - low[1:])
        return np.r_[.5, np.clip(units, 0., 1.)]

    @cached_property
    def _common(self):
        # Use the B13 decoder for the shared controls and Capacity Output
        # without enabling its Shadows-dependent EV transform.
        return b13_model.Design(**self.fields(), fixed_transition=self.fixed_transition)

    @cached_property
    def origin(self):
        unit = self._common.origin.copy()
        unit[9:12] = self.input_units(np.zeros(3))
        return unit

    def decode_controls(self, theta, z, active):
        theta = self._common.decode_controls(theta, z, active)
        low, high = self.ev_limits
        ev = low[1:] + z[10:12] * (high[1:] - low[1:])
        return theta.at[10:12].set(self.reset[10:12] * jnp.exp2(ev))


def prepare(theta, target, variant="T14"):
    """Matched and refitted destinations use the same four-knot interpolant."""
    if variant not in FAMILIES:
        raise ValueError("Unknown B14 placement")
    # The historical five-element Tone layout reserves target[1] for
    # Shadows. Discard it before computing any interval or tangent.
    target = jnp.asarray(target)
    if target.shape == (5,):
        target = target[jnp.array([0, 2, 3, 4])]
    if target.shape != (4,):
        raise ValueError("Expected Black, Midtones, White and Highlights")
    nits = jnp.stack((theta[10], tone.INPUT_WHITE_NITS, theta[11]))
    source = jnp.r_[0., 100. * tone._neutral_j(nits)]
    widths = jnp.diff(source)
    rates = jnp.diff(target) / widths
    a, b = widths[:2]
    mid = 3. * (a + b) / ((a + 2. * b) / rates[0] + (2. * a + b) / rates[1])
    slopes = jnp.stack((rates[0] * jnp.exp2(theta[alt_tone.SHADOW]),
                        mid * jnp.exp2(theta[alt_tone.FIT]),
                        jnp.sqrt(rates[1] * rates[2]), rates[2]))
    return source, target, rates, slopes


def remap(h, prepared, *, inverse=False):
    return b02_tone.remap(h, prepared, _RATIONAL, inverse=inverse)


def grade(theta, scene, *, design, inverse=False, display=False, knots=None):
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    curve = prepare(theta, knots[0], design.variant)
    color = b02_color.prepare(theta, curve, _RATIONAL, design.color, levels=design.saturation)
    color = color._replace(target=color.target.at[-1].set(REGIONAL_PEAK))

    def stage(token, theta, points, knots, design, *, inverse):
        if token == "T":
            return b02_tone.apply(theta, points, curve, _RATIONAL, inverse=inverse)
        return b02_model.advance(token, theta, points, knots, design, prepared=(curve, color),
                                 inverse=inverse)

    return f9_model.grade(theta, scene, design=design, display=display, inverse=inverse,
                          knots=knots, stage=stage)


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    rgb = grade(theta, scene, design=design, display=mode == "aces", knots=knots)
    return control_model.score_rgb(rgb, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


@dataclass(frozen=True)
class Backend:
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
