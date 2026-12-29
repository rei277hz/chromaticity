"""B13 Tone families with fixed B12-001 Appearance and open AP1 Capacity."""
from dataclasses import dataclass
from functools import cached_property, partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, b02_color, b02_model, b02_tone, b12_capacity, b12_model
from . import control_density, control_landmarks, control_model, control_toning, f9_model, tone
from .b12_model import decode


FAMILIES = {"T12": 12, "T9": 9, "T13": 13, "T12_C2": 13}
REGIONAL_PEAK = 127.26203107128542
TARGETS = (0, 1, 7)
LOW = np.array([.00125, .1, 203.6])
HIGH = np.array([50., 202.4, 10000.])
# Reuse inactive B12 vector slots, preserving all open Grade indices.
_STRENGTH, _KNEE, _DENSITY = b12_model.COMPRESSION
_LIMIT, _TRANSITION = control_density.OUTPUT.start, control_density.OUTPUT.start + 1
OUTPUT = [_STRENGTH, _KNEE, _LIMIT, _TRANSITION, _DENSITY]
OUTPUT_NAMES = ("compression_strength", "compression_knee", "compression_limit",
                "compression_transition", "compression_density")
_GAP = 1.e-5


def limits(nits):
    """Intersection of the EV boxes. Reserve a feasible Midtones at maximum Shadows."""
    nits = np.asarray(nits)
    low = np.log2(LOW / nits).max(axis=0)
    high = np.log2(HIGH / nits).min(axis=0)
    maximum = control_landmarks.neutral(nits[:, 1] * np.exp2(high[1])) - .1
    high[0] = min(high[0], np.log2(control_toning.nits(maximum) / nits[:, 0]).min())
    if not (np.all(low < 0.) and np.all(high > 0.)):
        raise ValueError("Shared EV limits must contain reset")
    return low, high


def mid_floor(nits, shadows):
    """Minimum Midtones EV at the chosen Shadows EV, for every family."""
    nits = jnp.asarray(nits)
    j = tone._neutral_j(nits[:, 0] * jnp.exp2(shadows))
    return jnp.max(jnp.log2(tone._nits_from_j(j + .001) / nits[:, 1]))


@dataclass(frozen=True)
class Design(b12_model.Design):
    variant: str = "T12"
    shared_nits: tuple = ()
    fixed_transition: bool = False

    @property
    def key(self):
        return "B13-" + self.variant

    def mask(self, mode):
        active = super().mask("xyz")
        if mode == "aces":
            active[OUTPUT] = True
            active[_TRANSITION] = not self.fixed_transition
        return active

    def names(self):
        names = list(super().names())
        for i, label in zip(OUTPUT, OUTPUT_NAMES, strict=True):
            names[i] = label
        return tuple(names)

    @cached_property
    def reset(self):
        theta = super().reset.copy()
        theta[OUTPUT] = 0., .65, 1., 1., 0.
        return theta

    @cached_property
    def ev_limits(self):
        return limits(self.shared_nits)

    @cached_property
    def origin(self):
        unit = super().origin.copy()
        unit[OUTPUT] = 0., .65 / (1. - _GAP), (1. - _GAP) / (2. - _GAP), 1., .5
        if self.shared_nits:
            unit[9:12] = self.input_units(np.zeros(3))
        return unit

    def input_units(self, ev):
        low, high = self.ev_limits
        low = low.copy()
        ev = np.clip(ev, low, high)
        low[1] = max(low[1], float(mid_floor(self.shared_nits, ev[0])))
        return np.clip((ev - low) / (high - low), 0., 1.)

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        if self.shared_nits:
            low, high = map(jnp.asarray, self.ev_limits)
            ev = low + z[9:12] * (high - low)
            floor = jnp.maximum(low[1], mid_floor(self.shared_nits, ev[0]))
            ev = ev.at[1].set(floor + z[10] * (high[1] - floor))
            theta = theta.at[9:12].set(self.reset[9:12] * jnp.exp2(ev))
        limit = _GAP + (2. - _GAP) * z[_LIMIT]
        knee = z[_KNEE] * (limit - _GAP)
        output = jnp.stack((z[_STRENGTH], knee, limit, z[_TRANSITION], 2. * z[_DENSITY] - 1.))
        ids = jnp.array(OUTPUT)
        return theta.at[ids].set(jnp.where(jnp.asarray(active)[ids], output, self.reset[OUTPUT]))

    def finish_chart(self, theta, points, knots):
        strength, knee, limit, transition, density = theta[jnp.array(OUTPUT)]
        slope = .9 * density / jnp.maximum(.45, knee)
        return b12_capacity.compress(points, strength, knee, limit, transition, slope, knots[2][0])


def prepare(theta, target, variant):
    return b02_tone.prepare(theta, target, FAMILIES[variant], geometric_white=variant == "T12_C2")


def grade(theta, scene, *, design, inverse=False, display=False, knots=None):
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    family = FAMILIES[design.variant]
    curve = prepare(theta, knots[0], design.variant)
    color = b02_color.prepare(theta, curve, family, design.color, levels=design.saturation)
    color = color._replace(target=color.target.at[-1].set(REGIONAL_PEAK))

    def stage(token, theta, points, knots, design, *, inverse):
        if token == "T":
            return b02_tone.apply(theta, points, curve, family, inverse=inverse)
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
