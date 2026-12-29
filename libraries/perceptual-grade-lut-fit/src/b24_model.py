"""T17 open Grade with the forward-only C2 positive RGB split."""
from dataclasses import asdict, dataclass
from functools import cached_property

import jax
import jax.numpy as jnp

from . import b22_model, b24_capacity, control_model
from .b22_model import DENSITY, KNEE, OUTPUT, STRENGTH, controls, decode
from .b24_capacity import DENSITY_MAX, DENSITY_MIN, KNEE_MAX, RAY_STEPS


CODE = "B24-C2-T17-positive-rgb-split"
_DENSITY_RANGE = DENSITY_MAX - DENSITY_MIN


@dataclass(frozen=True)
class Design(b22_model.Design):
    @property
    def key(self):
        return CODE

    @cached_property
    def origin(self):
        unit = super().origin.copy()
        unit[DENSITY] = -DENSITY_MIN / _DENSITY_RANGE
        return unit

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        density = DENSITY_MIN + _DENSITY_RANGE * z[DENSITY]
        return theta.at[DENSITY].set(jnp.where(active[DENSITY], density, self.reset[DENSITY]))

    def finish_chart(self, theta, points, knots):
        raise ValueError("C2 Output must follow the open Grade in linear RGB")


def design():
    return Design(**asdict(b22_model.design()))


def grade(theta, scene, *, design, inverse=False, display=False, knots=None, gamut="ap1"):
    if inverse and display:
        raise ValueError("Node Output has no unique inverse")
    rgb = b22_model.grade(theta, scene, design=design, inverse=inverse, knots=knots)
    if display:
        rgb = b24_capacity.compress(rgb, theta[STRENGTH], theta[KNEE], theta[DENSITY], gamut)
    return rgb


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
