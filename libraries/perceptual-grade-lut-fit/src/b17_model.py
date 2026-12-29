"""Frozen T17 open Grade with a selectable bounded Output shoulder."""
from dataclasses import asdict, dataclass
from functools import cached_property

import jax.numpy as jnp

from . import b16_model, b17_capacity
from .b16_model import Backend, OUTPUT, decode, grade, predict, render
from .b17_capacity import EDGE_MIN, EDGE_MAX, KNEE_MAX, MODELS, PATHS


# Reuse the existing optimizer vector without moving any open Grade coordinate.
EDGE, KNEE, SHAPE, UNUSED, DENSITY = OUTPUT


@dataclass(frozen=True)
class Design(b16_model.Design):
    model: str = "A"

    def __post_init__(self):
        super().__post_init__()
        if self.model not in MODELS or self.path not in PATHS:
            raise ValueError("Invalid B17 compression model or Density path")

    @property
    def key(self):
        return f"B17-{self.model}-{self.path}"

    def names(self):
        names = list(super().names())
        names[EDGE], names[SHAPE] = "compression_edge", "compression_shape"
        return tuple(names)

    def mask(self, mode):
        active = super().mask(mode)
        active[SHAPE] = mode == "aces" and self.model in ("C", "D")
        return active

    @cached_property
    def reset(self):
        theta = super().reset.copy()
        theta[OUTPUT] = .25, .65, 0., 1., 0.
        return theta

    @cached_property
    def origin(self):
        z = super().origin.copy()
        z[OUTPUT] = (.25 - EDGE_MIN) / (EDGE_MAX - EDGE_MIN), .65 / KNEE_MAX, .5, 1., .5
        return z

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        output = jnp.stack((EDGE_MIN + (EDGE_MAX - EDGE_MIN) * z[EDGE], KNEE_MAX * z[KNEE],
                            2. * z[SHAPE] - 1., 1., 2. * z[DENSITY] - 1.))
        ids = jnp.array(OUTPUT)
        return theta.at[ids].set(jnp.where(jnp.asarray(active)[ids], output, self.reset[OUTPUT]))

    def finish_chart(self, theta, points, knots):
        return b17_capacity.compress(points, theta[KNEE], theta[EDGE], theta[SHAPE], theta[DENSITY],
                                     knots[2][0], self.model, self.path)


def design(model, path):
    return Design(**asdict(b16_model.design(path)), model=model)
