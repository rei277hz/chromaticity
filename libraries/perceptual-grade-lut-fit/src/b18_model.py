"""B16 Original Lightness with adjustable shoulder shape before ACES rendering."""
from dataclasses import asdict, dataclass
from functools import cached_property

import jax.numpy as jnp

from . import b16_capacity, b16_model, b17_capacity
from .b16_model import Backend, OUTPUT, decode, grade, predict, render


SHAPES = ("power", "pivot", "tail")
ARMS = (*SHAPES, "full", "off")
STRENGTH, KNEE, SHAPE, UNUSED, DENSITY = OUTPUT


def compress(points, strength, knee, shape, density, shadow, family, gamut="ap1"):
    """Bend only the full-strength target. Density follows the blended change."""
    if family == "power":
        # B17 A with p = 0.5 * 2^(2 Shape). Its retention at x=1 is 2^(-1/p).
        edge = jnp.exp2(-2. * jnp.exp2(-2. * shape))
        model = "A"
    elif family in ("pivot", "tail"):
        edge = .25
        model = "C" if family == "pivot" else "D"
    else:
        raise ValueError(f"Unknown B18 shoulder {family}")

    def bend(chroma, start, excess, width):
        retained = b17_capacity.shoulder(excess, width, edge, shape, model)
        flat = (1. - strength) * chroma + strength * (start + retained)
        return flat, strength * (excess - retained)

    return b16_capacity.apply_shoulder(points, knee, density, shadow, "original", gamut, bend)


@dataclass(frozen=True)
class Design(b16_model.Design):
    bend: str = "power"

    def __post_init__(self):
        super().__post_init__()
        if self.path != "original" or self.bend not in ARMS:
            raise ValueError("B18 needs a known shoulder and Original Lightness")

    @property
    def key(self):
        return "B18-" + self.bend

    def names(self):
        names = list(super().names())
        names[SHAPE] = "compression_shape"
        return tuple(names)

    def mask(self, mode):
        active = super().mask(mode)
        if mode == "aces":
            if self.bend == "off":
                active[OUTPUT] = False
            elif self.bend == "full":
                active[STRENGTH] = False
            else:
                active[SHAPE] = True
        return active

    @cached_property
    def reset(self):
        theta = super().reset.copy()
        theta[STRENGTH] = float(self.bend == "full")
        theta[SHAPE] = 0.
        return theta

    @cached_property
    def origin(self):
        unit = super().origin.copy()
        unit[STRENGTH] = self.reset[STRENGTH]
        unit[SHAPE] = .5
        return unit

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        # B13 used the shape coordinate for a variable limit. In B18 the
        # knee is independent, even when the shape coordinate is inactive.
        ids = jnp.array([KNEE, SHAPE])
        sliders = jnp.stack((b17_capacity.KNEE_MAX * z[KNEE], 2. * z[SHAPE] - 1.))
        return theta.at[ids].set(jnp.where(jnp.asarray(active)[ids], sliders, self.reset[[KNEE, SHAPE]]))

    def finish_chart(self, theta, points, knots):
        if self.bend == "off":
            return points
        if self.bend == "full":
            return super().finish_chart(theta, points, knots)
        return compress(points, theta[STRENGTH], theta[KNEE], theta[SHAPE], theta[DENSITY],
                        knots[2][0], self.bend)


def design(family):
    return Design(**asdict(b16_model.design("original")), bend=family)
