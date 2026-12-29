"""Current T17 Grade with a fixed half-power shoulder on the shared density ray."""
from dataclasses import asdict, dataclass
from functools import cached_property

import jax.numpy as jnp
import numpy as np

from . import b16_model, b22_capacity, b22_spec, f9_model, linear
from .b16_model import Backend, decode, grade, predict, render


# B16 keeps the old Limit and Transition slots inactive in the shared vector.
STRENGTH, KNEE, _, _, DENSITY = b16_model.OUTPUT
OUTPUT = [STRENGTH, KNEE, DENSITY]
_DENSITY_RANGE = b22_spec.DENSITY_MAX - b22_spec.DENSITY_MIN


@dataclass(frozen=True)
class Design(b16_model.Design):
    path: str = "shared"

    def __post_init__(self):
        super().__post_init__()
        if self.path != "shared":
            raise ValueError("B22 uses Shared Path with density-ray capacity")

    @property
    def key(self):
        return "B22-T17-half-power-shared-ray"

    def fields(self):
        return dict(super().fields(), variant=self.variant, path=self.path, fixed_transition=True)

    @cached_property
    def origin(self):
        unit = super().origin.copy()
        unit[KNEE] = self.reset[KNEE] / b22_spec.KNEE_MAX
        unit[DENSITY] = -b22_spec.DENSITY_MIN / _DENSITY_RANGE
        return unit

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        ids = jnp.array([KNEE, DENSITY])
        sliders = jnp.stack((b22_spec.KNEE_MAX * z[KNEE], b22_spec.DENSITY_MIN + _DENSITY_RANGE * z[DENSITY]))
        return theta.at[ids].set(jnp.where(jnp.asarray(active)[ids], sliders, self.reset[[KNEE, DENSITY]]))

    def finish_chart(self, theta, points, knots):
        return b22_capacity.compress(points, theta[KNEE], theta[DENSITY], theta[STRENGTH])


def design():
    return Design(**asdict(b16_model.design("shared")))


def controls(d, theta, mode):
    """Publish actual T17 headings, EV offsets and the active Output controls."""
    values = f9_model.physical(theta, d)
    values[9:12] = np.log2(values[9:12] / d.reset[9:12])
    names = list(d.names())
    names[7:9] = linear.NAMES[7:9]
    names[9:12] = [name.removesuffix("_nits") + "_ev" for name in names[9:12]]
    opened = {names[i].replace("_color", "_saturation"): float(values[i]) for i in np.flatnonzero(d.mask("xyz"))}
    output = {names[i]: float(theta[i]) for i in OUTPUT if d.mask(mode)[i]}
    return dict(grade=opened, output=output or None)
