"""Fit-only study of five common landmarks, one shadow join and Warp exposure."""
from dataclasses import asdict, dataclass
from functools import cached_property, partial
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import control_landmarks as model, control_toning as parent, full


STARTS = 32
FULL_FIT = {"solver": "scaled", "max_iterations": 250}
PREVIOUS_ROWS = (0, 1, 2, 3, 16, 17, 18, 19)
CURVES = ("current", "gentle", "steep", "gaussian", "smoothstep")
EXPONENT = model.RISES.start + 3
POWER_MIN, POWER_MAX = 1.25, 6.
UPPER_J = 100.
TONE = tuple(map(float, model.neutral(203. * np.exp2([-8., -2.5]))))
TONING = tuple(map(float, model.neutral(203. * np.exp2([-6.5, -3.5, -2.]))))
PARENT = model.PARENT


def weight(points, half, curve, power=2.):
    """Exposure fraction at raw C/|J_A|. Mask singular powers before differentiation."""
    scale = jnp.max(jnp.abs(points), axis=-1)
    j, a, b = jnp.moveaxis(points / jnp.where(scale > 0., scale, 1.)[..., None], -1, 0)
    c2 = a * a + b * b
    h2 = (half * j)**2
    if curve == "current":
        return c2 / jnp.where(c2 > 0., c2 + h2, 1.)
    if curve == "steep":
        return c2**2 / jnp.where(c2 > 0., c2**2 + h2**2, 1.)
    if curve in ("gentle", "variable"):
        exponent = .75 if curve == "gentle" else power * .5
        c = jnp.where(c2 > 0., c2, 1.)**exponent
        h = jnp.where(h2 > 0., h2, 1.)**exponent
        w = c / (c + h)
    elif curve in ("gaussian", "smoothstep"):
        # Above x = 8 both responses round to one in binary64.
        small = c2 < 64. * h2
        ratio = jnp.where(small, c2 / jnp.where(small, h2, 1.), 64.)
        if curve == "gaussian":
            w = -jnp.expm1(-np.log(2.) * ratio)
        else:
            t = jnp.clip(jnp.sqrt(jnp.maximum(ratio, .25)) - .5, 0., 1.)
            w = t**2 * (3. - 2. * t)
    else:
        raise ValueError(f"Unknown neutral protection curve {curve}")
    return jnp.where(c2 > 0., jnp.where(h2 > 0., w, 1.), 0.)


@dataclass(frozen=True)
class Design:
    curve: str
    transition: float | None = None
    grid: str = "baseline"
    tone: tuple = TONE
    toning: tuple = TONING
    slope_shape: float = 1.

    def __post_init__(self):
        if self.slope_shape not in (.5, 1., 2.):
            raise ValueError("Unknown shadow slope shape")
        if self.curve not in (*CURVES, "variable") or self.grid not in ("baseline", "continuous", "rounded"):
            raise ValueError("Unknown protection curve or landmark grid")
        if self.transition is not None and not 1. <= self.transition <= UPPER_J:
            raise ValueError("Shadow Slope Transition must be in [1, 100]")
        if self.grid == "baseline" and (self.tone != TONE or self.toning != TONING):
            raise ValueError("The baseline must use the original five locations")
        if len(self.toning) != 3 or len(self.tone) != 2:
            raise ValueError("Expected two Tone and three Toning locations")
        # Constructing the landmark model validates the ordered domains.
        self.landmarks

    @cached_property
    def landmarks(self):
        return model.Design(layout="toning3", tone_pair=self.tone, toning_pair=self.toning[::2],
                            extra_toning=self.toning[1], rounded=self.grid != "continuous")

    @property
    def key(self):
        suffix = "free" if self.free else "j" + str(float(self.transition)).replace(".", "_")
        key = f"{self.curve}-{self.grid}-{suffix}"
        return key if self.slope_shape == 1. else key + f"-b{self.slope_shape:g}".replace(".", "_")

    @property
    def free(self):
        return self.transition is None

    def fields(self):
        fields = {**asdict(self), "tone": list(self.tone), "toning": list(self.toning)}
        if self.slope_shape == 1.:
            del fields["slope_shape"]
        return fields

    @classmethod
    def read(cls, fields):
        return cls(**{**fields, "tone": tuple(fields["tone"]), "toning": tuple(fields["toning"])})

    @cached_property
    def reset(self):
        theta = self.landmarks.reset.copy()
        if not self.free:
            theta[model.TRANSITION] = self.transition
        if self.curve == "variable":
            theta[EXPONENT] = 2.
        return theta

    @cached_property
    def origin(self):
        z = self.landmarks.origin.copy()
        z[model.TRANSITION] = np.log(self.reset[model.TRANSITION]) / np.log(UPPER_J)
        if self.curve == "variable":
            z[EXPONENT] = (2. - POWER_MIN) / (POWER_MAX - POWER_MIN)
        return z

    def names(self):
        names = list(self.landmarks.names())
        if self.curve == "variable":
            names[EXPONENT] = "warp_protection_exponent"
        return tuple(names)

    def mask(self, mode):
        active = self.landmarks.mask(mode)
        active[model.TRANSITION] = self.free
        active[EXPONENT] = self.curve == "variable"
        return active

    def count(self, mode):
        return int(self.mask(mode).sum()) - int(self.free)

    def start(self, mode, point):
        z = self.landmarks.start(mode, point)
        z[[model.TRANSITION, EXPONENT]] = self.origin[[model.TRANSITION, EXPONENT]]
        return z


BASELINE = Design("current")
INITIAL = tuple((Design(curve, j),) for j in (None, model.RESET_J) for curve in CURVES) + (
    (Design("variable", model.RESET_J),),)


def decode(z, active, design):
    theta = model.decode(z, active, design.landmarks, transition_upper=UPPER_J)
    if design.free:
        # Keep the endpoint exact even if exp(log(100)) rounds upward.
        j = theta[model.TRANSITION]
        theta = theta.at[model.TRANSITION].set(j + jax.lax.stop_gradient(jnp.minimum(j, UPPER_J) - j))
    else:
        theta = theta.at[model.TRANSITION].set(design.transition)
    if design.curve == "variable":
        theta = theta.at[EXPONENT].set(POWER_MIN + (POWER_MAX - POWER_MIN) * z[EXPONENT])
    return theta


def protection(theta, design):
    if design.curve == "current":
        return None
    return partial(weight, half=theta[full.WARP.stop - 1], curve=design.curve, power=theta[EXPONENT])


def incoming(theta, scene, design):
    return model.incoming(theta, scene, design.landmarks, protection=protection(theta, design))


def predict(theta, scene, *, mode, design):
    colored = model.tint(incoming(theta, scene, design), theta, design.landmarks)
    return parent.finish(theta, colored, mode, shadow=theta[model.TRANSITION], shape=design.slope_shape)


render = jax.jit(predict, static_argnames=("mode", "design"))


if __name__ == "__main__":
    from . import control_convergence, control_protection, control_toning_search
    control_toning_search.main(control_protection, run_search=control_convergence.run_search)
