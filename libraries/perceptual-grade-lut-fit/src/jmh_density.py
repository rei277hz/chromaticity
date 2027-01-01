"""Study-only Warp ray compensation in the signed JMh chart."""
from dataclasses import dataclass


import jax
import jax.numpy as jnp
import numpy as np

from . import linear, pg01_reference as original, pg012_reference as ref, pg012_model as model
from . import pg012_spec as spec, warp_pipeline


VARIANTS = ("current", "linear", "quadratic", "combined")
# Two directions, two strengths. The same controls drive calibration and review.
AMOUNTS = {"radial_density": ((-25., -60.), (25., 75.)),
           "midpoint_density": ((-.25, -.75), (.25, .75))}


def edits():
    for field, steps in AMOUNTS.items():
        for i in range(6):
            for amounts in steps:
                yield spec.warp_name(field, i), amounts


@dataclass(frozen=True)
class Trial(model.Design):
    variant: str
    coefficients: tuple

    def __post_init__(self):
        super().__post_init__()
        a, b = self.coefficients
        if (self.variant not in VARIANTS or not np.isfinite([a, b]).all() or min(a, b) < 0.
                or (a and self.variant in ("quadratic", "current"))
                or (b and self.variant in ("linear", "current"))):
            raise ValueError("Invalid Warp compensation")

    @property
    def key(self):
        return "JMh Warp Density / " + self.variant

    def fields(self):
        return dict(super().fields(), base=spec.MODEL, coefficients=list(self.coefficients))


def design(calibration, name):
    base = model.design()
    return Trial(base.space, base.layout, name, tuple(calibration["coefficients"][name]))


def radius(q):
    m2 = q[..., 1]**2 + q[..., 2]**2
    return jnp.where(m2 > 0., jnp.sqrt(jnp.where(m2 > 0., m2, 1.)), 0.)


def compensate(q, moved, coefficients):
    """Solve Q*s² + L*s = E. Only the common ray length changes.

    In reverse, the native Warp has already recovered the source hue
    and applied the reciprocal density gain. The same positive root works.
    """
    a, b = coefficients
    m, n = radius(q), radius(moved)
    j2 = q[..., 0]**2
    energy = j2 + m * (a + b * m)
    quadratic = j2 + b * n**2
    # A zero invariant means black, or the uncompensated J=0 plane.
    # Divide by sqrt(E) before forming the discriminant for float32.
    active = energy > 0.
    r = jnp.sqrt(jnp.where(active, energy, 1.))
    half = .5 * a * n / r
    gain = r / (jnp.sqrt(jnp.where(active, quadratic + half**2, 1.)) + half)
    gain = jnp.where(active, gain, 1.)
    # Preserve exact reset without removing the derivative with respect to Density.
    gain += jax.lax.stop_gradient(jnp.where(m == n, 1. - gain, 0.))
    return moved * gain[..., None]


def grade(theta, scene, *, design, display=False, inverse=False):
    """Use every standard PG 0.1.2 stage unmodified, wrapping only X."""
    if display and inverse:
        raise ValueError("Output is forward only")
    theta = jnp.asarray(theta)
    step = model.prepare_stage(theta, design)
    q = model.enter(scene if inverse else scene @ linear.ap1_matrix(theta, design.linear_axes).T)
    for token in reversed(design.order) if inverse else design.order:
        moved = step(token, q, inverse=inverse)
        if token == "X" and design.variant != "current":
            moved = compensate(q, moved, design.coefficients)
        q = moved
    if display:
        q = model.compress(q, theta[model.KNEE], theta[model.DENSITY], theta[model.STRENGTH])
    rgb = model.leave(q)
    return warp_pipeline.undo_linear(theta, rgb, design.linear_axes) if inverse else rgb


@jax.jit
def native(q, theta):
    return model.prepare_stage(theta, ref.DESIGN)("X", q, inverse=False)


@jax.jit
def reference(scene, theta):
    return original.model.grade(theta, scene, design=original.DESIGN)


@jax.jit
def edit(scene, theta, coefficients):
    """Density-only path for photographic previews. Checked against the full Grade."""
    q = model.enter(scene)
    return model.leave(compensate(q, native(q, theta), coefficients))
