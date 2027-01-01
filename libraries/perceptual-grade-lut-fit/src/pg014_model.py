"""PG 0.1.4. Scene RGB compression at fixed J and hue, followed by Relative Chroma motion."""
from dataclasses import dataclass
from functools import cached_property, lru_cache, partial

import jax
import jax.numpy as jnp

from . import ok_model, pg012_chart as chart, pg014_spec as spec, stages
from .pg012_model import DENSITY, KNEE as PROTECTION, STRENGTH as COEFFICIENT
from .pg012_model import VIEW, calibration_sha256, capacity, enter, leave
from .pg013_model import prepare_stage


def coefficient(protection, travel):
    """Half travel maps M/B = 1.2 to the boundary. Full has infinite reach."""
    w = (1. - protection) * (1. - travel)
    return 1. - (w / (w + spec.REACH_SCALE * travel))**spec.COMPRESSION_POWER


def compression_reach(protection, a):
    """Fit a directly because da/dtravel vanishes at Full. Export the slider algebraically."""
    q = (1. - a)**(1. / spec.COMPRESSION_POWER)
    w = (1. - protection) * (1. - q)
    return w / (w + spec.REACH_SCALE * q)


def pack_output(theta):
    theta[COEFFICIENT] = coefficient(theta[PROTECTION], theta[COEFFICIENT])
    return theta


def shoulder(m, b, protection, a):
    p = spec.COMPRESSION_POWER
    start, width = protection * b, (1. - protection) * b
    excess = jnp.maximum(m - start, 0.)
    # Raise only a ratio in [0,1] to p. At zero capacity mask the divisor
    # before the fractional power so reverse-mode differentiation stays finite.
    inside = excess <= width
    small = jnp.where(inside, excess, width)
    ratio = small / stages._denominator(jnp.where(inside, width, excess))
    t = ratio**p
    base = jnp.where(inside, 1. + a * t, t + a)
    mapped = start + small / stages._denominator(base)**(1. / p)
    limited = jnp.where(a == 1., jnp.minimum(mapped, b), mapped)
    exact = jnp.where(a == 0., m, jnp.minimum(limited, m))
    # Keep the one-sided derivative at Off for the optimizer, including
    # when FP rounding would otherwise select the bypass branch.
    result = jax.lax.stop_gradient(exact) + (mapped - jax.lax.stop_gradient(mapped))
    return jnp.where(m <= start, m, result)


def compress(points, protection, density, travel, gamut="ap1"):
    """Apply scene compression to signed JMh triples using physical sliders."""
    return compress_coefficient(points, protection, density, coefficient(protection, travel), gamut)


def compress_coefficient(points, protection, density, a, gamut="ap1"):
    points = jnp.asarray(points, dtype=jnp.float64)
    j, ab = points[..., 0], points[..., 1:]
    m = stages._chroma(ab)
    hue = jnp.rad2deg(jnp.arctan2(ab[..., 1], jnp.where(m > 0., ab[..., 0], 1.)))
    boundary = partial(capacity, gamut=gamut)
    b = boundary(hue, j)
    u = shoulder(m, b, protection, a)
    zero_gain = jnp.where(a == 0., 1., 0.)
    return ok_model.move_relative_chroma(points, hue, m, b, protection*b, u, density, zero_gain, boundary)


@dataclass(frozen=True)
class Design(chart.Design):
    """Reuse open slider coordinates. The two Output slots now carry different physical units."""
    key = spec.MODEL
    variant = "pg014"
    compress = staticmethod(compress_coefficient)

    def names(self):
        names = list(super().names())
        names[PROTECTION], names[COEFFICIENT] = "protection", "compression_reach"
        return tuple(names)

    def pack(self, values):
        slots = {"protection": PROTECTION, "compression_reach": COEFFICIENT}
        return pack_output(ok_model.parameters(self, values, extra_slots=slots))

    def unpack(self, theta, mode):
        values = super().unpack(theta, mode)
        output = values["output"]
        if output is not None:
            output["compression_reach"] = compression_reach(output["protection"], output["compression_reach"])
        return values

    @cached_property
    def reset(self):
        theta = super().reset.copy()
        theta[PROTECTION] = spec.DEFAULTS["protection"]
        theta[COEFFICIENT] = coefficient(theta[PROTECTION], spec.DEFAULTS["compression_reach"])
        return theta

    @cached_property
    def origin(self):
        z = super().origin.copy()
        z[PROTECTION] = self.reset[PROTECTION] / spec.PROTECTION_MAX
        z[COEFFICIENT] = self.reset[COEFFICIENT]
        return z

    @cached_property
    def limits(self):
        limits = super().limits.copy()
        del limits["compression_strength"], limits["compression_knee"]
        limits.update({name: spec.LIMITS[name] for name in spec.OUTPUT_NAMES})
        return limits


@lru_cache(maxsize=1)
def design():
    return Design("jmh", spec.POSITIONS[:14], spec.BLACK_START, compensated_warp=True)


def decode(z, active, design):
    theta = chart.decode(z, active, design)
    for index, scale in ((PROTECTION, spec.PROTECTION_MAX), (COEFFICIENT, 1.)):
        theta = theta.at[index].set(jnp.where(active[index], z[index] * scale, design.reset[index]))
    return theta


def controls(d, theta, mode):
    values = chart.controls(d, theta, mode)
    output = {name: values.pop(name) for name in spec.OUTPUT_NAMES} if mode == "aces" else None
    return dict(grade=values, output=output)


grade = chart.grade
