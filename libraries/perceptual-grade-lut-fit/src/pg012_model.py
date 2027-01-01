"""The fixed PG 0.1.2 Grade and its forward-only Relative Chroma Output.

All working coordinates are signed J, M cos h and M sin h. The optimizer
keeps its existing physical nit coordinates. Only the slider interface
uses Toe Lift in opposite-sign EV.
"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files

import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_order_knots, alt_tone, alt_toning, b02_color, b16_cone, f9_model, linear
from . import ok_jmh, ok_model, pg01_model, pg012_spec as spec, warp_kernels, warp_pipeline
from .ok_jmh import enter, leave
from .ok_model import decode
from .pg01_model import CONTRAST, DENSITY, KNEE, STRENGTH, VIEW


_LAYOUT = (*spec.TONE_J, *spec.TONING_J[:3], spec.TONING_J[-1], spec.BLACK_ENDPOINT,
           spec.SATURATION_PIVOT, *spec.SATURATION[:4], spec.REGIONAL_PEAK)


@dataclass(frozen=True)
class Design(ok_model.Design):
    """Fixed landmarks in the matrix solver's native chart coordinates."""
    saturation = spec.SATURATION
    saturation_pivot = spec.SATURATION_PIVOT
    regional_peak = spec.REGIONAL_PEAK

    @property
    def key(self):
        return spec.MODEL

    @property
    def limits(self):
        return spec.LIMITS

    def mask(self, mode):
        active = super().mask(mode)
        active[alt_tone.SHADOW] = False
        return active


@lru_cache(maxsize=1)
def design():
    return Design("jmh", _LAYOUT)


def controls(d, theta, mode):
    """Expose only active controls. A positive Toe Lift reduces the input nits."""
    values = pg01_model.controls(d, theta, mode)
    grade = values["grade"]
    grade["toe_lift_ev"] = -grade.pop("input_low_midtones_ev")
    # Absorb endpoint roundoff from converting a recovered nit value to stops.
    for name in ("toe_lift_ev", "input_midtones_ev", "input_highlights_ev", "merged_black_level"):
        lo, hi = spec.LIMITS[name]
        if not lo - 1.e-10 <= grade[name] <= hi + 1.e-10:
            raise ValueError(f"Unrepresentable {name}")
        grade[name] = min(hi, max(lo, grade[name]))
    return values


def calibration_sha256():
    return sha256(files(__package__).joinpath("pg012_capacity.npy").read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def tables():
    with files(__package__).joinpath("pg012_capacity.npy").open("rb") as stream:
        table = np.load(stream, allow_pickle=False)
    if (table.shape != (3, 33, 99) or table.dtype != np.float32
            or not np.all(np.isfinite(table) & (table > 0.))):
        raise ValueError("Invalid PG 0.1.2 JMh capacity tables")
    table.flags.writeable = False
    return table


def capacity(hue, light, gamut="ap1"):
    """Direct lookup in the precomputed native M/radius boundary."""
    table = jnp.asarray(tables()[b16_cone.GAMUTS.index(gamut)], dtype=jnp.float64)
    radius = jnp.abs(ok_jmh._radius(jnp.asarray(light, dtype=jnp.float64)))
    return radius * b16_cone._ratio(table, jnp.asarray(hue, dtype=jnp.float64), radius / (radius + .5), jnp)


def compress(points, knee, density, strength, gamut="ap1"):
    return ok_model.relative_chroma(points, knee, density, strength, lambda h, j: capacity(h, j, gamut))


def prepare(theta, target, *, neutral=ok_jmh.neutral):
    """Rational quadratic spline. Toe Lift moves the low input and its tangent only."""
    x, m, peak = neutral(theta[9:12])
    source = jnp.stack((0., x, m, 100., peak))
    rates = jnp.diff(target) / jnp.diff(source)
    y, Y = target[1:3]
    u, u0 = x / m, y / Y
    t = jnp.maximum(0., (u0 - u) / (u0 + u))
    base = (1. / (1. - u0) - .875 * u0) * (.125 + u0) / (.125 + u)
    low = (Y - y) / m * (base * (1. + t * t) + .875 * u)
    # The Midtones tangent uses the neutral low width, independent of Toe.
    a, b = (1. - u0) * m, 100. - m
    mid = 3. * (a + b) / ((a + 2. * b) / (Y / m) + (2. * a + b) / rates[2])
    white = jnp.sqrt(rates[2] * rates[3]) * jnp.exp2(theta[CONTRAST])
    slopes = jnp.stack((rates[0], low, mid * jnp.exp2(theta[alt_tone.FIT]), white, rates[3]))
    return source, target, rates, slopes


def density(law, anchors, i, t):
    """Evaluate both half-segments relative to the same midpoint under float32 fusion."""
    if law != ("linear", "knots", "fixed"):
        raise ValueError("Unexpected Warp Density law")
    gains = 1. + .01 * anchors[:, 1]
    right = jnp.roll(gains, -1)
    center = (jnp.sqrt(gains * right) * jnp.exp2(anchors[:, 3]))[i]
    x = 2. * t - 1.
    return center + jnp.maximum(-x, 0.) * (gains[i] - center) + jnp.maximum(x, 0.) * (right[i] - center)


def prepare_stage(theta, design):
    """Prepare a single set of controls shared by isolated stages and full Grades."""
    knots = alt_order_knots.knots(design.locations)
    curve = prepare(theta, knots[0])
    # In this layout Tone and regional saturation both peak at 1000 nits.
    regional = b02_color._Smooth(knots[0], jnp.asarray(spec.SATURATION),
                                 jnp.stack((theta[design.regional_indices[0]], 0.,
                                            theta[design.regional_indices[1]])))
    effective = f9_model.settings(theta, knots, design)
    level = effective[alt_black.LEVEL]

    def stage(token, points, *, inverse):
        if token == "X":
            return ok_model._native_warp(effective, points, inverse, density)
        if token == "T":
            return ok_model._native_tone(points, curve, inverse)
        if token == "F":
            # J=0 can carry nonzero M. Use the same shadow gain as on either side.
            stops = b02_color.amount(jnp.abs(points[..., 0]), regional)
            gain = jnp.exp2(-stops if inverse else stops)
            return jnp.concatenate((points[..., :1], points[..., 1:] * gain[..., None]), axis=-1)
        if token == "B":
            j = f9_model.black_j(design, points[..., 0], level, spec.black_endpoint(level), 0., inverse=inverse)
            return jnp.concatenate((j[..., None], points[..., 1:]), axis=-1)
        if token == "N":
            return alt_toning.apply(("tint-smooth", "tint-linear-tail"), effective, points,
                                    inverse=inverse, knots=knots[1])
        if token == "S":
            return pg01_model._global_saturation(effective, points, spec.SATURATION_PIVOT, inverse)
        if token == "E":
            return warp_kernels.apply(token, effective, points, design.choice, inverse=inverse)
        raise ValueError(f"Unknown PG 0.1.2 stage {token}")

    return stage


def grade(theta, scene, *, design, display=False, inverse=False):
    if display and inverse:
        raise ValueError("Output is forward only")
    theta = jnp.asarray(theta)
    step = prepare_stage(theta, design)
    rgb = jnp.asarray(scene)
    points = enter(rgb if inverse else rgb @ linear.ap1_matrix(theta, design.linear_axes).T)
    for token in reversed(design.order) if inverse else design.order:
        points = step(token, points, inverse=inverse)
    if display:
        points = compress(points, theta[KNEE], theta[DENSITY], theta[STRENGTH])
    rgb = leave(points)
    return warp_pipeline.undo_linear(theta, rgb, design.linear_axes) if inverse else rgb
