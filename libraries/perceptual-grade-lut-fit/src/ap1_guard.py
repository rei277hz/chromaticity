"""Decode the physical chart once, then apply forward RGB Output."""
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from color_tools.color_core import linear as color_linear
from color_tools.perceptual_grade_reference import appearance, OutputSettings, output_rgb
from . import chart, linear

_POWER = 1 / .42
_MATRIX = np.asarray(chart.CONES_TO_AP1)
GAMUTS = {"ap1": "ACEScg", "rec2020": "Linear Rec.2020", "rec709": "Linear Rec.709"}


@lru_cache(maxsize=3)
def gamut_matrix(gamut):
    """XYZ D65 to the selected linear RGB space, matching the DCTL generator."""
    space = GAMUTS[gamut]
    white = color_linear.SPACES[space][1]
    return np.asarray(color_linear.mm(color_linear.xyz_to_rgb(space),
                                      color_linear.bradford(color_linear.D65, white)))


def decode(physical_chart):
    """Decode physical Grade coordinates to signed native AP1."""
    response = chart.response_from_chart(jnp.asarray(physical_chart, dtype=jnp.float64))
    magnitude = jnp.abs(response)
    cones = jnp.sign(response) * (27.13 * magnitude / (400. - magnitude)) ** _POWER / chart.FL
    r, g, b = jnp.moveaxis(cones, -1, 0)
    return (g[..., None] + (r - g)[..., None] * _MATRIX[:, 0]
            + (b - g)[..., None] * _MATRIX[:, 2])


def reference_decode(physical_chart):
    state = chart.reference_state(np.asarray(physical_chart, dtype=np.float64))
    cones = appearance.expand_wire(appearance.response_from_state(state, chart.AW), chart.FL)
    return cones[..., 1:2] + (cones - cones[..., 1:2]) @ _MATRIX.T


def compress(rgb, thresholds, limits, roll_off):
    """Keep both branches differentiable even where the shoulder is dormant."""
    peak = jnp.max(rgb, axis=-1, keepdims=True)
    width, reach = 1. - jnp.asarray(thresholds), jnp.asarray(limits) - 1.
    active = ((peak > 0.) & (width > 0.) & (reach > 0.)
              & (rgb < peak * width) & (rgb > -peak * reach))
    w = jnp.where(active, width, 1.)
    ratio = jnp.where(active, rgb, 0.) / jnp.where(active, peak, 1.)
    excess = w - ratio
    # Avoid a singular derivative of x**p at x = 0 for p < 1.
    positive = active & (excess > 0.)
    excess = jnp.where(positive, excess, 1.)
    curve = 1. - (w / (w + reach)) ** roll_off
    shoulder = excess / (1. + curve * (excess / w) ** roll_off) ** (1. / roll_off)
    hard = jnp.maximum(rgb, 0.)
    return jnp.where(positive, jnp.maximum(hard, peak * (w - shoulder)), hard)


def apply(physical_chart, gamut="ap1", thresholds=(.8, .8, .8),
          limits=(1., 1., 1.), roll_off=1.2):
    ap1 = decode(physical_chart)
    if gamut == "ap1":
        return compress(ap1, thresholds, limits, roll_off)
    transform = gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65
    rgb = ap1 @ transform.T
    mapped = compress(rgb, thresholds, limits, roll_off)
    return ap1 + (mapped - rgb) @ np.linalg.inv(transform).T


def reference_apply(physical_chart, gamut="ap1", thresholds=(.8, .8, .8),
                    limits=(1., 1., 1.), roll_off=1.2):
    ap1 = reference_decode(physical_chart)
    settings = OutputSettings(True, gamut, *thresholds, *limits, roll_off)
    if gamut == "ap1":
        return output_rgb(ap1, settings)
    transform = gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65
    return output_rgb(ap1 @ transform.T, settings) @ np.linalg.inv(transform).T
