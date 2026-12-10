"""Grade's open grading chart, physical export chart and final-energy H–K repair.

All chart triples carry signed achromatic lightness J_A and the two Cartesian
opponent coordinates. Reconstruct H only for reference calls and the repair.
"""
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_core.model import hk_guard as reference_guard
from color_tools.perceptual_grade_reference import Model
from color_tools.perceptual_grade_reference import appearance, responses
from color_tools.perceptual_grade_reference.responses import GAMMA, HK, INVERSE

from .metric import _eccentricity


@lru_cache(maxsize=1)
def reference_model():
    return Model()


FL, AW = appearance.response_constants(203.)
CONES_TO_AP1 = reference_model().native_matrix
_AP1_TO_CONES = np.linalg.inv(CONES_TO_AP1)
# Limiting Cartesian derivatives at a neutral use the approach from hue zero.
_E0 = 1. - .0582 - .0258 - .1347 + .0289
_E_PRIME0 = -.1475 - 2 * .0308 + 3 * .0385 + 4 * .0096


def _signed_power(x, exponent):
    # Use zero sensitivity at the zero argument of a signed fractional power.
    magnitude = jnp.where(x == 0., 1., jnp.abs(x))
    return jnp.sign(x) * magnitude ** exponent


def _opponent_scale(ab, *, inverse):
    """Scale (a,b) by the eccentricity, or its inverse, with a neutral tangent."""
    a, b = ab[..., 0], ab[..., 1]
    chromatic = (a != 0.) | (b != 0.)
    radius = jnp.sqrt(jnp.where(chromatic, a * a + b * b, 1.))
    cos = jnp.where(chromatic, a / radius, 1.)
    sin = b / radius
    factor = 1204. / AW * _eccentricity(cos, sin)
    cross = (1204. / AW) * _E_PRIME0
    if inverse:
        factor = 1. / factor
        cross = -cross / ((1204. / AW) * _E0) ** 2
    return jnp.stack((factor * a + jnp.where(chromatic, 0., cross * b), factor * b), axis=-1)


def _chart_from_response(response):
    r, g, b = jnp.moveaxis(response, -1, 0)
    ja = 100. * _signed_power((2. * r + g + .05 * b) / AW, GAMMA)
    axes = jnp.stack(((r - g) + (b - g) / 11., ((r - b) + (g - b)) / 9.), axis=-1)
    return jnp.concatenate((ja[..., None], _opponent_scale(axes, inverse=False)), axis=-1)


def opponent_response(ab):
    """Three additive response components for the Cartesian opponent pair."""
    return _opponent_scale(ab, inverse=True) @ INVERSE[:, 1:].T


def neutral_response(ja):
    return (AW / 3.05) * _signed_power(ja / 100., 1. / GAMMA)


def response_from_chart(chart):
    return neutral_response(chart[..., 0])[..., None] + opponent_response(chart[..., 1:])


def enter(graded_ap1):
    """Encode signed linear ACEScg into the opened Grade chart."""
    rgb = jnp.asarray(graded_ap1, dtype=jnp.float64)
    gray = rgb[..., 1:2]
    cones = gray + (rgb - gray) @ _AP1_TO_CONES.T
    p = (FL * jnp.where(cones == 0., 1., jnp.abs(cones))) ** .42
    # For physical responses above 200, opening 400*p/(27.13+p) gives
    # 100*(1+p/27.13) directly, avoiding cancellation near the pole at 400.
    magnitude = jnp.where(p <= 27.13, 400. * p / (27.13 + p), 100. * (1. + p / 27.13))
    return _chart_from_response(jnp.sign(cones) * magnitude)


def close(opened_chart):
    """Fold outer responses back inside the physical cone-response pole."""
    response = response_from_chart(opened_chart)
    mag = jnp.abs(response)
    tail = jnp.copysign(400. - 40000. / jnp.maximum(mag, 200.), response)
    closed = _chart_from_response(jnp.where(mag > 200., tail, response))
    return jnp.where(jnp.any(mag > 200., axis=-1, keepdims=True), closed, opened_chart)


def hk_guard(physical_chart):
    """Export repair with the incoming physical energy as its knee reference."""
    ja = physical_chart[..., 0]
    ab = physical_chart[..., 1:]
    negative_chromatic = (ja < 0.) & jnp.any(ab != 0., axis=-1)
    # Positive energy meets the guard knee. All active repairs have negative
    # energy, a zero knee and a nonnegative requested H. Give inactive rows
    # regular temporary values to keep their dormant square roots finite.
    chroma = jnp.sqrt(jnp.where(negative_chromatic, jnp.sum(ab * ab, axis=-1), 1.))
    base = jnp.sqrt(HK * chroma)
    m = jnp.hypot(ja, base)
    h = 2. * base - m
    energy = -ja * ja
    u = energy / (m + base)
    deficit = energy + 2. * u * u
    active = negative_chromatic & (h >= 0.) & (deficit < 0.)
    square = h * h
    allocation = reference_guard.ALLOCATION * square
    missing = jnp.where(active, -deficit, 1.)
    lift = allocation * (missing / jnp.hypot(2. * allocation, missing))
    gain = jnp.minimum(1., (square + lift) / (HK * chroma))
    repaired = jnp.concatenate((jnp.zeros_like(ja)[..., None], ab * gain[..., None]), axis=-1)
    return jnp.where(active[..., None], repaired, physical_chart)


def reference_state(chart):
    """Translate a packed chart into the reference's signed energy and H–K triple."""
    ja = chart[..., 0]
    ab = chart[..., 1:]
    h = responses.signed_hk(ja, np.hypot(ab[..., 0], ab[..., 1]))
    return responses.State(np.concatenate((h[..., None], ab), axis=-1), ja * np.abs(ja))


def _pack(state):
    return np.concatenate((state.ja[..., None], state.q[..., 1:]), axis=-1)


def reference_enter(graded_ap1):
    return _pack(reference_model().enter_native(graded_ap1))


def reference_close(opened_chart):
    state = reference_state(np.asarray(opened_chart, dtype=np.float64))
    wire = appearance.close_chart(appearance.response_from_state(state, AW))
    return _pack(appearance.state_from_response(wire, AW))


def reference_hk_guard(physical_chart):
    state = reference_state(np.asarray(physical_chart, dtype=np.float64))
    return _pack(responses.State(*reference_guard.guard(state.q, state.energy, state.energy)))
