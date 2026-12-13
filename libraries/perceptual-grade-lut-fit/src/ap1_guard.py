"""Decode physical Grade coordinates and project onto the ACEScg cube."""
import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_reference import cube, cube_guard
from . import chart


_PEAK = cube_guard.MAXIMUM
_WHITE_WIRE = cube.white_response(chart.FL)
_WHITE_J = 100 * (3.05 * _WHITE_WIRE / chart.AW) ** chart.GAMMA
_POWER = 1 / .42
_EPS = np.finfo(np.float64).eps
_MATRIX = np.asarray(chart.CONES_TO_AP1)
# Neutral-preserving RGB adapter. The green coefficient is implicit in native().
_INVERSE = np.linalg.inv(np.column_stack(
    (_MATRIX[:, 0], 1. - _MATRIX[:, 0] - _MATRIX[:, 2], _MATRIX[:, 2])))
_CONE_LOW = _PEAK * np.minimum(_INVERSE, 0.).sum(axis=1)
_CONE_HIGH = _PEAK * np.maximum(_INVERSE, 0.).sum(axis=1)


def _wire(cones):
    power = (np.abs(cones) * chart.FL) ** .42
    return np.sign(cones) * 400. * power / (27.13 + power)


_WIRE_LOW, _WIRE_HIGH = _wire(_CONE_LOW), _wire(_CONE_HIGH)


def _native(cones):
    r, g, b = jnp.moveaxis(cones, -1, 0)
    return (g[..., None] + (r - g)[..., None] * _MATRIX[:, 0]
            + (b - g)[..., None] * _MATRIX[:, 2])


def _decode(response):
    magnitude = jnp.abs(response)
    # Original rays can reach a response pole. Such trials are marked illegal
    # separately. Keep their dormant decoder and its derivatives finite.
    gap = jnp.where(magnitude < 400., 400. - magnitude, 1.)
    cones = jnp.sign(response) * (27.13 * magnitude / gap) ** _POWER / chart.FL
    return _native(cones), cones


def decode(physical_chart):
    """Decode physical Grade coordinates to signed native AP1 without projection."""
    values = jnp.asarray(physical_chart, dtype=jnp.float64)
    neutral = chart.neutral_response(values[..., 0])
    offset = chart.opponent_response(values[..., 1:])
    return _decode(neutral[..., None] + offset)[0]


def reference_decode(physical_chart):
    """Decode through the independent reference boundary without projection."""
    state = chart.reference_state(np.asarray(physical_chart, dtype=np.float64))
    return chart.reference_model().boundary.decode(state.q, state.energy)


def _wire_slope(response, cones):
    mag = jnp.abs(response)
    return _POWER * 400. * jnp.abs(cones) / jnp.where((mag > 0.) & (mag < 400.), mag * (400. - mag), 1.)


def _face(rgb):
    # Signed inward distances. At an edge, argmin selects the first tied face
    # in lower R,G,B / upper R,G,B order.
    distances = jnp.concatenate([rgb, _PEAK - rgb], axis=-1)
    face = jnp.argmin(distances, axis=-1, keepdims=True)
    return jnp.take_along_axis(distances, face, axis=-1)[..., 0], face


def _component(values, face):
    return jnp.take_along_axis(values, face % 3, axis=-1)[..., 0]


@jax.custom_jvp
def _fraction(neutral, offset):
    """Reach the first cube face along response = neutral + fraction * offset."""
    source = neutral[..., None] + offset
    rgb, _ = _decode(source)
    legal = jnp.all((jnp.abs(source) < 400.) & (rgb >= 0.) & (rgb <= _PEAK), axis=-1)

    def solve():
        # The component-wise response limits of the eight cube vertices give
        # a finite outer bracket, even if the source lies beyond a response pole.
        bound = jnp.where(offset > 0., _WIRE_HIGH, _WIRE_LOW)
        caps = (bound - neutral[..., None]) / jnp.where(offset != 0., offset, 1.)
        upper = jnp.minimum(1., jnp.min(jnp.where(offset != 0., caps, jnp.inf), axis=-1))
        upper = jnp.where(legal, 1., upper)
        one = jnp.ones_like(neutral)
        zeros = jnp.zeros_like(neutral)

        def step(state):
            index, lo, hi, trial, result, active = state
            r = neutral[..., None] + trial[..., None] * offset
            mapped, cones = _decode(r)
            distance, face = _face(mapped)
            velocity = _component(_native(_wire_slope(r, cones) * offset), face)
            oriented = jnp.where(face[..., 0] < 3, velocity, -velocity)
            inside = distance >= 0.
            lo = jnp.where(active & inside, trial, lo)
            hi = jnp.where(active & ~inside, trial, hi)
            # At convergence only floating-point noise at the limiting face may
            # remain; the exported RGB is clamped to that face. Scale tolerance
            # with the local RGB magnitude so dark saturated rays are resolved.
            tolerance = 16 * _EPS * jnp.maximum(jnp.max(jnp.abs(mapped), axis=-1), 1e-300)
            resolved = (jnp.abs(distance) <= tolerance) | ((trial == upper) & inside)
            result = jnp.where(active & resolved, trial, result)
            mid = lo + (hi - lo) * .5
            exhausted = (mid == lo) | (mid == hi)
            result = jnp.where(active & ~resolved & exhausted, lo, result)
            active = active & ~resolved & ~exhausted
            newton = trial - distance / jnp.where(oriented < 0., oriented, -1.)
            trial = jnp.where((oriented < 0.) & (newton > lo) & (newton < hi), newton, mid)
            return index + 1, lo, hi, trial, result, active

        initial = (0, zeros, upper, upper, one, ~legal)
        _, lo, _, _, solved, active = jax.lax.while_loop(
            lambda state: (state[0] < 64) & jnp.any(state[-1]), step, initial)
        return jnp.where(active, lo, solved)

    return jax.lax.cond(jnp.any(~legal), solve, lambda: jnp.ones_like(neutral))


@_fraction.defjvp
def _fraction_jvp(primals, tangents):
    neutral, offset = primals
    dn, do = tangents
    scale = _fraction(neutral, offset)
    response = neutral[..., None] + scale[..., None] * offset
    rgb, cones = _decode(response)
    _, face = _face(rgb)
    slope = _wire_slope(response, cones)
    # Differentiate the active constraint RGB[face](n + scale*d) = 0 or 1024.
    fixed = _component(_native(slope * (dn[..., None] + scale[..., None] * do)), face)
    radial = _component(_native(slope * offset), face)
    moving = (scale < 1.) & (radial != 0.)
    ds = -fixed / jnp.where(moving, radial, 1.)
    return scale, jnp.where(moving, ds, 0.)


def apply(physical_chart):
    """Return guarded AP1 (...,3) from physical Grade J_A, a and b."""
    values = jnp.asarray(physical_chart, dtype=jnp.float64)
    ja = values[..., 0]
    interior = (ja > 0.) & (ja < _WHITE_J)
    safe_ja = jnp.where(interior, ja, 100.)
    neutral = chart.neutral_response(safe_ja)
    ab = jnp.where(interior[..., None], values[..., 1:], 0.)
    offset = chart.opponent_response(ab)
    fraction = _fraction(neutral, offset)
    rgb, _ = _decode(neutral[..., None] + fraction[..., None] * offset)
    endpoints = jnp.where(ja > 0., _PEAK, 0.)
    bounded = jnp.clip(rgb, 0., _PEAK)
    return jnp.where(interior[..., None], bounded, endpoints[..., None])


def reference_apply(physical_chart):
    """Independently project with the reference decoder and its validated seed."""
    state = chart.reference_state(np.asarray(physical_chart, dtype=np.float64))
    return cube_guard.guard(chart.reference_model().boundary, state.q, state.energy)[2]
