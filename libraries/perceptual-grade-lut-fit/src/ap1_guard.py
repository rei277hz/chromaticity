"""Decode physical Grade coordinates to AP1 and limit against a selected RGB cube."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.color_core import linear as color_linear
from color_tools.color_core.output_capacity import (
    BOUNDARY_MARGIN, CAPACITY_INSET_CODES, CREASE_SMOOTHING, HUE_COUNT, J_COUNT,
    LOG_SATURATION_MAX, LOG_SATURATION_MIN, LOOKUP_SAFETY_SCALE, capacity_table,
    lookup_capacity,
)
from color_tools.perceptual_grade_reference import appearance, cube, cube_guard
from . import chart, linear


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


GAMUTS = {"ap1": "ACEScg", "rec2020": "Linear Rec.2020", "rec709": "Linear Rec.709"}


@lru_cache(maxsize=3)
def boundary_matrix(gamut):
    """XYZ D65 to the selected linear RGB cube, matching the DCTL generator."""
    space = GAMUTS[gamut]
    white = color_linear.SPACES[space][1]
    return np.asarray(color_linear.mm(color_linear.xyz_to_rgb(space),
                                      color_linear.bradford(color_linear.D65, white)))


@lru_cache(maxsize=3)
def _capacity_atlas(gamut="ap1"):
    return capacity_table(chart.FL, chart.AW, boundary_matrix(gamut), _WHITE_J)


def _capacity_saturation(ja, a, b, gamut="ap1"):
    """Bilinearly sample the shared quantized capacity atlas in J and hue."""
    table = jnp.asarray(_capacity_atlas(gamut), dtype=jnp.float64)
    square = a * a + b * b
    chromatic = square > 0.
    safe_a = jnp.where(chromatic, a, 1.)
    safe_b = jnp.where(chromatic, b, 0.)
    hue = jnp.mod(jnp.arctan2(safe_b, safe_a), 2. * jnp.pi)
    position_j = jnp.clip(ja / _WHITE_J * J_COUNT - .5, 0., J_COUNT - 1.)
    lower_j = jnp.floor(position_j).astype(jnp.int32)
    upper_j = jnp.minimum(lower_j + 1, J_COUNT - 1)
    fraction_j = position_j - lower_j
    position_h = hue / (2. * jnp.pi) * HUE_COUNT
    lower_h = jnp.floor(position_h).astype(jnp.int32) % HUE_COUNT
    upper_h = (lower_h + 1) % HUE_COUNT
    fraction_h = position_h - jnp.floor(position_h)
    left = ((1. - fraction_j) * table[lower_j, lower_h]
            + fraction_j * table[upper_j, lower_h])
    right = ((1. - fraction_j) * table[lower_j, upper_h]
             + fraction_j * table[upper_j, upper_h])
    code = left + fraction_h * (right - left)
    code = jnp.maximum(code - CAPACITY_INSET_CODES, 0.)
    saturation = jnp.exp2(LOG_SATURATION_MIN + code / 65535.
                          * (LOG_SATURATION_MAX - LOG_SATURATION_MIN))
    previous_h = (lower_h - 1) % HUE_COUNT
    following_h = (upper_h + 1) % HUE_COUNT
    previous = ((1. - fraction_j) * table[lower_j, previous_h]
                + fraction_j * table[upper_j, previous_h])
    following = ((1. - fraction_j) * table[lower_j, following_h]
                 + fraction_j * table[upper_j, following_h])
    left_value = jnp.exp2(LOG_SATURATION_MIN +
                          jnp.maximum(left - CAPACITY_INSET_CODES, 0.) / 65535.
                          * (LOG_SATURATION_MAX - LOG_SATURATION_MIN))
    right_value = jnp.exp2(LOG_SATURATION_MIN +
                           jnp.maximum(right - CAPACITY_INSET_CODES, 0.) / 65535.
                           * (LOG_SATURATION_MAX - LOG_SATURATION_MIN))
    local_valley = (left <= previous) & (right <= following)
    minimum = jnp.minimum(left_value, right_value)
    width = CREASE_SMOOTHING * jnp.maximum(minimum, 1.e-12)
    difference = jnp.abs(left_value - right_value)
    blend = jnp.clip((width - difference) / width, 0., 1.)
    smooth = minimum - blend ** 3 * width / 6.
    active = local_valley & (difference < width)
    return jnp.where(active, jnp.minimum(saturation, smooth), saturation)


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


def _lookup_fix(ja, chroma, a, b, gamut="ap1"):
    """Keep an atlas-mapped ray inside the selected [0, 1024] cube."""
    response = chart.response_from_chart(
        jnp.stack((ja, a, b), axis=-1))
    rgb, _ = _decode(response)
    neutral_response = chart.response_from_chart(
        jnp.stack((ja, jnp.zeros_like(ja), jnp.zeros_like(ja)), axis=-1))
    neutral_rgb, _ = _decode(neutral_response)
    if gamut != "ap1":
        transform = boundary_matrix(gamut) @ linear.AP1_TO_XYZ_D65
        rgb, neutral_rgb = rgb @ transform.T, neutral_rgb @ transform.T
    secant = rgb - neutral_rgb
    margin = BOUNDARY_MARGIN
    lower = jnp.where(
        (secant < 0.) & (rgb < 0.),
        jnp.maximum((neutral_rgb - margin) / jnp.where(secant != 0., -secant, 1.), 0.),
        jnp.inf,
    )
    upper = jnp.where(
        (secant > 0.) & (rgb > _PEAK),
        jnp.maximum((_PEAK - margin - neutral_rgb)
                    / jnp.where(secant != 0., secant, 1.), 0.),
        jnp.inf,
    )
    scale = jnp.clip(jnp.min(jnp.concatenate((lower, upper), axis=-1), axis=-1), 0., 1.)
    scale = jnp.where(scale < 1., scale * LOOKUP_SAFETY_SCALE, scale)
    return chroma * scale


def _reference_decode_response(response):
    """Decode a response vector for the independent NumPy boundary replay."""
    response = np.asarray(response, dtype=np.float64)
    magnitude = np.abs(response)
    gap = np.where(magnitude < 400., 400. - magnitude, 1.)
    cones = np.sign(response) * (27.13 * magnitude / gap) ** _POWER / chart.FL
    r, g, b = np.moveaxis(cones, -1, 0)
    rgb = (g[..., None] + (r - g)[..., None] * _MATRIX[:, 0]
           + (b - g)[..., None] * _MATRIX[:, 2])
    return rgb, cones


def _reference_lookup_fix(ja, chroma, a, b, gamut="ap1"):
    """Keep an atlas-mapped ray inside the selected [0, 1024] cube."""
    state = chart.reference_state(np.stack((ja, a, b), axis=-1))
    rgb, _ = _reference_decode_response(appearance.response_from_state(state, chart.AW))
    neutral = chart.AW / 3.05 * (ja / 100.) ** (1. / chart.GAMMA)
    neutral_rgb, _ = _reference_decode_response(np.stack((neutral,) * 3, axis=-1))
    if gamut != "ap1":
        transform = boundary_matrix(gamut) @ linear.AP1_TO_XYZ_D65
        rgb, neutral_rgb = rgb @ transform.T, neutral_rgb @ transform.T
    secant = rgb - neutral_rgb
    lower = np.where(
        (secant < 0.) & (rgb < 0.),
        np.maximum((neutral_rgb - BOUNDARY_MARGIN)
                   / np.where(secant != 0., -secant, 1.), 0.),
        np.inf,
    )
    upper = np.where(
        (secant > 0.) & (rgb > _PEAK),
        np.maximum((_PEAK - BOUNDARY_MARGIN - neutral_rgb)
                   / np.where(secant != 0., secant, 1.), 0.),
        np.inf,
    )
    scale = np.clip(np.min(np.concatenate((lower, upper), axis=-1), axis=-1), 0., 1.)
    scale = np.where(scale < 1., scale * LOOKUP_SAFETY_SCALE, scale)
    return chroma * scale


def reference_decode(physical_chart):
    """Decode through the independent reference boundary without projection."""
    state = chart.reference_state(np.asarray(physical_chart, dtype=np.float64))
    return chart.reference_model().boundary.decode(state.q, state.energy)


def _output_controls(thresholds, limits, roll_off):
    thresholds = jnp.asarray(thresholds, dtype=jnp.float64)
    limits = jnp.asarray(limits, dtype=jnp.float64)
    if thresholds.shape != (3,) or limits.shape != (3,):
        raise ValueError("Output thresholds and limits must each contain three values")
    roll_off = jnp.asarray(roll_off, dtype=jnp.float64)
    if roll_off.shape != ():
        raise ValueError("Output roll_off must be a scalar")
    return thresholds, limits, roll_off


def _curve_parameters(ja, a, b, capacity, gamut, thresholds, limits):
    """Blend CMY settings from RGB deficits at the local J–C boundary."""
    chroma2 = a * a + b * b
    safe_chroma = jnp.sqrt(jnp.where(chroma2 > 0., chroma2, 1.))
    direction_a = a / safe_chroma
    direction_b = b / safe_chroma
    boundary = jnp.stack((ja, direction_a * capacity, direction_b * capacity), axis=-1)
    rgb = decode(boundary)
    if gamut != "ap1":
        transform = boundary_matrix(gamut) @ linear.AP1_TO_XYZ_D65
        rgb = rgb @ transform.T
    largest_channel = jnp.max(rgb, axis=-1, keepdims=True)
    deficits = jnp.maximum(largest_channel - rgb, 0.)
    largest_deficit = jnp.max(deficits, axis=-1, keepdims=True)
    relative = deficits / jnp.where(largest_deficit > 0., largest_deficit, 1.)
    powered = relative ** 4
    total = jnp.sum(powered, axis=-1, keepdims=True)
    weights = jnp.where(total > 0., powered / jnp.where(total > 0., total, 1.), 1. / 3.)
    # Channel deficit order is R/G/B, matching DCTL's Cyan/Magenta/Yellow tuple.
    # Blend offsets from unity so hard-limit settings stay exact after rounding.
    threshold = 1. - jnp.sum(weights * (1. - thresholds), axis=-1)
    limit = 1. + jnp.sum(weights * (limits - 1.), axis=-1)
    return threshold, limit


def _compress_ratio(ratio, threshold, limit, roll_off):
    """Apply ACES 1.3 Eq. 4 with a finite input reach at the boundary."""
    active = (limit > 1.) & (threshold < 1.) & (ratio > threshold) & (ratio < limit)
    # Fractional powers have singular derivatives at zero, even in a
    # discarded branch of jnp.where. Keep every unused base positive.
    width = jnp.where(active, 1. - threshold, 1.)
    span = jnp.where(active, limit - threshold, 1.)
    excess = jnp.where(active, ratio - threshold, 1.)
    curve = 1. - (width / span) ** roll_off
    shoulder = threshold + excess / (1. + curve * (excess / width) ** roll_off) ** (1. / roll_off)
    return jnp.minimum(1., jnp.where(active, shoulder, ratio))


def limit(physical_chart, gamut="ap1", thresholds=(.8, .8, .8),
          limits=(1., 1., 1.), roll_off=1.2):
    """Compress and limit chroma against the selected RGB cube boundary."""
    thresholds, limits, roll_off = _output_controls(thresholds, limits, roll_off)
    values = jnp.asarray(physical_chart, dtype=jnp.float64)
    ja, ab = values[..., 0], values[..., 1:]
    chroma_squared = jnp.sum(ab * ab, axis=-1)
    chroma = jnp.where(chroma_squared > 0.,
                       jnp.sqrt(jnp.where(chroma_squared > 0., chroma_squared, 1.)), 0.)
    safe_chroma = jnp.where(chroma > 0., chroma, 1.)
    mapped_ja = jnp.clip(ja, 0., _WHITE_J)
    interior = (mapped_ja > 0.) & (mapped_ja < _WHITE_J)
    safe_ja = jnp.where(interior, mapped_ja, 100.)
    capacity = safe_ja * _capacity_saturation(
        safe_ja, ab[..., 0], ab[..., 1], gamut)
    capacity = jnp.where(interior, capacity, 0.)
    threshold, limit_value = _curve_parameters(
        safe_ja, ab[..., 0], ab[..., 1], capacity, gamut, thresholds, limits)
    ratio = chroma / jnp.where(capacity > 0., capacity, 1.)
    mapped = capacity * _compress_ratio(ratio, threshold, limit_value, roll_off)
    mapped = jnp.minimum(mapped, capacity)
    mapped = _lookup_fix(mapped_ja, mapped,
                         ab[..., 0] * mapped / safe_chroma,
                         ab[..., 1] * mapped / safe_chroma, gamut)
    gain = jnp.where(chroma > 0., mapped / safe_chroma, 1.)
    mapped_ab = jnp.where(interior[..., None], ab * gain[..., None], 0.)
    return jnp.concatenate((mapped_ja[..., None], mapped_ab), axis=-1)


def reference_limit(physical_chart, gamut="ap1", thresholds=(.8, .8, .8),
                    limits=(1., 1., 1.), roll_off=1.2):
    """Independent NumPy replay of the unified compression and limit mapping."""
    thresholds = np.asarray(thresholds, dtype=np.float64)
    limits = np.asarray(limits, dtype=np.float64)
    if (thresholds.shape != (3,) or limits.shape != (3,)
            or not np.isfinite(thresholds).all() or not np.isfinite(limits).all()
            or np.any((thresholds < 0.) | (thresholds > 1.))
            or np.any((limits < 1.) | (limits > 2.))
            or not np.isfinite(roll_off) or not .5 <= roll_off <= 4.):
        raise ValueError("Invalid Output compression controls")
    values = np.asarray(physical_chart, dtype=np.float64)
    ja, ab = values[..., 0], values[..., 1:]
    chroma = np.hypot(ab[..., 0], ab[..., 1])
    mapped_ja = np.clip(ja, 0., _WHITE_J)
    interior = (mapped_ja > 0.) & (mapped_ja < _WHITE_J)
    safe_ja = np.where(interior, mapped_ja, 100.)
    safe_chroma = np.where(chroma > 0., chroma, 1.)
    hue = np.mod(np.arctan2(ab[..., 1], ab[..., 0]), 2. * np.pi)
    capacity = safe_ja * lookup_capacity(_capacity_atlas(gamut), safe_ja, hue, _WHITE_J)
    capacity = np.where(interior, capacity, 0.)
    direction_a = np.divide(ab[..., 0], chroma, out=np.zeros_like(chroma), where=chroma > 0.)
    direction_b = np.divide(ab[..., 1], chroma, out=np.zeros_like(chroma), where=chroma > 0.)
    boundary_chart = np.stack((safe_ja, direction_a * capacity, direction_b * capacity), axis=-1)
    boundary_response = appearance.response_from_state(
        chart.reference_state(boundary_chart), chart.AW)
    boundary_rgb, _ = _reference_decode_response(boundary_response)
    if gamut != "ap1":
        transform = boundary_matrix(gamut) @ linear.AP1_TO_XYZ_D65
        boundary_rgb = boundary_rgb @ transform.T
    largest_channel = np.max(boundary_rgb, axis=-1, keepdims=True)
    deficits = np.maximum(largest_channel - boundary_rgb, 0.)
    largest_deficit = np.max(deficits, axis=-1, keepdims=True)
    relative = np.divide(deficits, largest_deficit, out=np.zeros_like(deficits), where=largest_deficit > 0.)
    weights = relative ** 4
    total = np.sum(weights, axis=-1, keepdims=True)
    weights = np.divide(weights, total, out=np.full_like(weights, 1. / 3.), where=total > 0.)
    threshold = 1. - np.sum(weights * (1. - thresholds), axis=-1)
    limit_value = 1. + np.sum(weights * (limits - 1.), axis=-1)
    ratio = np.divide(chroma, capacity, out=np.zeros_like(chroma), where=capacity > 0.)
    active = ((limit_value > 1.) & (threshold < 1.)
              & (ratio > threshold) & (ratio < limit_value))
    width = np.where(active, 1. - threshold, 1.)
    span = np.where(active, limit_value - threshold, 1.)
    curve = 1. - (width / span) ** roll_off
    excess = np.where(active, ratio - threshold, 0.)
    shoulder = threshold + excess / (1. + curve * (excess / width) ** roll_off) ** (1. / roll_off)
    mapped = np.minimum(np.where(active, capacity * shoulder, chroma), capacity)
    mapped = _reference_lookup_fix(mapped_ja, mapped, ab[..., 0] * mapped / safe_chroma,
                                   ab[..., 1] * mapped / safe_chroma, gamut)
    gain = np.divide(mapped, safe_chroma, out=np.ones_like(chroma), where=chroma > 0.)
    mapped_ab = np.where(interior[..., None], ab * gain[..., None], 0.)
    return np.concatenate((mapped_ja[..., None], mapped_ab), axis=-1)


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
