"""Horizontal response-domain gamut limiter and physical-output conversion."""
from functools import lru_cache

import numpy as np

from ..color_core import linear
from ..color_core.output_capacity import (
    BOUNDARY_MARGIN, LOOKUP_SAFETY_SCALE, capacity_table, cube_white_xyz, lookup_capacity,
)
from .appearance import (
    CAT16, cone_wire, expand_wire, response_constants, response_from_ja_ab, state_from_response,
)
from .cube import MAXIMUM, white_response
from .responses import GAMMA


_FL, _AW = response_constants(203.)
_WHITE_J = 100. * (3.05 * white_response(_FL) / _AW) ** GAMMA
_WHITE = np.asarray(linear.xyz(linear.D65))
_WHITE_CONES = CAT16 @ _WHITE
_CONES_TO_XYZ = np.linalg.inv(CAT16) * _WHITE_CONES
_GAMUTS = {
    "ap1": "ACEScg",
    "rec2020": "Linear Rec.2020",
    "rec709": "Linear Rec.709",
}
_TO_RGB = {
    gamut: np.asarray(linear.mm(
        linear.xyz_to_rgb(space), linear.bradford(linear.D65, linear.SPACES[space][1])))
    for gamut, space in _GAMUTS.items()
}
# Resolve uses one common endpoint that fits every selectable RGB cube.
_CLIPPED_WHITE = cube_white_xyz(list(_TO_RGB.values())).astype(np.float64)
_ROUNDOFF = 128. * np.finfo(np.float64).eps


class OutputDomainError(ValueError):
    """The requested output has no admissible horizontal-limiter inverse."""


def validate_output(gamut, limit_to_gamut):
    if type(limit_to_gamut) is not bool:
        raise ValueError("limit_to_gamut must be a boolean")
    if not isinstance(gamut, str) or gamut not in _GAMUTS:
        raise ValueError("gamut must be 'ap1', 'rec2020', or 'rec709'")


@lru_cache(maxsize=3)
def _atlas(gamut):
    return capacity_table(_FL, _AW, _TO_RGB[gamut], _WHITE_J)


def _xyz(response):
    cones = expand_wire(response, _FL)
    green = cones[:, 1, None]
    return green * _WHITE + (cones - green) @ _CONES_TO_XYZ.T


def _repair(ja, radius, direction, gamut):
    """Apply one secant correction for any violated RGB face."""
    response = response_from_ja_ab(ja, direction * radius[:, None], _AW)
    valid = np.all(abs(response) < 400., axis=-1)
    rgb = _xyz(np.where(valid[:, None], response, 0.)) @ _TO_RGB[gamut].T
    neutral = _xyz(response_from_ja_ab(ja, np.zeros_like(direction), _AW)) @ _TO_RGB[gamut].T
    delta = rgb - neutral
    low = (rgb < 0.) & (delta < 0.)
    high = (rgb > MAXIMUM) & (delta > 0.)
    target = np.where(low, BOUNDARY_MARGIN, MAXIMUM - BOUNDARY_MARGIN)
    ratios = np.divide(target - neutral, delta, out=np.ones_like(rgb), where=low | high)
    scale = np.minimum(1., np.min(ratios, axis=-1))
    scale = np.where(scale < 1., scale * LOOKUP_SAFETY_SCALE, scale)
    return np.where(valid, radius * np.clip(scale, 0., 1.), 0.)


def _limit(ja, radius, direction, hue, gamut, inverse):
    active = (ja > 0.) & (ja < _WHITE_J) & (radius > 0.)
    if not np.any(active):
        return radius
    height = ja[active]
    capacity = height * lookup_capacity(_atlas(gamut), height, hue[active], _WHITE_J)
    candidate = capacity if inverse else np.minimum(radius[active], capacity)
    repaired = _repair(height, candidate, direction[active], gamut)
    if inverse and np.any(radius[active] >= repaired - _ROUNDOFF * (height + capacity)):
        raise OutputDomainError("Limited Output inverse requires chroma below repaired capacity")
    if inverse:
        return radius
    result = radius.copy()
    result[active] = repaired
    return result


def output_xyz(values, gamut="ap1", limit_to_gamut=True, *, inverse=False):
    """Map physical cone responses to XYZ or invert the limited strict interior."""
    validate_output(gamut, limit_to_gamut)
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1:] != (3,) or not np.isfinite(values).all():
        raise ValueError("Output input must contain finite triples")
    rows = values.reshape(-1, 3)

    if inverse:
        if limit_to_gamut:
            rgb = rows @ _TO_RGB[gamut].T
            clipped = np.all(abs(rows - _CLIPPED_WHITE) <= _ROUNDOFF * MAXIMUM, axis=-1)
            if np.any(clipped) or not np.all((rgb > 0.) & (rgb < MAXIMUM)):
                raise OutputDomainError("Limited Output inverse requires a strict RGB interior point")
        y = rows[:, 1, None]
        cones = y + ((rows - y * _WHITE) @ CAT16.T) / _WHITE_CONES
        rows = cone_wire(cones, _FL)
    if not np.all(abs(rows) < 400.):
        raise OutputDomainError("Output requires response magnitudes below 400")
    if not limit_to_gamut:
        return (rows if inverse else _xyz(rows)).reshape(values.shape)

    state = state_from_response(rows, _AW)
    ja, ab = state.ja, state.q[:, 1:]
    hue = np.arctan2(ab[:, 1], ab[:, 0])
    radius = np.hypot(ab[:, 0], ab[:, 1])
    direction = np.divide(ab, radius[:, None], out=np.zeros_like(ab), where=radius[:, None] > 0.)
    interior = (ja > 0.) & (ja < _WHITE_J)
    if inverse and not np.all(interior):
        raise OutputDomainError("Limited Output inverse requires lightness between black and cube white")
    radius = _limit(ja, radius, direction, hue, gamut, inverse)
    if inverse:
        return rows.reshape(values.shape)
    result = np.zeros_like(rows)
    result[ja >= _WHITE_J] = _CLIPPED_WHITE
    result[interior] = _xyz(response_from_ja_ab(
        ja[interior], direction[interior] * radius[interior, None], _AW))
    return result.reshape(values.shape)
