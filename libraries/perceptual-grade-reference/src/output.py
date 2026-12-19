"""J–C gamut compression, horizontal boundary limiting, and output conversion."""
from dataclasses import dataclass
from functools import lru_cache
from numbers import Real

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
    """The requested output has no admissible compression-and-limit inverse."""


@dataclass(frozen=True)
class OutputSettings:
    """Controls for the unified Output compression and boundary limit."""
    limit_to_gamut: bool = True
    gamut: str = "ap1"
    cyan_threshold: float = .8
    magenta_threshold: float = .8
    yellow_threshold: float = .8
    cyan_limit: float = 1.
    magenta_limit: float = 1.
    yellow_limit: float = 1.
    roll_off: float = 1.2

    def __post_init__(self):
        if type(self.limit_to_gamut) is not bool:
            raise ValueError("limit_to_gamut must be a boolean")
        if not isinstance(self.gamut, str) or self.gamut not in _GAMUTS:
            raise ValueError("gamut must be 'ap1', 'rec2020', or 'rec709'")
        for values, name, low, high in ((self.thresholds, "Thresholds", 0., 1.),
                                        (self.limits, "Limits", 1., 2.),
                                        ((self.roll_off,), "Roll-off", .5, 4.)):
            if any(isinstance(v, bool) or not isinstance(v, Real) or not low <= v <= high
                   for v in values):
                raise ValueError(f"Output {name} must be between {low} and {high}")

    @property
    def thresholds(self):
        """CMY settings in the RGB-deficit channel order used by the shoulder."""
        return (self.cyan_threshold, self.magenta_threshold, self.yellow_threshold)

    @property
    def limits(self):
        return (self.cyan_limit, self.magenta_limit, self.yellow_limit)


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


def _output_curve(ja, direction, capacity, settings):
    """Blend CMY controls using normalized channel deficits at the J–C boundary."""
    boundary = _xyz(response_from_ja_ab(ja, direction * capacity[:, None], _AW))
    rgb = boundary @ _TO_RGB[settings.gamut].T
    if not np.isfinite(rgb).all():
        raise OutputDomainError("Output boundary did not produce finite RGB values")
    deficits = np.maximum(np.max(rgb, axis=-1, keepdims=True) - rgb, 0.)
    largest = np.max(deficits, axis=-1, keepdims=True)
    relative = np.divide(deficits, largest, out=np.zeros_like(deficits), where=largest > 0.)
    weights = relative ** 4
    total = np.sum(weights, axis=-1, keepdims=True)
    weights = np.divide(weights, total, out=np.full_like(weights, 1. / 3.), where=total > 0.)
    # Blend distances from 1 to keep hard-clipping endpoints exact.
    thresholds = 1. - weights @ (1. - np.asarray(settings.thresholds))
    limits = 1. + weights @ (np.asarray(settings.limits) - 1.)
    return thresholds, limits


def _shoulder(ja, chroma, direction, capacity, settings, inverse):
    """Apply the ACES 1.3 shoulder or its inverse in units of local capacity."""
    mapped = np.minimum(chroma, capacity)
    if max(settings.limits) == 1. or min(settings.thresholds) == 1.:
        return mapped
    threshold, limit = _output_curve(ja, direction, capacity, settings)
    # Leave clipped rows at capacity and untouched rows at their original radius.
    active = ((limit > 1.) & (threshold < 1.) & (chroma > threshold * capacity)
              & (chroma < limit * capacity))
    if not np.any(active):
        return mapped
    t, reach, p = threshold[active], limit[active], settings.roll_off
    width = 1. - t
    excess = chroma[active] / capacity[active] - t
    curve = 1. - (width / (reach - t)) ** p
    power = curve * (np.maximum(excess, 0.) / width) ** p
    denominator = 1. - power if inverse else 1. + power
    if np.any(denominator <= 0.) or not np.isfinite(denominator).all():
        raise OutputDomainError("Output shoulder has no finite inverse")
    ratio = t + excess / denominator ** (1. / p)
    mapped[active] = capacity[active] * (ratio if inverse else np.minimum(ratio, 1.))
    return mapped


def _limit(ja, radius, direction, hue, settings, inverse):
    active = (ja > 0.) & (ja < _WHITE_J) & (radius > 0.)
    if not np.any(active):
        return radius
    gamut = settings.gamut
    height, chroma, unit = ja[active], radius[active], direction[active]
    capacity = height * lookup_capacity(_atlas(gamut), height, hue[active], _WHITE_J)
    if np.any(capacity <= 0.) or not np.isfinite(capacity).all():
        raise OutputDomainError("Output boundary capacity must be positive and finite")
    if inverse:
        repaired = _repair(height, capacity, unit, gamut)
        if np.any(chroma >= repaired - _ROUNDOFF * (height + capacity)):
            raise OutputDomainError("Limited Output inverse requires chroma below repaired capacity")
    mapped = _shoulder(height, chroma, unit, capacity, settings, inverse)
    result = radius.copy()
    result[active] = mapped if inverse else _repair(height, mapped, unit, gamut)
    return result


def output_xyz(values, settings=OutputSettings(), *, inverse=False):
    """Map physical cone responses to XYZ and invert the strict interior.

    Output settings control one unified J–C compression-and-limit stage.
    The inverse expands its smooth shoulder below the boundary and rejects
    clipped boundary points.
    """
    if isinstance(settings, dict):
        settings = OutputSettings(**settings)
    if not isinstance(settings, OutputSettings):
        raise TypeError("settings must be OutputSettings or a mapping")
    gamut = settings.gamut
    limit_to_gamut = settings.limit_to_gamut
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
    mapped = _limit(ja, radius, direction, hue, settings, inverse)
    if inverse:
        restore = mapped != radius
        if np.any(restore):
            rows[restore] = response_from_ja_ab(
                ja[restore], direction[restore] * mapped[restore, None], _AW)
            if not np.all(abs(rows) < 400.):
                raise OutputDomainError("Limited Output inverse exceeds the response domain")
        return rows.reshape(values.shape)
    result = np.zeros_like(rows)
    result[ja >= _WHITE_J] = _CLIPPED_WHITE
    result[interior] = _xyz(response_from_ja_ab(
        ja[interior], direction[interior] * mapped[interior, None], _AW))
    return result.reshape(values.shape)
