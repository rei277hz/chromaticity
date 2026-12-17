"""Float64 Direct Focus and Direct Focus Density on the physical response wire."""
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np

from ..color_core import linear
from ..color_core.output_capacity import (
    BOUNDARY_MARGIN, LOOKUP_SAFETY_SCALE, capacity_table, cube_white_xyz, lookup_capacity,
)
from ..color_core.output_focus import direct_focus_j, focus_slope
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
_TO_RGB = np.asarray([
    linear.mm(linear.xyz_to_rgb(space), linear.bradford(linear.D65, linear.SPACES[space][1]))
    for space in ("ACEScg", "Linear Rec.2020", "Linear Rec.709")
])
_CLIPPED_WHITE = cube_white_xyz(_TO_RGB).astype(np.float64)
# Leave room for roundoff when a clipped point returns through RGB and CAT16.
_ROUNDOFF = 128. * np.finfo(np.float64).eps


class DirectFocusDomainError(ValueError):
    """The requested output has no admissible Direct Focus inverse."""


def _validate_controls(settings, *steering):
    for name, low, high in (("amount", 0., 4.), ("knee", 0., 2.), *steering):
        value = float(getattr(settings, name))
        if not low <= value <= high:
            raise ValueError(f"Direct Focus {name} must be between {low} and {high}")
        object.__setattr__(settings, name, value)
    handles = np.asarray(settings.handles, dtype=np.float64)
    if handles.shape != (6,) or not np.all((0. <= handles) & (handles <= 100.)):
        raise ValueError("Direct Focus requires six handles between 0 and 100")
    object.__setattr__(settings, "handles", tuple(float(value) for value in handles))
    if type(settings.limit_to_gamut) is not bool:
        raise ValueError("Direct Focus gamut limit must be a boolean")
    if type(settings.gamut) is not int or settings.gamut not in (0, 1, 2):
        raise ValueError("Direct Focus output gamut must be 0, 1, or 2")


@dataclass(frozen=True)
class DirectFocusOutputSettings:
    """Resolve Output controls. Handles are absolute Focus J at 30°, 90°, …, 330°."""

    amount: float = 0.
    knee: float = .4
    shadow: float = 10.
    highlight: float = 985.
    maximum_slope: float = .4
    distance: float = 1.
    handles: tuple = (50.,) * 6
    limit_to_gamut: bool = True
    gamut: int = 0

    def __post_init__(self):
        _validate_controls(self, ("shadow", 1., 1093.), ("highlight", 2., 1094.),
                           ("maximum_slope", 0., 1.), ("distance", .25, 4.))
        if not self.shadow < self.highlight < _WHITE_J or self.maximum_slope * self.knee > .9000001:
            raise ValueError("Direct Focus transitions or slope and knee are invalid")


@dataclass(frozen=True)
class DirectFocusDensityOutputSettings:
    """Direct Focus with one nonnegative density control and fixed axis easing."""

    amount: float = 0.
    knee: float = .4
    focus_density: float = .4
    handles: tuple = (50.,) * 6
    limit_to_gamut: bool = True
    gamut: int = 0

    shadow: ClassVar[float] = 10.
    highlight: ClassVar[float] = 985.
    distance: ClassVar[float] = 1.

    def __post_init__(self):
        _validate_controls(self, ("focus_density", 0., 1.))

    @property
    def maximum_slope(self):
        return self.focus_density * (.9 / max(self.knee, .9))


def _intersection(position, rate, settings):
    """Solve Y(L) - rate L = position on the middle or either reciprocal tail."""
    shadow, highlight = settings.shadow, settings.highlight
    gain = 1. - rate
    upper = position > gain * highlight
    tail = upper | (position < gain * shadow)
    result = position / gain
    # Evaluate the quadratic only on the tails. Its rationalized form can
    # have a zero denominator for an entirely valid middle point.
    width = np.where(upper[tail], _WHITE_J - highlight, shadow)
    offset = np.where(upper, gain * _WHITE_J - position, position)[tail]
    b = 2. - offset / width
    distance = (width / b) * 2. / (1. + np.sqrt(1. - (4. * rate[tail] / b) / b))
    result[tail] = np.where(upper[tail], _WHITE_J - distance, distance)
    return result


def _shoulder(ja, chroma, hue, settings, inverse):
    height = abs(ja)
    active = (settings.amount > 0.) & (chroma > settings.knee * height)
    if not np.any(active):
        return ja, chroma
    # At zero and beyond cube white the path is horizontal, even when the
    # rational shoulder is active. Only the open interval needs an axis.
    path = active & (height > 0.) & (height < _WHITE_J)
    level = height[path]
    shadow, highlight = settings.shadow, settings.highlight
    axis = np.where(level < shadow, 2. * shadow - shadow**2 / level,
                    np.where(level > highlight, 2. * highlight - _WHITE_J
                             + (_WHITE_J - highlight)**2 / (_WHITE_J - level), level))
    focus = direct_focus_j(np.degrees(hue[path]), settings.handles)
    slope = focus_slope(level, chroma[path], focus, settings.maximum_slope,
                        settings.distance, shadow, highlight, _WHITE_J)
    # The neutral intercept and the intersection with C = knee * L are
    # invariant along the ray, so the inverse can recover both from the target.
    start = settings.knee * height
    if settings.knee:
        start[path] = settings.knee * _intersection(
            axis - slope * chroma[path], slope * settings.knee, settings)
    excess = np.maximum(0., chroma - start)
    fraction = settings.amount * excess / 100.
    if inverse and np.any(fraction >= 1.):
        raise DirectFocusDomainError("Direct Focus shoulder has no finite inverse")
    mapped = np.minimum(chroma, start) + excess / (1. - fraction if inverse else 1. + fraction)
    position = axis + slope * (mapped[path] - chroma[path])
    moved = _intersection(position, np.zeros_like(slope), settings)
    if not np.all((moved > 0.) & (moved < _WHITE_J)):
        raise DirectFocusDomainError("Direct Focus lightness left the open interval")
    result = ja.copy()
    result[path] = np.copysign(np.where(slope == 0., level, moved), ja[path])
    return result, mapped


@lru_cache(maxsize=3)
def _atlas(gamut):
    return capacity_table(_FL, _AW, _TO_RGB[gamut], _WHITE_J)


def _xyz(response):
    cones = expand_wire(response, _FL)
    green = cones[:, 1, None]
    return green * _WHITE + (cones - green) @ _CONES_TO_XYZ.T


def _repair(ja, radius, direction, gamut):
    """Apply the DCTL's single secant correction at any violated RGB face."""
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
    if inverse:
        if np.any(radius[active] >= repaired - _ROUNDOFF * (height + capacity)):
            raise DirectFocusDomainError("Direct Focus inverse requires chroma below the repaired capacity")
        return radius
    result = radius.copy()
    result[active] = repaired
    return result


def direct_focus_output(values, settings: DirectFocusOutputSettings | DirectFocusDensityOutputSettings,
                        *, inverse=False):
    """Convert physical responses to XYZ, or invert admissible XYZ to responses.

    A batch must be wholly admissible. Model.inverse_xyz reports invalid rows
    individually and never searches for arbitrary preimages of clipped points.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1:] != (3,) or not np.isfinite(values).all():
        raise ValueError("Direct Focus input must contain finite triples")
    rows = values.reshape(-1, 3)
    if inverse:
        if settings.limit_to_gamut:
            rgb = rows @ _TO_RGB[settings.gamut].T
            clipped = np.all(abs(rows - _CLIPPED_WHITE) <= _ROUNDOFF * MAXIMUM, axis=-1)
            if np.any(clipped) or not np.all((rgb > 0.) & (rgb < MAXIMUM)):
                raise DirectFocusDomainError("Direct Focus inverse requires a strict RGB interior point")
        y = rows[:, 1, None]
        rows = cone_wire(y + ((rows - y * _WHITE) @ CAT16.T) / _WHITE_CONES, _FL)
    if not np.all(abs(rows) < 400.):
        raise DirectFocusDomainError("Direct Focus requires response magnitudes below 400")
    state = state_from_response(rows, _AW)
    ja, ab = state.ja, state.q[:, 1:]
    hue = np.arctan2(ab[:, 1], ab[:, 0])
    radius = np.hypot(ab[:, 0], ab[:, 1])
    direction = np.divide(ab, radius[:, None], out=np.zeros_like(ab), where=radius[:, None] > 0.)
    if inverse and settings.limit_to_gamut:
        if not np.all((ja > 0.) & (ja < _WHITE_J)):
            raise DirectFocusDomainError("Direct Focus inverse requires lightness between black and cube white")
        _limit(ja, radius, direction, hue, settings.gamut, True)
    ja, radius = _shoulder(ja, radius, hue, settings, inverse)
    if inverse:
        result = response_from_ja_ab(ja, direction * radius[:, None], _AW)
        if not np.all(abs(result) < 400.):
            raise DirectFocusDomainError("Restored Direct Focus response reached the cone pole")
    elif settings.limit_to_gamut:
        radius = _limit(ja, radius, direction, hue, settings.gamut, False)
        interior = (ja > 0.) & (ja < _WHITE_J)
        result = np.zeros_like(rows)
        result[ja >= _WHITE_J] = _CLIPPED_WHITE
        result[interior] = _xyz(response_from_ja_ab(
            ja[interior], direction[interior] * radius[interior, None], _AW))
    else:
        result = _xyz(response_from_ja_ab(ja, direction * radius[:, None], _AW))
    return result.reshape(values.shape)
