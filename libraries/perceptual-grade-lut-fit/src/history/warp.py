"""Matrix Warp and its admission test for archived fits with perpendicular controls."""

from dataclasses import dataclass
import math

import numpy as np

ANCHOR_DEGREES = np.arange(30.0, 360.0, 60.0)
_WIDTH = math.pi / 3.0
_EPSILON_SCALE = 2.0e-6
_CONSERVATIVE_SPREAD = 10.0
_CONSERVATIVE_HUE_OFFSET = 12.0


@dataclass(frozen=True)
class Warp6Settings:
    """Six exposure anchors with a shared Neutral Protection."""

    exposure_stops: tuple = (0.0,) * 6
    radial_spread: tuple = (0.0,) * 6
    radial_hue_offset: tuple = (0.0,) * 6
    perpendicular_spread: tuple = (0.0,) * 6
    perpendicular_hue_offset: tuple = (0.0,) * 6
    neutral_protection: float = 0.25

    def __post_init__(self):
        bounds = (
            ("exposure_stops", -0.5, 0.5),
            ("radial_spread", -100.0, 150.0),
            ("radial_hue_offset", -180.0, 180.0),
            ("perpendicular_spread", -95.0, 150.0),
            ("perpendicular_hue_offset", -90.0, 90.0),
        )
        for name, low, high in bounds:
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if values.shape != (6,) or not np.isfinite(values).all():
                raise ValueError(f"{name} must contain six finite values")
            if np.any(values < low) or np.any(values > high):
                raise ValueError(f"{name} must be between {low} and {high}")
            object.__setattr__(self, name, tuple(float(value) for value in values))
        if not 0.05 <= self.neutral_protection <= 1.0:
            raise ValueError("neutral_protection must be between 0.05 and 1")

    @property
    def active(self):
        return any(any(values) for values in (
            self.exposure_stops, self.radial_spread, self.radial_hue_offset,
            self.perpendicular_spread, self.perpendicular_hue_offset,
        ))


def _direction(angle):
    return np.array((math.cos(angle), math.sin(angle)), dtype=np.float64)


def _cross(left, right):
    return left[0] * right[1] - left[1] * right[0]


def _anchor(settings, index):
    angle = math.radians(float(ANCHOR_DEGREES[index]))
    axis = _direction(angle)
    radial = _direction(angle + math.radians(settings.radial_hue_offset[index]))
    tangent_direction = _direction(angle + math.radians(
        settings.perpendicular_hue_offset[index]))
    radial *= 1.0 + 0.01 * settings.radial_spread[index]
    tangent_direction *= 1.0 + 0.01 * settings.perpendicular_spread[index]
    tangent = np.array((-tangent_direction[1], tangent_direction[0]))
    return np.column_stack((
        radial * axis[0] - tangent * axis[1],
        radial * axis[1] + tangent * axis[0],
    ))


def _quadratic_minimum(coefficients, low=0.0, high=1.0):
    a, b, c = map(float, coefficients)
    values = [a + low * (b + low * c),
              a + high * (b + high * c)]
    if c > 0.0:
        vertex = -b / (2.0 * c)
        if low < vertex < high:
            values.append(a + b * vertex + c * vertex * vertex)
    return min(values)


def _sector_valid(left, right, sector, epsilon_scale=_EPSILON_SCALE):
    delta_x, delta_y = right[:, 0] - left[:, 0], right[:, 1] - left[:, 1]
    determinant = np.array((
        _cross(left[:, 0], left[:, 1]),
        _cross(delta_x, left[:, 1]) + _cross(left[:, 0], delta_y),
        _cross(delta_x, delta_y),
    ))
    scale = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))))
    epsilon = epsilon_scale * scale * scale
    minimum_det = _quadratic_minimum(determinant)
    if not minimum_det > epsilon:
        return False

    xx = _cross(left[:, 0], delta_x)
    yy = _cross(left[:, 1], delta_y)
    q0 = 0.5 * (xx + yy)
    qc = 0.5 * (xx - yy)
    qs = 0.5 * (_cross(left[:, 0], delta_y) + _cross(left[:, 1], delta_x))
    amplitude = math.hypot(qc, qs)
    if _WIDTH * minimum_det + q0 - amplitude > epsilon:
        return True

    for interval in range(8):
        low = interval / 8.0
        high = (interval + 1) / 8.0
        midpoint = low + 0.0625
        angle = 2.0 * math.radians(float(ANCHOR_DEGREES[sector]))
        angle += 2.0 * _WIDTH * (midpoint)
        q = q0 + qc * math.cos(angle) + qs * math.sin(angle)
        bound = (_WIDTH * _quadratic_minimum(determinant, low, high)
                 + q - 0.125 * _WIDTH * amplitude)
        if not bound > epsilon:
            return False
    return True


def _gaps(settings):
    offsets = np.asarray(settings.radial_hue_offset, dtype=np.float64)
    gaps = np.empty(6, dtype=np.float64)
    winding = 1
    for index in range(6):
        delta = 60.0 + offsets[(index + 1) % 6] - offsets[index]
        turns = math.floor(delta / 360.0)
        gaps[index] = delta - 360.0 * turns
        if gaps[index] <= 0.0:
            return None
        winding -= turns
    return gaps if winding == 1 else None


def certificate(settings):
    """Return the six sector gaps when ``settings`` is certified invertible."""
    if not isinstance(settings, Warp6Settings):
        raise TypeError("settings must be Warp6Settings")
    gaps = _gaps(settings)
    if gaps is None:
        return None
    # The archived solver admitted this conservative box without a sector test.
    if (max(map(abs, (*settings.radial_spread, *settings.perpendicular_spread))) <= _CONSERVATIVE_SPREAD
            and max(map(abs, (*settings.radial_hue_offset, *settings.perpendicular_hue_offset)))
            <= _CONSERVATIVE_HUE_OFFSET):
        return gaps
    matrices = tuple(_anchor(settings, index) for index in range(6))
    for index in range(6):
        if not _sector_valid(matrices[index], matrices[(index + 1) % 6], index):
            return None
    return gaps


def _wrap_degrees(angle):
    return angle - 360.0 * math.floor(angle / 360.0)


class Warp6:
    """Historical six-anchor Warp on cone-chart coordinates."""

    def __init__(self, settings=Warp6Settings()):
        self.settings = settings
        gaps = certificate(settings)
        if gaps is None:
            raise ValueError("Warp6 settings are outside the accepted invertible domain")
        self.matrices = tuple(_anchor(settings, index) for index in range(6))

    def _weighted_stops(self, ja, opponent, sector, fraction):
        a, b = opponent
        scale = max(abs(ja), abs(a), abs(b))
        if not scale:
            return 0.0
        # Exposure depends only on saturation. Normalize before taking any
        # powers, even when the source chart has extended-exponent coordinates.
        chroma_squared = float(a / scale)**2 + float(b / scale)**2
        height = float(ja / scale)

        half = self.settings.neutral_protection * height
        weight = chroma_squared / (chroma_squared + half**2)
        stops = self.settings.exposure_stops
        return weight * (stops[sector] + fraction * (stops[(sector + 1) % 6] - stops[sector]))

    def forward(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1:] != (3,) or not np.isfinite(values).all():
            raise ValueError("Warp6 values must be finite triples")
        result = values.copy()
        for point in result.reshape(-1, 3):
            opponent = point[1:3]
            if not np.any(opponent):
                continue
            hue = math.degrees(math.atan2(opponent[1], opponent[0]))
            position = _wrap_degrees(hue - 30.) / 60.
            sector = min(5, int(math.floor(position)))
            fraction = position - sector
            matrix = self.matrices[sector] + fraction * (
                self.matrices[(sector + 1) % 6] - self.matrices[sector])
            stops = self._weighted_stops(point[0], opponent, sector, fraction)
            point[1:] = matrix @ opponent
            point *= 2.**stops
        return result
