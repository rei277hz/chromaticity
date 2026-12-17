"""The six-anchor cone Warp used by the current DCTL.

The admissibility predicate in this module is deliberately the same predicate
used by ``products/perceptual-grade-dctl/src/warp6.dctlh``.  The predicate is
part of the settings contract.  A Warp is never evaluated unless every
interpolated sector has positive determinant and positive angular derivative,
and the six radial anchors have degree-one winding.

``conservative_witness`` identifies a smaller rectangular domain whose
invertibility follows from an analytic perturbation bound. The DCTL controls
can vary independently within this box:

* radial and perpendicular spread are each within 10 percent of identity;
* radial and perpendicular hue offsets are each within 12 degrees;
* exposure remains at its full DCTL range of -0.5 through +0.5 stops.

At each anchor, express the 2x2 transform in its local radial/tangent frame.
It has columns ``(r cos(a), r sin(a))`` and ``(-p sin(b), p cos(b))``, where
``|r-1|, |p-1| <= 1/10`` and ``|a|, |b| <= 12 degrees``. Its Frobenius
distance from identity is bounded using the squared error of each column,

    (r-1)^2 + 2*r*(1-cos(a)).

Since 2*(1-cos(a)) = 4*sin(a/2)^2 <= a^2 and pi < 3.1416, each
absolute angle is at most 12*pi/180 < t = 1309/6250. The Frobenius
error squared, the sum of the two squared column errors, satisfies

    2 * (1/100 + (11/10)*t^2) < (171/500)^2.

Rotation into chart coordinates and convex interpolation preserve the operator
norm bound e = 171/500 on M-I. Both singular values of M lie in [1-e,1+e],
and det(M)>0 by continuity along I+s*(M-I), 0<=s<=1. For a unit direction u,
put v=M*u. Since |v| <= the larger singular value, det(M)/|v| >= 1-e.
The sector matrix is affine in fraction t, so ||dM/dt|| <= 2e. For sector
width w = pi/3 > 157/150, the angular Jacobian numerator obeys

    cross(v, dv/d(theta)) = det(M) + cross(v, (dM/dt)*u) / w
      >= |v| * (1-e - 2*e/w)
      >= (1-e) * (1-e - 2*e / (157/150))
       = 116137/39250000 > 0.

The output hue derivative is at least 116137/70687837 after division by
|v|^2 <= (1+e)^2. In the box, adjacent radial destination gaps are at least
36 degrees and their sum telescopes to 360. The straight-line homotopy
I+s*(M-I) sends every input direction to a nonzero vector, so the complete
circle map has the identity's degree one. Strictly increasing hue with
degree one gives a unique source ray for every output hue. M multiplies
radius on that ray by |v|>0. Undo this planar operation first. The remaining
exposure is a common positive scale on J_A, a and b that depends only on
their ratios, recoverable before undoing the scale.

Outside the box, each sector uses the determinant quadratic and an interval
lower bound on the angular Jacobian. Continuously interpolated M(t) also
turns the fixed start ray by less than 180 degrees along a straight segment
avoiding zero. Positive determinant then puts M(t)*u(t) less than 180 degrees
counterclockwise from that ray. A positive sector sweep is therefore below 360
degrees. Its unique positive radial-anchor gap and the six-sector winding test
certify exactly one turn. Exposures across the full allowed range preserve the
same direction-dependent inverse.

This is a real-arithmetic guarantee for the stated box. Settings outside it
remain subject to the runtime floating-point sector guard and are not covered
by this analytic argument.
"""

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from .responses import State, signed_hk
from ..color_core.scaled import Scalar as S, norm


ANCHOR_DEGREES = np.arange(30.0, 360.0, 60.0)
_WIDTH = math.pi / 3.0
_EPSILON_SCALE = 2.0e-6
_CONSERVATIVE_SPREAD = 10.0
_CONSERVATIVE_HUE_OFFSET = 12.0


@dataclass(frozen=True)
class Warp6InvertibilityWitness:
    """Exact rational bounds for the analytically certified settings box."""

    matrix_error_upper: Fraction = Fraction(171, 500)
    determinant_lower: Fraction = Fraction(108241, 250000)
    angular_jacobian_numerator_lower: Fraction = Fraction(116137, 39250000)
    angular_derivative_lower: Fraction = Fraction(116137, 70687837)
    radial_anchor_gap_lower_degrees: Fraction = Fraction(36)


@dataclass(frozen=True)
class Warp6Settings:
    """Six exposure and bend anchors with a shared base saturation pivot."""

    exposure_stops: tuple = (0.0,) * 6
    radial_spread: tuple = (0.0,) * 6
    radial_hue_offset: tuple = (0.0,) * 6
    perpendicular_spread: tuple = (0.0,) * 6
    perpendicular_hue_offset: tuple = (0.0,) * 6
    half_influence_saturation: float = 0.25
    exposure_bend: tuple = (0.5,) * 6

    def __post_init__(self):
        bounds = (
            ("exposure_stops", -0.5, 0.5),
            ("exposure_bend", 0.35, 1.0),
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
        if not 0.05 <= self.half_influence_saturation <= 1.0:
            raise ValueError("half_influence_saturation must be between 0.05 and 1")

    @property
    def active(self):
        return any(any(value != 0.0 for value in getattr(self, name))
                   for name in ("exposure_stops", "radial_spread",
                                "radial_hue_offset", "perpendicular_spread",
                                "perpendicular_hue_offset"))

    @property
    def conservative_invertibility_witness(self):
        """Exact proof bounds when this grade lies in the conservative box."""
        return conservative_witness(self)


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
    if conservative_witness(settings) is not None:
        return gaps
    matrices = tuple(_anchor(settings, index) for index in range(6))
    for index in range(6):
        if not _sector_valid(matrices[index], matrices[(index + 1) % 6], index):
            return None
    return gaps


def conservative_witness(settings):
    """Return the analytic invertibility witness for the proven control box.

    The wider DCTL parameter limits remain available. Settings outside this
    box are handled by the matching numerical sector guard, whose result is
    not represented as an analytic witness.
    """
    if not isinstance(settings, Warp6Settings):
        raise TypeError("settings must be Warp6Settings")
    for values in (settings.radial_spread, settings.perpendicular_spread):
        if any(abs(value) > _CONSERVATIVE_SPREAD for value in values):
            return None
    for values in (settings.radial_hue_offset, settings.perpendicular_hue_offset):
        if any(abs(value) > _CONSERVATIVE_HUE_OFFSET for value in values):
            return None
    return Warp6InvertibilityWitness()


def _wrap_degrees(angle):
    return angle - 360.0 * math.floor(angle / 360.0)


def _inverse_fraction(left, right, sector, destination, wanted, gap):
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        direction = _direction(math.radians(float(ANCHOR_DEGREES[sector]) + 60.0 * middle))
        value = (left + (right - left) * middle) @ direction
        angle = math.degrees(math.atan2(value[1], value[0])) - destination
        offset = _wrap_degrees(angle - 0.5 * gap + 180.0) + 0.5 * gap - 180.0
        if offset < wanted:
            low = middle
        else:
            high = middle
        if high - low < 2.0e-14:
            break
    return 0.5 * (low + high)


class Warp6:
    """Forward and inverse six-anchor Warp on cone-chart coordinates."""

    def __init__(self, settings=Warp6Settings()):
        self.settings = settings
        self.conservative_witness = conservative_witness(settings)
        gaps = certificate(settings)
        if gaps is None:
            raise ValueError("Warp6 settings are outside the accepted invertible domain")
        self.gaps = gaps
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

        def fade(pivot):
            return chroma_squared / (chroma_squared + (pivot * height)**2)

        def interpolate(values):
            return values[sector] + fraction * (values[(sector + 1) % 6] - values[sector])

        radius = interpolate(self.settings.exposure_bend)
        bend = fade(radius)
        # The bend peaks at S = radius. Overshoot and reversal are intentional.
        weight = fade(self.settings.half_influence_saturation) + (
            2. * (.5 - radius) * 4. * bend * (1. - bend))
        return weight * interpolate(self.settings.exposure_stops)

    def _sector(self, hue, inverse):
        settings = self.settings
        if inverse:
            position = _wrap_degrees(hue - 30.0 - settings.radial_hue_offset[0])
            sector = 0
            while sector < 5 and position >= self.gaps[sector]:
                position -= self.gaps[sector]
                sector += 1
            destination = 30.0 + 60.0 * sector + settings.radial_hue_offset[sector]
            fraction = (position, sector, destination)
            return fraction
        position = _wrap_degrees(hue - 30.0) / 60.0
        sector = min(5, int(math.floor(position)))
        return position - sector, sector, None

    def _map_one(self, value, inverse):
        point = np.asarray(value, dtype=np.float64)
        opponent = point[1:3].copy()
        if opponent[0] == 0.0 and opponent[1] == 0.0:
            return point, 1.0
        hue = math.degrees(math.atan2(opponent[1], opponent[0]))
        fraction, sector, destination = self._sector(hue, inverse)
        if inverse:
            wanted = fraction
            fraction = _inverse_fraction(
                self.matrices[sector], self.matrices[(sector + 1) % 6],
                sector, destination, wanted, self.gaps[sector])
        matrix = self.matrices[sector] + fraction * (
            self.matrices[(sector + 1) % 6] - self.matrices[sector])
        if inverse:
            determinant = float(np.linalg.det(matrix))
            adjusted = np.array((
                _cross(opponent, matrix[:, 1]),
                _cross(matrix[:, 0], opponent),
            )) / determinant
        else:
            adjusted = matrix @ opponent
        source = adjusted if inverse else opponent
        stops = self._weighted_stops(point[0], source, sector, fraction)
        gain = 2.0 ** (-stops if inverse else stops)
        return np.array((point[0], adjusted[0], adjusted[1])) * gain, gain

    def map(self, values, inverse=False):
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1:] != (3,) or not np.isfinite(values).all():
            raise ValueError("Warp6 values must be finite triples")
        result = np.empty_like(values)
        gains = np.empty(values.shape[:-1], dtype=np.float64)
        for index, point in enumerate(values.reshape(-1, 3)):
            mapped, gain = self._map_one(point, inverse)
            result.reshape(-1, 3)[index] = mapped
            gains.flat[index] = gain
        return result, gains

    def forward(self, values):
        return self.map(values, False)[0]

    def inverse(self, values):
        return self.map(values, True)[0]

    def apply_state(self, state, inverse=False):
        chart = np.concatenate((state.ja[..., None], state.q[..., 1:]), axis=-1)
        mapped, gains = self.map(chart, inverse)
        chroma = np.hypot(mapped[..., 1], mapped[..., 2])
        mapped[..., 0] = signed_hk(mapped[..., 0], chroma)
        energy = np.asarray(state.energy, dtype=np.float64) * gains * gains
        return State(mapped, energy)

    def _scaled_map_one(self, point, inverse=False):
        point = list(map(S, point))
        ja, a, b = point
        if not a and not b:
            return point

        scale = max(abs(a), abs(b))
        hue = math.degrees(math.atan2(float(b / scale), float(a / scale)))
        if inverse:
            position = _wrap_degrees(hue - 30.0 - self.settings.radial_hue_offset[0])
            sector = 0
            while sector < 5 and position >= self.gaps[sector]:
                position -= self.gaps[sector]
                sector += 1
            destination = 30.0 + 60.0 * sector + self.settings.radial_hue_offset[sector]
            fraction = _inverse_fraction(
                self.matrices[sector], self.matrices[(sector + 1) % 6],
                sector, destination, position, self.gaps[sector])
        else:
            position = _wrap_degrees(hue - 30.0) / 60.0
            sector = min(5, int(math.floor(position)))
            fraction = position - sector
        left, right = self.matrices[sector], self.matrices[(sector + 1) % 6]
        matrix = left + fraction * (right - left)
        if inverse:
            determinant = float(np.linalg.det(matrix))
            adjusted_a = (_cross((a, b), matrix[:, 1]) / determinant)
            adjusted_b = (_cross(matrix[:, 0], (a, b)) / determinant)
        else:
            adjusted_a = S(matrix[0, 0]) * a + S(matrix[0, 1]) * b
            adjusted_b = S(matrix[1, 0]) * a + S(matrix[1, 1]) * b
        source = (adjusted_a, adjusted_b) if inverse else (a, b)
        stops = self._weighted_stops(ja, source, sector, fraction)
        gain = S(-stops if inverse else stops).exp2()
        return [ja * gain, adjusted_a * gain, adjusted_b * gain]

    def scaled_apply(self, q, ja, inverse=False):
        chart = self._scaled_map_one((ja, q[1], q[2]), inverse)
        chroma = norm(chart[1:])
        return [signed_hk(chart[0], chroma), *chart[1:]], chart[0]

