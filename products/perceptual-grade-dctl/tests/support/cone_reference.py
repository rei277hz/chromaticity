"""Float64 equations at the Resolve cone-response wire and XYZ export boundaries."""
from functools import lru_cache
import numpy as np

from color_tools.perceptual_grade_reference.appearance import Appearance, CAT16, response_constants
from color_tools.perceptual_grade_reference.model import (
    WHITES, adaptation, rgb_matrix, xyz_from_xy,
)
from color_tools.perceptual_grade_reference.responses import GAMMA, INVERSE, OPPONENT, State, eccentricity, signed_hk
from color_tools.color_core.output_focus import cusp_table, direct_focus_j, focus_j, focus_slope
from color_tools.color_core.output_capacity import (
    BOUNDARY_MARGIN, LOOKUP_SAFETY_SCALE, capacity_table, lookup_capacity,
)

WHITE = xyz_from_xy(WHITES["D65"])
FL, AW = response_constants(203.)


def from_xyz(xyz):
    cones = (np.asarray(xyz, dtype=np.float64) @ CAT16.T) / (CAT16 @ WHITE)
    power = (FL * abs(cones)) ** .42
    return np.sign(cones) * 400. * power / (27.13 + power)


def to_xyz(response):
    response = np.asarray(response, dtype=np.float64)
    if np.any(abs(response) >= 400.):
        raise ValueError("XYZ conversion requires an open cone-response interval")
    cones = np.sign(response) * (27.13 * abs(response) / (400. - abs(response))) ** (1. / .42) / FL
    return (cones * (CAT16 @ WHITE)) @ np.linalg.inv(CAT16).T


def appearance(response):
    response = np.asarray(response, dtype=np.float64)
    achromatic = response @ np.array([2., 1., .05]) / AW
    ja = 100. * np.sign(achromatic) * abs(achromatic) ** GAMMA
    ab = response @ OPPONENT.T
    ab[np.all(response == response[..., :1], axis=-1)] = 0.
    ab *= (1204. * eccentricity(np.arctan2(ab[..., 1], ab[..., 0])) / AW)[..., None]
    h = signed_hk(ja, np.linalg.norm(ab, axis=-1))
    return Appearance(np.concatenate([h[..., None], ab], axis=-1), ja)


def response(ja, a, b):
    ja, a, b = np.broadcast_arrays(ja, a, b)
    achromatic = AW * np.sign(ja) * (abs(ja) / 100.) ** (1. / GAMMA)
    factor = AW / (1204. * eccentricity(np.arctan2(b, a)))
    return np.stack([achromatic, factor * a, factor * b], axis=-1) @ INVERSE.T


def enter(wire):
    wire = np.asarray(wire, dtype=np.float64)
    if np.any(abs(wire) >= 400.):
        raise ValueError("Grading requires an open cone-response interval")
    chart = np.where(abs(wire) <= 200., wire, np.sign(wire) * 40000. / (400. - abs(wire)))
    return appearance(chart)


def pack(ja, a, b):
    chart = response(ja, a, b)
    magnitude = abs(chart)
    tail = 400. - 40000. / np.maximum(magnitude, 200.)
    return np.sign(chart) * np.where(magnitude <= 200., magnitude, tail)


CUBE_WHITE_J = appearance(from_xyz(np.asarray([WHITE * 1024.]))).ja[0]


def output_gamut_matrix(gamut):
    spaces = ("ACEScg", "Linear Rec.2020", "Linear Rec.709")
    if not 0 <= gamut < len(spaces):
        raise ValueError("Unknown output gamut")
    space = spaces[gamut]
    if space == "ACEScg":
        d65_to_space_white = adaptation(xyz_from_xy(WHITES["D65"]),
                                        xyz_from_xy(WHITES["ACES"]), "Bradford")
    else:
        d65_to_space_white = np.eye(3)
    return np.linalg.inv(rgb_matrix(space)) @ d65_to_space_white


def output_cube_boundary(ja, a, b, upper, to_rgb):
    chroma = np.hypot(a, b)
    if chroma == 0.:
        raise ValueError("An output cube ray requires a chromatic direction")
    direction = np.array([a, b]) / chroma
    neutral = response(ja, 0., 0.)
    axis = response(0., *direction)

    def candidate(radius):
        trial = neutral + axis * radius
        if np.any(abs(trial) >= 400.):
            return None, False
        xyz = to_xyz(trial)
        rgb = to_rgb @ xyz
        legal = np.isfinite(rgb).all() and np.all((rgb >= 0.) & (rgb <= 1024.))
        return xyz, legal

    low, high = 0., upper
    saved, legal = candidate(high)
    if legal:
        return high, saved
    saved, legal = candidate(low)
    if not legal:
        raise ArithmeticError("The neutral output cube ray is outside the gamut")
    for _ in range(56):
        middle = low + (high - low) * .5
        if middle == low or middle == high:
            break
        xyz, legal = candidate(middle)
        if legal:
            low, saved = middle, xyz
        else:
            high = middle
    return low, saved


def output_cube_capacity(ja, a, b, to_rgb):
    upper = max(abs(a) + abs(b), abs(ja) * .01, 1.e-6)
    for _ in range(32):
        _, legal = _output_cube_candidate(ja, a, b, upper, to_rgb)
        if not legal:
            break
        upper *= 2.
    else:
        raise ArithmeticError("Could not bracket an output cube ray")
    low = 0.
    for _ in range(56):
        middle = low + (upper - low) * .5
        if middle == low or middle == upper:
            break
        _, legal = _output_cube_candidate(ja, a, b, middle, to_rgb)
        if legal:
            low = middle
        else:
            upper = middle
    return low


def _output_cube_candidate(ja, a, b, radius, to_rgb):
    chroma = np.hypot(a, b)
    direction = np.array([a, b]) / chroma
    trial = response(ja, 0., 0.) + response(0., *direction) * radius
    if np.any(abs(trial) >= 400.):
        return None, False
    xyz = to_xyz(trial)
    rgb = to_rgb @ xyz
    legal = np.isfinite(rgb).all() and np.all((rgb >= 0.) & (rgb <= 1024.))
    return xyz, legal


@lru_cache(maxsize=3)
def _capacity_table(gamut):
    return capacity_table(FL, AW, output_gamut_matrix(gamut), CUBE_WHITE_J)


def capacity_saturation(ja, a, b, gamut):
    if ja <= 0. or ja >= CUBE_WHITE_J:
        return 0.
    return float(lookup_capacity(_capacity_table(int(gamut)), ja,
                                 np.arctan2(b, a), CUBE_WHITE_J))


def _output_lookup_fix_once(ja, chroma, a, b, gamut, limit):
    if not limit or ja <= 0. or ja >= CUBE_WHITE_J or chroma <= 0.:
        return chroma
    response_value = response(ja, a, b)
    xyz = to_xyz(response_value)
    rgb_matrix = output_gamut_matrix(gamut)
    rgb = rgb_matrix @ xyz
    neutral_rgb = rgb_matrix @ to_xyz(response(ja, 0., 0.))
    secant = rgb - neutral_rgb
    scale = 1.
    for value, delta, neutral in zip(rgb, secant, neutral_rgb):
        if value < 0. and delta < 0.:
            scale = min(scale, max(0., (neutral - BOUNDARY_MARGIN) / -delta))
        elif value > 1024. and delta > 0.:
            scale = min(scale, max(0., (1024. - BOUNDARY_MARGIN - neutral) / delta))
    if scale < 1.:
        scale *= LOOKUP_SAFETY_SCALE
    return chroma * np.clip(scale, 0., 1.)


def _output_lookup_fix(ja, chroma, a, b, gamut, limit):
    return _output_lookup_fix_once(ja, chroma, a, b, gamut, limit)


def soft_gamut_chroma(ja, chroma, a, b, softness, gamut, limit=True):
    if not limit:
        return chroma
    if ja <= 0. or ja >= CUBE_WHITE_J or chroma <= 0.:
        return 0.
    capacity = ja * capacity_saturation(ja, a, b, gamut)
    if softness <= 0.:
        mapped = min(chroma, capacity)
        return _output_lookup_fix(ja, mapped, a * mapped / chroma,
                                  b * mapped / chroma, gamut, limit)
    # Repair the sampled capacity before building the soft shoulder. This
    # keeps the shoulder inside the cube and leaves its inverse exact.
    capacity = _output_lookup_fix(ja, capacity,
                                  a * capacity / chroma,
                                  b * capacity / chroma, gamut, limit)
    start = capacity * (1. - softness)
    span = capacity * softness
    if chroma <= start:
        return chroma
    excess = max(chroma - start, 0.)
    mapped = start + excess * span / (span + excess)
    return mapped


def soft_gamut_lightness(ja, softness, limit=True):
    if not limit:
        return ja
    if softness <= 0.:
        return min(max(ja, 0.), CUBE_WHITE_J)
    start = CUBE_WHITE_J * (1. - softness)
    span = CUBE_WHITE_J - start
    if ja <= start:
        return ja
    excess = ja - start
    mapped = start + excess * span / (span + excess)
    return min(mapped, CUBE_WHITE_J - max(CUBE_WHITE_J * 1.e-5, 1.e-3))


def inverse_soft_gamut_lightness(ja, softness, limit=True):
    if not limit:
        return ja
    if softness <= 0.:
        if ja >= CUBE_WHITE_J:
            raise ValueError("The gamut lightness boundary has no finite inverse")
        return ja
    start = CUBE_WHITE_J * (1. - softness)
    span = CUBE_WHITE_J - start
    excess = ja - start
    if excess <= 0.:
        return ja
    margin = max(CUBE_WHITE_J * 1.e-5, 1.e-3)
    if ja >= CUBE_WHITE_J - margin:
        raise ValueError("The gamut lightness boundary has no finite inverse")
    if excess >= span:
        raise ValueError("The gamut lightness boundary has no finite inverse")
    return start + span * excess / (span - excess)


def inverse_soft_gamut_chroma(ja, chroma, opponents, softness, gamut, limit):
    if not limit or chroma == 0.:
        return chroma
    capacity = ja * capacity_saturation(ja, *opponents, gamut)
    if softness > 0. and capacity > 0.:
        capacity = _output_lookup_fix(ja, capacity, *(opponents * capacity / chroma), gamut, limit)
    start = capacity * (1. - softness)
    span = capacity * softness
    delta = chroma - start
    if delta >= span:
        raise ValueError("The gamut boundary has no finite inverse")
    if delta <= 0.:
        return chroma
    fraction = delta / span
    return start + span * fraction / (1. - fraction)


@lru_cache(maxsize=3)
def focus_table(gamut):
    return cusp_table(FL, AW, output_gamut_matrix(gamut))


def _fixed_path(height, chroma, slope, shadow, highlight, knee):
    """Solve the two reciprocal tails independently with float64 roots."""
    if height == 0. or height >= CUBE_WHITE_J or not slope:
        return knee * height, lambda radius: height
    span = CUBE_WHITE_J - highlight
    axis = height
    if height < shadow:
        axis = 2. * shadow - shadow**2 / height
    elif height > highlight:
        axis = CUBE_WHITE_J - 2. * span + span**2 / (CUBE_WHITE_J - height)
    position = axis - slope * chroma

    def solve(p, rate):
        if shadow <= p / (1. - rate) <= highlight:
            return p / (1. - rate)
        upper = p > (1. - rate) * highlight
        width = span if upper else shadow
        offset = (1. - rate) * CUBE_WHITE_J - p if upper else p
        roots = np.roots([rate, offset - 2. * width, width**2])
        d = min(r.real for r in roots if r.imag == 0. and r.real > 0.)
        return CUBE_WHITE_J - d if upper else d

    return knee * solve(position, slope * knee), lambda radius: solve(position + slope * radius, 0.)


def output(wire, *, slope=0., shadow=10., highlight=985., maximum=.4, distance=1., offsets=None, handles=None,
           amount=0., knee=.4, softness=0., gamut=0, limit=True, inverse=False):
    steer = offsets is not None or handles is not None
    if (not -1. <= slope <= 1. or not 1. <= shadow <= 1093. or not 2. <= highlight <= 1094.
            or not shadow < highlight < CUBE_WHITE_J or not 0 <= gamut <= 2
            or not 0. <= amount <= 4. or not 0. <= knee <= 2. or not 0. <= softness <= .5
            or not .25 <= distance <= 4. or not 0. <= maximum <= 1.
            or (maximum if steer else abs(slope)) * knee > .9000001
            or (handles is not None and (offsets is not None or not np.all(
                (np.asarray(handles) >= 0.) & (np.asarray(handles) <= 100.))))
            or (offsets is not None and not np.all(np.abs(offsets) <= 100.))):
        raise ValueError("Invalid chroma output controls")
    physical = appearance(from_xyz(wire) if inverse else wire)
    result = np.empty((len(physical.ja), 3), dtype=np.float64)
    for index, (ja, opponents) in enumerate(zip(physical.ja, physical.q[..., 1:])):
        chroma = np.hypot(*opponents)
        unit = opponents / chroma if chroma else opponents
        if inverse:
            if limit and not 0. < ja < CUBE_WHITE_J:
                raise ValueError("Gamut endpoints do not have an exact inverse")
            chroma = inverse_soft_gamut_chroma(ja, chroma, opponents, softness, gamut, limit)
            ja = inverse_soft_gamut_lightness(ja, softness, limit)
        height = abs(ja)
        if amount and chroma > knee * height:
            m = slope
            if steer:
                hue = np.degrees(np.arctan2(unit[1], unit[0]))
                focus = (direct_focus_j(hue, handles) if handles is not None else
                         focus_j(focus_table(gamut), hue, offsets, CUBE_WHITE_J))
                m = focus_slope(height, chroma, focus, maximum, distance, shadow, highlight, CUBE_WHITE_J)
            start, solve = _fixed_path(height, chroma, m, shadow, highlight, knee)
            excess = chroma - start
            denominator = 1. + (-amount if inverse else amount) * excess / 100.
            if denominator <= 0.:
                raise ValueError("No finite inverse above the chroma asymptote")
            chroma = start + excess / denominator
            ja = np.copysign(solve(chroma), ja)
        if inverse:
            result[index] = response(ja, *(unit * chroma))
        elif limit and ja <= 0.:
            result[index] = 0.
        else:
            ja = soft_gamut_lightness(ja, softness, limit)
            chroma = soft_gamut_chroma(ja, chroma, *(unit * chroma), softness, gamut, limit)
            result[index] = to_xyz(response(ja, *(unit * chroma)))
    return result
