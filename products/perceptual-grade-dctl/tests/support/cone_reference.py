"""Float64 equations at the Resolve cone-response wire and XYZ export boundaries."""
import numpy as np

from color_tools.perceptual_grade_core.model.hk_guard import guard
from color_tools.perceptual_grade_reference.appearance import Appearance, CAT16, response_constants
from color_tools.perceptual_grade_reference.model import (
    WHITES, adaptation, rgb_matrix, xyz_from_xy,
)
from color_tools.perceptual_grade_reference.responses import GAMMA, INVERSE, OPPONENT, State, eccentricity, signed_hk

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


def output_shoulder(chroma, ja, amount, knee, curve):
    height = abs(ja)
    start = height * knee
    if amount == 0. or chroma <= start:
        return chroma
    if height == 0.:
        return 0.
    excess = chroma - start
    if curve == "rational":
        return start + excess * height / (height + amount * excess)
    scaled_excess = amount * excess / height
    if scaled_excess == 0.:
        return chroma
    return start + excess * (-np.expm1(-scaled_excess) / scaled_excess)


def limited_output(state, amount, knee, curve, gamut):
    to_rgb = output_gamut_matrix(gamut)
    result = np.empty_like(state.q)
    for index, (point, ja) in enumerate(zip(state.q, state.ja)):
        if ja <= 0.:
            result[index] = 0.
            continue
        if ja >= CUBE_WHITE_J:
            result[index] = 1024. * WHITE
            continue

        a, b = point[1:]
        chroma = np.hypot(a, b)
        if chroma == 0.:
            result[index] = to_xyz(response(ja, 0., 0.))
            continue

        source_xyz = to_xyz(response(ja, a, b))
        source_rgb = to_rgb @ source_xyz
        source_inside = np.isfinite(source_rgb).all() and np.all((source_rgb >= 0.) & (source_rgb <= 1024.))
        mapped = output_shoulder(chroma, ja, amount, knee, curve)
        if source_inside:
            if mapped == chroma:
                result[index] = source_xyz
            else:
                gain = mapped / chroma
                result[index] = to_xyz(response(ja, a * gain, b * gain))
            continue

        capacity, boundary_xyz = output_cube_boundary(ja, a, b, chroma, to_rgb)
        if mapped >= capacity:
            result[index] = boundary_xyz
        else:
            gain = mapped / chroma
            result[index] = to_xyz(response(ja, a * gain, b * gain))
    return result


def output(wire, amount=0., knee=.4, *, curve="rational", limit=True, gamut=0, hk_repair=False):
    if (type(limit) is not bool or type(hk_repair) not in (bool, int) or
            hk_repair not in (False, True, 0, 1) or not 0 <= gamut <= 2 or
            not np.isfinite(amount) or not 0. <= amount <= 4. or
            not np.isfinite(knee) or not 0. <= knee <= 2. or
            curve not in ("rational", "exponential")):
        raise ValueError("Invalid output gamut controls")
    hk_repair = bool(hk_repair)
    physical = appearance(wire)
    energy = physical.ja * abs(physical.ja)
    if hk_repair:
        q, repaired = guard(physical.q, energy, energy)
    else:
        q, repaired = physical.q.copy(), energy.copy()
    state = State(q, repaired)
    if limit:
        return limited_output(state, amount, knee, curve, gamut)
    ja = state.ja
    ab = state.q[..., 1:]
    chroma = np.linalg.norm(ab, axis=-1)
    mapped = np.array([output_shoulder(c, j, amount, knee, curve) for c, j in zip(chroma, ja)])
    gain = np.divide(mapped, chroma, out=np.ones_like(mapped), where=chroma > 0.)
    changed = ((mapped != chroma) | (repaired != energy)
               | np.any(state.q != physical.q, axis=-1))
    result = np.asarray(wire, dtype=np.float64).copy()
    result[changed] = response(ja[changed], ab[changed, 0] * gain[changed], ab[changed, 1] * gain[changed])
    result = to_xyz(result)
    return result
