"""Float64 equations at the Resolve cone-response wire and XYZ export boundaries."""
import numpy as np

from color_tools.perceptual_grade_core.model.hk_guard import guard
from color_tools.perceptual_grade_reference.appearance import Appearance, CAT16, response_constants
from color_tools.perceptual_grade_reference.export import OutputCompressionSettings, compress_saturation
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


def limited_output(state, compression, gamut):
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

        # Solve as far as both the input and the configured shoulder require.
        # Compute the transfer in saturation units, independently of the DCTL.
        saturation = chroma / ja
        probe = max(chroma, ja * compression.ceiling) if compression.enabled else chroma
        radius, boundary_xyz = output_cube_boundary(ja, a, b, probe, to_rgb)
        boundary = radius / ja
        mapped = min(saturation, boundary)
        if compression.enabled and saturation > compression.knee and boundary > compression.knee:
            width = min(compression.ceiling, boundary) - compression.knee
            excess = saturation - compression.knee
            mapped = compression.knee + width / (1. + width / excess)
        result[index] = (boundary_xyz if mapped == boundary else
                         to_xyz(response(ja, a * (mapped / saturation), b * (mapped / saturation))))
    return result


def hk_mapped_radius(ja, a, b, compression, limit, gamut):
    chroma = np.hypot(a, b)
    start = abs(ja) * compression.knee
    shoulder = compression.enabled and chroma > start
    if not limit:
        if shoulder:
            excess = chroma - start
            width = abs(ja) * (compression.ceiling - compression.knee)
            return start + width * excess / (width + excess)
        return chroma
    if ja <= 0. or ja >= CUBE_WHITE_J:
        return 0.
    if chroma == 0.:
        return 0.
    upper = ja * compression.ceiling if shoulder else chroma
    capacity, _ = output_cube_boundary(ja, a, b, upper, output_gamut_matrix(gamut))
    if not shoulder:
        return min(chroma, capacity)
    if capacity <= start:
        return capacity
    excess = chroma - start
    width = capacity - start
    return start + width * excess / (width + excess)


def hk_lift_output(output, source, mode, compression, limit, gamut, strength):
    source_chroma = np.linalg.norm(source.q[:, 1:], axis=-1)
    h = source.q[:, 0]
    ja = source.ja
    result = output.copy()
    for index, (energy, height, chroma, a, b, achromatic) in enumerate(
            zip(source.energy, h, source_chroma, source.q[:, 1], source.q[:, 2], ja)):
        mapped_chroma = hk_mapped_radius(achromatic, a, b, compression, limit, gamut)
        reduction = max(0., chroma - mapped_chroma)
        if height <= 0. or reduction <= 0. or (limit and achromatic <= 0.):
            continue
        if mode == 1:
            allocation = .44 * min(height**2, max(energy, 0.))
        else:
            allocation = .44 * height**2
        missing = 66. * reduction
        lift = strength * allocation * missing / np.hypot(2. * allocation, missing) \
            if allocation > 0. else 0.
        if lift <= 0.:
            continue

        lifted_energy = energy + lift
        lifted_ja = np.sign(lifted_energy) * np.sqrt(abs(lifted_energy))
        if limit and lifted_ja <= 0.:
            result[index] = 0.
            continue
        if limit and lifted_ja >= CUBE_WHITE_J:
            result[index] = 1024. * WHITE
            continue
        radius = hk_mapped_radius(lifted_ja, a, b, compression, limit, gamut)
        gain = radius / chroma if chroma > 0. else 1.
        result[index] = to_xyz(response(lifted_ja, a * gain, b * gain))
    return result


def output(wire, compression=OutputCompressionSettings(), *, density=0.,
           limit=True, gamut=0, hk_lift_mode=0, lift_strength=1.):
    if type(limit) is not bool or not 0 <= gamut <= 2 or hk_lift_mode not in (0, 1, 2):
        raise ValueError("Invalid output gamut controls")
    if not np.isfinite(lift_strength) or not 0. <= lift_strength <= 2.:
        raise ValueError("Invalid saturated color lift strength")
    if not -.4 <= density <= 1.:
        raise ValueError("Invalid subtractive density")
    physical = appearance(wire)
    energy = physical.ja * abs(physical.ja)
    if hk_lift_mode == 0:
        q, repaired = guard(physical.q, energy, energy)
    else:
        q, repaired = physical.q.copy(), energy.copy()
    if compression.enabled and density != 0.:
        ja = np.sign(repaired) * np.sqrt(abs(repaired))
        chroma = np.hypot(q[:, 1], q[:, 2])
        start = abs(ja) * compression.knee
        active = chroma > start
        width = abs(ja[active]) * (compression.ceiling - compression.knee)
        excess = chroma[active] - start[active]
        weight = (excess / chroma[active]) * (excess / (width + excess))
        gain = 10. ** (-density * weight)
        q = q.copy()
        q[active, 0] = signed_hk(ja[active] * gain, chroma[active] * gain)
        q[active, 1:] *= gain[:, None]
        repaired = repaired.copy()
        repaired[active] *= gain ** 2
    state = State(q, repaired)
    if limit:
        result = limited_output(state, compression, gamut)
        return result if hk_lift_mode == 0 else hk_lift_output(
            result, state, hk_lift_mode, compression, limit, gamut, lift_strength)
    graded = compress_saturation(state, compression)
    changed = np.any(graded.q != physical.q, axis=-1) | (graded.energy != energy)
    result = np.asarray(wire, dtype=np.float64).copy()
    result[changed] = response(graded.ja[changed], graded.q[changed, 1], graded.q[changed, 2])
    result = to_xyz(result)
    return result if hk_lift_mode == 0 else hk_lift_output(
        result, state, hk_lift_mode, compression, limit, gamut, lift_strength)
