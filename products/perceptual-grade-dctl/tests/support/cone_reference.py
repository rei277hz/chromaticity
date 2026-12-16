"""Float64 equations at the Resolve cone-response wire and XYZ export boundaries."""
from functools import lru_cache
import numpy as np

from color_tools.perceptual_grade_reference.appearance import Appearance, CAT16, response_constants
from color_tools.perceptual_grade_reference.model import (
    WHITES, adaptation, rgb_matrix, xyz_from_xy,
)
from color_tools.perceptual_grade_reference.responses import GAMMA, INVERSE, OPPONENT, State, eccentricity, signed_hk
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


def soft_gamut_chroma(ja, chroma, a, b, softness, curve, gamut, limit=True):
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
    if curve == "rational":
        mapped = start + excess * span / (span + excess)
    else:
        mapped = start + span * (-np.expm1(-excess / span))
    return mapped


def soft_gamut_lightness(ja, softness, curve, limit=True):
    if not limit:
        return ja
    if softness <= 0.:
        return min(max(ja, 0.), CUBE_WHITE_J)
    start = CUBE_WHITE_J * (1. - softness)
    span = CUBE_WHITE_J - start
    if ja <= start:
        return ja
    excess = ja - start
    if curve == "rational":
        mapped = start + excess * span / (span + excess)
    else:
        mapped = start + span * (-np.expm1(-excess / span))
    return min(mapped, CUBE_WHITE_J - max(CUBE_WHITE_J * 1.e-5, 1.e-3))


def inverse_soft_gamut_lightness(ja, softness, curve, limit=True):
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
    if curve == "rational":
        return start + span * excess / (span - excess)
    return start - span * np.log1p(-excess / span)


def inverse_soft_gamut_chroma(ja, chroma, opponents, softness, curve, gamut, limit):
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
    if curve == "rational":
        return start + span * fraction / (1. - fraction)
    return start - span * np.log1p(-fraction)


def inverse_output_shoulder(saturation, amount, knee, curve):
    if amount == 0. or saturation <= knee:
        return saturation
    fraction = amount * (saturation - knee)
    if fraction >= 1.:
        raise ValueError("The saturation shoulder has no finite inverse")
    if curve == "rational":
        return knee + (saturation - knee) / (1. - fraction)
    return knee - np.log1p(-fraction) / amount


def output(wire, density=0., amount=0., knee=.4, softness=0., *, curve="rational",
           gamut=0, limit=True, inverse=False):
    if (not 0 <= gamut <= 2 or
            not np.isfinite(density) or not -.3 <= density <= .3 or
            not np.isfinite(amount) or not 0. <= amount <= 4. or
            not np.isfinite(knee) or not 0. <= knee <= 2. or
            not np.isfinite(softness) or not 0. <= softness <= .5 or
            curve not in ("rational", "exponential")):
        raise ValueError("Invalid output gamut controls")
    wire = np.asarray(wire, dtype=np.float64)
    physical = appearance(from_xyz(wire) if inverse else wire)
    ja = physical.ja
    ab = physical.q[..., 1:]
    chroma = np.hypot(ab[:, 0], ab[:, 1])
    result = np.empty((len(ja), 3), dtype=np.float64)
    for index, (source_ja, source_ab, source_chroma) in enumerate(zip(ja, ab, chroma)):
        if inverse:
            if ((limit and source_ja <= 0.) or source_ja == 0.
                    or (limit and source_ja >= CUBE_WHITE_J)):
                raise ValueError("Gamut endpoints do not have an exact inverse")
            pre_soft_ja = inverse_soft_gamut_lightness(source_ja, softness, curve, limit)
            if source_chroma == 0.:
                result[index] = response(pre_soft_ja, 0., 0.)
                continue
            pre_gamut_chroma = inverse_soft_gamut_chroma(
                pre_soft_ja, source_chroma, source_ab, softness, curve, gamut, limit)
            height = abs(pre_soft_ja)
            if height == 0.:
                if density != 0. or amount != 0.:
                    raise ValueError("Zero-lightness chromatic output has no exact inverse")
                result[index] = response(pre_soft_ja, *source_ab)
                continue
            output_saturation = pre_gamut_chroma / height
            input_saturation = inverse_output_shoulder(output_saturation, amount, knee, curve)
            weight = np.clip(1. - output_saturation / input_saturation, 0., 1.)
            gain = 10. ** (-density * weight)
            input_ja = pre_soft_ja / gain
            input_chroma = input_saturation * abs(input_ja)
            # `source_ab` is the chroma vector after the gamut shoulder.  The
            # inverse saturation and density gains are applied relative to
            # that returned vector.  `pre_gamut_chroma` is the recovered
            # pre-shoulder radius, so using it as the scale denominator would
            # attenuate the inverse whenever gamut softness is active.
            result[index] = response(input_ja, *(source_ab * input_chroma / source_chroma))
            continue

        shoulder = output_shoulder(source_chroma, source_ja, amount, knee, curve)
        weight = (np.clip(1. - shoulder / source_chroma, 0., 1.)
                  if source_chroma > 0. and amount > 0. else 0.)
        gain = 10. ** (-density * weight)
        output_ja = soft_gamut_lightness(source_ja * gain, softness, curve, limit)
        output_chroma = shoulder * gain
        output_ab = source_ab * (output_chroma / source_chroma if source_chroma > 0. else 1.)
        if limit and output_ja <= 0.:
            result[index] = 0.
        elif output_chroma > 0.:
            mapped = soft_gamut_chroma(output_ja, output_chroma, *output_ab,
                                       softness, curve, gamut, limit)
            result[index] = to_xyz(response(output_ja, *(output_ab * mapped / output_chroma)))
        else:
            result[index] = to_xyz(response(output_ja, *output_ab))
    return result


def _slope_magnitude(height, source, target, slope, soft_knee, shadow, highlight):
    if height == 0. or height >= CUBE_WHITE_J or slope == 0. or source == target:
        return height

    def factor(saturation):
        excess = max(saturation - soft_knee, 0.)
        softened = min(saturation, soft_knee) + excess / (1. + excess / (2.25 - soft_knee))
        return 1. - slope * softened

    headroom = CUBE_WHITE_J - highlight
    if height < shadow:
        position = np.log(shadow) + 1. - shadow / height
    elif height > highlight:
        position = np.log(highlight) + headroom / highlight * (height - highlight) / (CUBE_WHITE_J - height)
    else:
        position = np.log(height)
    position += np.log(factor(source)) - np.log(factor(target))
    if position < np.log(shadow):
        return shadow / (1. + np.log(shadow) - position)
    if position > np.log(highlight):
        excess = position - np.log(highlight)
        return highlight + headroom * excess / (headroom / highlight + excess)
    return np.exp(position)


def _chroma_path(height, chroma, amount, knee, slope, soft_knee, shadow, highlight, inverse):
    """Intersect the path in physical lightness using independent float64 polynomials."""
    if amount == 0. or chroma <= knee * height:
        return height, chroma

    def axis(level):
        if level < shadow:
            return 2. * shadow - shadow**2 / level
        if level > highlight:
            return 2. * highlight - CUBE_WHITE_J + (CUBE_WHITE_J - highlight)**2 / (CUBE_WHITE_J - level)
        return level

    weight = slope / (1. - slope * soft_knee)

    def path(level, radius):
        distance = radius - soft_knee * level
        return axis(level) - weight * distance / (1. + max(0., distance) / 100.)

    def intersect(offset, gradient):
        variable = np.polynomial.Polynomial([0., 1.])
        level = variable
        if position < path(shadow, offset + gradient * shadow):
            low, high = 0., shadow
            numerator = (2. * shadow - position) * level - shadow**2
            denominator = level
        elif position > path(highlight, offset + gradient * highlight):
            low, high = highlight, CUBE_WHITE_J
            level = CUBE_WHITE_J - variable
            denominator = variable
            numerator = ((2. * highlight - CUBE_WHITE_J - position) * denominator
                         + (CUBE_WHITE_J - highlight)**2)
        else:
            low, high = shadow, highlight
            numerator = level - position
            denominator = 1.
        excess = offset + (gradient - soft_knee) * level
        for tapered in (False, True):
            scale = 1. + excess / 100. if tapered else 1.
            equation = numerator * scale - weight * excess * denominator
            for root in equation.roots():
                if not np.isreal(root):
                    continue
                candidate = level(root.real)
                if not low - 1.e-10 <= candidate <= high + 1.e-10:
                    continue
                distance = excess(root.real)
                if abs(distance) <= 1.e-10 or (distance > 0.) == tapered:
                    return candidate
        raise ArithmeticError("No valid intersection on the chroma path")

    tilted = slope != 0. and 0. < height < CUBE_WHITE_J
    if tilted:
        position = path(height, chroma)
    start = knee * (intersect(0., knee) if tilted and knee else height)
    delta = chroma - start
    divisor = 1. + (-amount if inverse else amount) * delta / 100.
    if divisor <= 0.:
        raise ValueError("The chroma shoulder has no finite inverse")
    mapped = start + delta / divisor
    return (intersect(mapped, 0.) if tilted else height), mapped


def output_slope(wire, *, slope=0., soft_knee=1., shadow=10., highlight=985.,
                 amount=0., knee=.4, softness=0., curve="rational", gamut=0,
                 limit=True, inverse=False, chroma_mode=False):
    """Apply a fixed-hue path parameterized by saturation or chroma."""
    if (not -.4 <= slope <= .4 or not 0. <= soft_knee <= 2. or
            not 1. <= shadow <= 1093. or not 2. <= highlight <= 1094. or
            not shadow < highlight < CUBE_WHITE_J or not 0 <= gamut <= 2 or
            not 0. <= amount <= 4. or not 0. <= knee <= 2. or
            not 0. <= softness <= .5 or curve not in ("rational", "exponential")):
        raise ValueError("Invalid slope output controls")
    physical = appearance(from_xyz(wire) if inverse else wire)
    result = np.empty((len(physical.ja), 3), dtype=np.float64)
    for index, (ja, opponents) in enumerate(zip(physical.ja, physical.q[..., 1:])):
        chroma = np.hypot(*opponents)
        unit = opponents / chroma if chroma else opponents
        if inverse:
            if (not chroma_mode and ja == 0.) or (limit and not 0. < ja < CUBE_WHITE_J):
                raise ValueError("Gamut endpoints do not have an exact inverse")
            chroma = inverse_soft_gamut_chroma(ja, chroma, opponents, softness, curve, gamut, limit)
            ja = inverse_soft_gamut_lightness(ja, softness, curve, limit)
        height = abs(ja)
        if chroma_mode:
            mapped, chroma = _chroma_path(height, chroma, amount, knee, slope, soft_knee,
                                          shadow, highlight, inverse)
            ja = np.copysign(mapped, ja)
        elif height == 0.:
            if amount > 0.:
                chroma = 0.
        else:
            source = chroma / height
            if inverse:
                target = inverse_output_shoulder(source, amount, knee, curve)
            else:
                target = output_shoulder(source, 1., amount, knee, curve)
            mapped = _slope_magnitude(height, source, target, slope, soft_knee, shadow, highlight)
            ja = np.copysign(mapped, ja)
            chroma = target * mapped
        if inverse:
            result[index] = response(ja, *(unit * chroma))
        elif limit and ja <= 0.:
            result[index] = 0.
        else:
            ja = soft_gamut_lightness(ja, softness, curve, limit)
            chroma = soft_gamut_chroma(ja, chroma, *(unit * chroma), softness, curve, gamut, limit)
            result[index] = to_xyz(response(ja, *(unit * chroma)))
    return result
