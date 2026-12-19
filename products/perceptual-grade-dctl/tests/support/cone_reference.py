"""Float64 equations at the Resolve cone-response wire and XYZ export boundaries."""
import numpy as np

from color_tools.perceptual_grade_reference.appearance import Appearance, CAT16, response_constants
from color_tools.perceptual_grade_reference.model import (
    WHITES, adaptation, rgb_matrix, xyz_from_xy,
)
from color_tools.perceptual_grade_reference.responses import GAMMA, INVERSE, OPPONENT, eccentricity, signed_hk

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


def output(wire, *, gamut=0, limit=True, thresholds=(.8, .8, .8),
           limits=(1., 1., 1.), roll_off=1.2):
    """Independent deficit equation in float64 for comparison with the host."""
    xyz = to_xyz(wire)
    if not limit:
        return xyz
    matrix = output_gamut_matrix(gamut)
    rgb = xyz @ matrix.T
    peak = rgb.max(axis=-1, keepdims=True)
    mapped = np.maximum(rgb, 0.)
    for i, (threshold, reach) in enumerate(zip(thresholds, limits)):
        if reach == 1. or threshold == 1.:
            continue
        active = ((peak[..., 0] > 0.) & (rgb[..., i] < (1. - threshold) * peak[..., 0])
                  & (rgb[..., i] > (1. - reach) * peak[..., 0]))
        a = peak[..., 0][active]
        d = 1. - rgb[..., i][active] / a
        k = 1. - ((1. - threshold) / (reach - threshold)) ** roll_off
        f = threshold + (d - threshold) / (
            1. + k * ((d - threshold) / (1. - threshold)) ** roll_off) ** (1. / roll_off)
        mapped[..., i][active] = np.maximum(mapped[..., i][active], a * (1. - f))
    return mapped @ np.linalg.inv(matrix).T
