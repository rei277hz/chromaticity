"""Float64 B24 Output with offline inversion of the continuous HK density ray."""
from importlib.resources import files
import json

import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, b24_cone, chart, linear, responses
from . import b15_reference as t17


with files(__package__).joinpath("hk.npy").open("rb") as stream:
    TABLES = np.load(stream, allow_pickle=False).astype(float)
BOUNDS = json.loads(files(__package__).joinpath("hk.json").read_text())["monotone_bounds"]


def coordinates(xyz):
    ja, a, b = chart.reference_enter(np.asarray(xyz, float) @ linear.XYZ_D65_TO_AP1.T).T
    c = np.hypot(a, b)
    return ja, c, np.arctan2(b, a), responses.signed_hk(ja, c)


def _ramp(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3. - 2.*t)


def _compress(height, c, angle, gamut, strength, knee, density):
    table = TABLES[b24_cone.GAMUTS.index(gamut)]

    def boundary(h):
        return b24_cone.lookup(table, np.rad2deg(angle), np.maximum(0., h))

    b = boundary(height)
    p = c / np.where(c + b > 0., c + b, 1.)
    edge = height * np.exp2(4. * density * (.5 - p))
    cb = boundary(edge)
    width = (1. - knee) * cb
    x = np.maximum(c - knee * cb, 0.) / np.where(width > 0., width, 1.)
    target = np.minimum(c, knee * cb + width * x / (1. + np.sqrt(x))**2)
    out = c + strength * (target - c)
    if density == 0.:
        return height, out

    # Invert raw chroma directly. There is no discrete cell search or
    # interpolation in this reference, even for colors past the boundary.
    left = np.zeros_like(p)
    right = p.copy()
    for _ in range(48):
        t = .5 * (left + right)
        at = edge * np.exp2(4. * density * (t - .5))
        below = t * boundary(at) < (1. - t) * out
        left = np.where(below, t, left)
        right = np.where(below, right, t)
    moved = edge * np.exp2(4. * density * (right - .5))
    return np.where((height > 0.) & (out < c), moved, height), out


def apply(xyz, variant, gamut, strength, knee, density):
    """Apply Output before optional clipping, with the DCTL's float32 slider inputs."""
    strength, knee, density = np.asarray([strength, knee, density], "f4").astype(float)
    xyz = np.asarray(xyz, float)
    if strength == 0.:
        return xyz
    matrix = ap1_guard.gamut_matrix(gamut)
    rgb = xyz @ matrix.T
    peak = rgb.max(axis=1)
    fallback = (1. - strength) * xyz + (strength * np.minimum(peak, 0.))[:, None] * t17.WHITE
    if variant == "C2":
        # The visible part follows the unmodified HK shoulder. Only the
        # signed excess fades in linear light, outside that operation.
        inverse = np.linalg.inv(matrix).T
        positive = np.maximum(rgb, 0.) @ inverse
        result = apply(positive, "A", gamut, strength, knee, density)
        result += (1. - strength) * (np.minimum(rgb, 0.) @ inverse)
        return np.where((peak > 0.)[:, None], result, fallback)
    debt = np.maximum(-rgb.min(axis=1), 0.)
    ja, c, angle, height = coordinates(xyz)
    if variant in ("B", "C"):
        j2, c2, h2, hk2 = coordinates(np.maximum(rgb, 0.) @ np.linalg.inv(matrix).T)
        w = strength * _ramp(1. - 2. * np.maximum(ja, 0.) / np.where(j2 > 0., j2, 1.))
        w = np.where((debt > 0.) & (j2 > 0.), w, 0.)
        delta = (h2 - angle + np.pi) % (2. * np.pi) - np.pi
        angle += np.where(c2 > 0., w * np.minimum(2. * (1. + np.cos(delta)), 1.) * delta, 0.)
        if variant == "C":
            height -= w * np.maximum(height - hk2, 0.)

    h, out = _compress(height, c, angle, gamut, strength, knee, density)
    base = np.sqrt(responses.HK * out)
    # The sign of the achromatic coordinate may change during compression.
    u = h - base
    j = np.sign(u) * np.sqrt(np.abs(u) * (np.abs(u) + 2. * base))
    recovered = t17.polar(j, out, np.rad2deg(angle))
    weight = np.where(debt > 0., _ramp(peak / np.where(debt > 0., debt, 1.)), 1.)
    result = weight[:, None] * recovered + (1. - weight[:, None]) * fallback
    return np.where(((out >= c) & (peak > 0.))[:, None], xyz, result)
