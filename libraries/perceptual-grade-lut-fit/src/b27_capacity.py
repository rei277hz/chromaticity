"""B27 direct Output laws in the open, signed PG appearance chart."""
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np

from color_tools.color_core import linear, modcam16


LAWS = ("relative", "absolute")
GAMUTS = ("ap1", "rec2020", "rec709")
FL, AW = modcam16.viewing(203.)
GAMMA = modcam16.GAMMA
_WHITE = np.asarray(linear.CAT16) @ linear.xyz(linear.D65)
_TO_CONES = np.asarray(linear.CAT16) / _WHITE[:, None]
_TO_XYZ = np.asarray(linear.ICAT16) * _WHITE
_TILE = 65536


@lru_cache(maxsize=1)
def tables():
    with files(__package__).joinpath("b27_cone.npy").open("rb") as stream:
        data = np.load(stream, allow_pickle=False)
    data.flags.writeable = False
    return data


def capacity(hue, ja, gamut="ap1"):
    """Direct row and sector addressing of the frozen inverse-radius samples."""
    table = tables()[GAMUTS.index(gamut)].astype(np.float64, copy=False)
    height = np.abs(np.asarray(ja, dtype=np.float64))
    radius = (AW / 3.05) * (height / 100.)**(1. / GAMMA)
    x = radius / (radius + 200.) - .5
    a = np.abs(x)
    row = 16. + np.sign(x) * np.minimum(96. * a, np.minimum(4. + 32. * a, 8. + 16. * a))
    j = np.minimum(row.astype(np.int32), 31)
    fy = row - j

    def mix(column):
        low = table[j, column]
        return low + fy * (table[j + 1, column] - low)

    red, green, blue = mix(0), mix(1), mix(2)
    h = np.mod(np.asarray(hue, dtype=np.float64) - red, 360.) + red
    start = np.where(h < green, red, np.where(h < blue, green, blue))
    end = np.where(h < green, green, np.where(h < blue, blue, red + 360.))
    offset = np.where(h < green, 0, np.where(h < blue, 32, 64))
    column = 32. * (h - start) / (end - start)
    i = np.minimum(column.astype(np.int32), 31)
    left = mix(3 + offset + i)
    right = mix(3 + (offset + i + 1) % 96)
    return radius / (left + (column - i) * (right - left))


def _ratio(x, y):
    """Zero for collapsed intervals, including a neutral at black."""
    return np.divide(x, y, out=np.zeros(np.broadcast(x, y).shape), where=y != 0.)


def _shoulder(c, limit, knee, strength):
    start = knee * limit
    excess = np.maximum(0., c - start)
    width = (1. - knee) * limit
    small = np.minimum(excess, width)
    ratio = _ratio(small, np.maximum(excess, width))
    target = np.minimum(limit, start + small / (1. + np.sqrt(ratio))**2)
    blend = (1. - strength) * c + strength * target
    return np.where(c > start, np.minimum(c, blend), c)


def _absolute_position(c, out, cb, density, p):
    """Anchor neutral, boundary and input in a compact chroma coordinate."""
    alpha = 1. / (1. + np.log(2.) * density / GAMMA)

    def compact(value):
        # Evaluate F through a ratio in [0,1] even far beyond the cone.
        r = _ratio(np.minimum(value, cb), np.maximum(value, cb))**alpha
        return np.where(value > cb, 1., r) / (1. + r)

    z, w = compact(c), compact(out)
    below = p * _ratio(w, z)
    # Above the boundary use m*(1-v)+v to avoid cancellation at v=1.
    v = np.clip(_ratio(w - .5, z - .5), 0., 1.)
    m = _ratio(np.maximum(p - .5, 0.), z - .5)
    above = .5 + (p - .5) * _ratio(v, m * (1. - v) + v)
    t = np.where(c <= cb, below, np.where(out <= cb, w, above))
    return np.clip(t, 0., p)


@dataclass(frozen=True)
class _Input:
    points: np.ndarray
    gamut: str
    hue: np.ndarray
    c: np.ndarray
    b: np.ndarray
    p: np.ndarray

    @classmethod
    def prepare(cls, points, gamut):
        points = np.asarray(points, dtype=np.float64)
        ja, a, b = np.moveaxis(points, -1, 0)
        hue = np.rad2deg(np.arctan2(b, a))
        c = np.hypot(a, b)
        limit = capacity(hue, ja, gamut)
        return cls(points, gamut, hue, c, limit, _ratio(c, c + limit))

    def compress(self, knee, density, strength, law):
        ja = self.points[..., 0]
        p, b, c = self.p, self.b, self.c
        d = 4. * density
        if law == "relative":
            out = _shoulder(c, b, knee, strength)
            # Difference of compact chromas without subtracting nearly equal fractions.
            delta = -_ratio(c - out, c + b) * _ratio(b, out + b)
            light = ja * np.exp2(d * delta)
            moved = capacity(self.hue, light, self.gamut)
            gain = _ratio(out, c) * _ratio(moved, b)
        elif law == "absolute":
            boundary = np.abs(ja) * np.exp2(d * (.5 - p))
            cb = capacity(self.hue, boundary, self.gamut)
            out = _shoulder(c, cb, knee, strength)
            t = _absolute_position(c, out, cb, density, p)
            light = ja * np.exp2(d * (t - p))
            gain = _ratio(out, c)
        else:
            raise ValueError(f"Unknown Density law {law}")
        light = np.where(b == 0., ja, light)
        gain = np.where(b == 0., 1. - strength, gain)
        result = np.concatenate((light[..., None], self.points[..., 1:] * gain[..., None]), axis=-1)
        return np.where((out < c)[..., None], result, self.points)


def compress(points, knee, density, strength, law, gamut="ap1"):
    """Map (..., 3) open (J_A, a, b) points at physical slider values."""
    return _Input.prepare(points, gamut).compress(knee, density, strength, law)


def enter_xyz(xyz):
    """Enter the open chart from signed XYZ D65 with Y=1 at 203 nits."""
    cones = np.asarray(xyz, dtype=np.float64) @ _TO_CONES.T
    p = (FL * np.abs(cones))**.42
    magnitude = np.where(p <= 27.13, 400. * p / (27.13 + p), 100. * (1. + p / 27.13))
    r, g, b = np.moveaxis(np.copysign(magnitude, cones), -1, 0)
    achromatic = (2. * r + g + .05 * b) / AW
    ja = 100. * np.copysign(np.abs(achromatic)**GAMMA, achromatic)
    a, b = (r - g) + (b - g) / 11., ((r - b) + (g - b)) / 9.
    factor = 1204. * modcam16.eccentricity(np.arctan2(b, a)) / AW
    return np.stack((ja, factor * a, factor * b), axis=-1)


def exit_xyz(points):
    """Decode the open response directly, including its high-lightness extension."""
    ja, a, b = np.moveaxis(np.asarray(points, dtype=np.float64), -1, 0)
    neutral = (AW / 3.05) * np.copysign((np.abs(ja) / 100.)**(1. / GAMMA), ja)
    gain = AW / (1204. * modcam16.eccentricity(np.arctan2(b, a)))
    axes = np.stack((gain * a, gain * b), axis=-1)
    response = neutral[..., None] + axes @ modcam16.INVERSE[:, 1:].T
    mag = np.abs(response)
    p = 27.13 * np.where(mag <= 200., mag / np.maximum(400. - mag, 200.), mag / 100. - 1.)
    cones = np.copysign(p**(1. / .42) / FL, response)
    return cones @ _TO_XYZ.T


def apply_variants(xyz, gamut, settings):
    """Share chart entry and the incoming capacity of each tile across a review sweep."""
    xyz = np.asarray(xyz)
    pixels = xyz.reshape(-1, 3)
    outputs = {key: np.empty(pixels.shape, dtype=np.float32) for key in settings}
    for first in range(0, len(pixels), _TILE):
        tile = slice(first, first + _TILE)
        incoming = _Input.prepare(enter_xyz(pixels[tile]), gamut)
        for key, state in settings.items():
            moved = incoming.compress(**state)
            changed = np.any(moved != incoming.points, axis=-1)
            result = outputs[key][tile]
            result[:] = pixels[tile]
            result[changed] = exit_xyz(moved[changed])
            if not np.isfinite(result).all():
                raise ValueError(f"Nonfinite XYZ from {key} in {gamut}")
    return {key: values.reshape(xyz.shape) for key, values in outputs.items()}


def apply_xyz(xyz, knee, density, strength, law, gamut="ap1"):
    state = dict(knee=knee, density=density, strength=strength, law=law)
    return apply_variants(xyz, gamut, {law: state})[law]
