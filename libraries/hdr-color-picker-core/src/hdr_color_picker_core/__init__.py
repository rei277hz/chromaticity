"""Scene-linear picking with the browser's modCAM16-HK appearance coordinates."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from types import MappingProxyType

import numpy as np

from ..color_core import linear

REFERENCE_WHITE_J = 100.0
HDR_PEAK = 1000.0 / 203.0
SATURATION_AXIS_SCALE = 34.09902169100728 / 75.0
CUBE_RELATIVE_EPSILON = 1e-6
SURROUND_C = .525
SURROUND_N_C = .8
HK_COEFFICIENT = 66.0
FL = .46646834500532247
AW = 31.7941491565276
Z = 1.48 + np.sqrt(.1)
CAT16 = np.array(linear.CAT16)
CAT16_INVERSE = np.array(linear.ICAT16)
OPPONENT_TO_COMPRESSED = np.array([[460., 451., 288.], [460., -891., -261.], [460., -220., -6300.]]) / 1403
ADAPTATION = 1 / (CAT16 @ linear.xyz(linear.D65))

XYZ_TO_P3 = ((2.493496911941425, -.931383617919124, -.402710784450717),
             (-.829488969561575, 1.762664060318347, .023624685841944),
             (.035845830243784, -.076172389268042, .956884524007687))
XYZ_TO_ACESCG = linear.mm(linear.xyz_to_rgb('ACEScg'), linear.bradford(linear.D65, linear.ACES_WHITE))
ACESCG_TO_XYZ = linear.inverse(XYZ_TO_ACESCG)

ACESCG = 'ACESCG'
REC709_SDR = 'REC709_SDR'
P3_SDR = 'P3_SDR'
P3_HDR = 'P3_HDR'
REC2020_HDR = 'REC2020_HDR'


@dataclass(frozen=True)
class Mode:
    number: int
    label: str
    peak: float
    xyz_to_rgb: tuple


# Retain the browser's identifiers for the direct cubes and use 0 for AP1.
MODES = MappingProxyType({
    ACESCG: Mode(0, 'ACEScg', 1024., XYZ_TO_ACESCG),
    REC709_SDR: Mode(5, 'Direct Rec.709 SDR', 1., linear.xyz_to_rgb('Linear Rec.709')),
    P3_SDR: Mode(6, 'Direct P3-D65 SDR', 1., XYZ_TO_P3),
    P3_HDR: Mode(7, 'Direct P3-D65 HDR', HDR_PEAK, XYZ_TO_P3),
    REC2020_HDR: Mode(8, 'Direct Rec.2020 HDR', HDR_PEAK, linear.xyz_to_rgb('Linear Rec.2020')),
})


def _hyperbolic(v):
    power = (FL * v / 100)**.42
    return 400 * power / (27.13 + power)


LOW = _hyperbolic(.26)
HIGH = _hyperbolic(150.)
SLOPE = 1.68 * 27.13 * FL * (FL * 150 / 100)**-.58 / (27.13 + (FL * 150 / 100)**.42)**2


def _response(v):
    return np.where(v < .26, LOW * v / .26 + .1,
                    np.where(v > 150, HIGH + SLOPE * (v - 150) + .1,
                             _hyperbolic(np.maximum(v, 0)) + .1))


def _inverse_response(v):
    v = v - .1
    base = np.maximum(27.13 * v / (400 - v), 0)
    return np.where(v < LOW, .26 * v / LOW,
                    np.where(v > HIGH, 150 + (v - HIGH) / SLOPE, 100 / FL * base**(1 / .42)))


def _eccentricity(h):
    return (1 - .0582 * np.cos(h) - .0258 * np.cos(2*h) - .1347 * np.cos(3*h) + .0289 * np.cos(4*h)
            - .1475 * np.sin(h) - .0308 * np.sin(2*h) + .0385 * np.sin(3*h) + .0096 * np.sin(4*h))


_RADIUS_BELOW_ONE = np.nextafter(1.0, 0.0)


def disk_hue_saturation(x, y):
    """Return hue in radians and raw saturation C / |J_A| from the centered disk."""
    radius = np.hypot(x, y)
    with np.errstate(invalid='ignore', divide='ignore'):
        saturation = SATURATION_AXIS_SCALE * radius / np.sqrt((1 - radius) * (1 + radius))
    return np.arctan2(-x, y), np.where(radius < 1, saturation, np.nan)


def code_to_xyz(code):
    """Decode (..., 3) absolute J_HK and centered disk coordinates into XYZ-D65."""
    code = np.asarray(code, dtype=np.float64)
    if code.shape[-1:] != (3,):
        raise ValueError('Picker coordinates require a final dimension of three')
    jhk, x, y = np.moveaxis(code, -1, 0)
    hue, u = disk_hue_saturation(x, y)
    with np.errstate(all='ignore'):
        denominator = np.hypot(jhk, HK_COEFFICIENT / 2 * u) + HK_COEFFICIENT / 2 * u
        ja = np.divide(jhk * jhk, denominator, out=np.zeros_like(jhk), where=denominator > 0)
        chroma = u * ja
        opponent_radius = chroma * AW / (35 * 43 * SURROUND_N_C * _eccentricity(hue))
        opponent = np.stack((AW * (ja / 100)**(1 / (SURROUND_C * Z)) + .305,
                             opponent_radius * np.cos(hue), opponent_radius * np.sin(hue)), axis=-1)
        compressed = opponent @ OPPONENT_TO_COMPRESSED.T
        xyz = (_inverse_response(compressed) / ADAPTATION) @ CAT16_INVERSE.T / 100
    valid = (jhk >= 0) & np.isfinite(jhk) & np.isfinite(u) & np.isfinite(xyz).all(axis=-1)
    xyz = np.where((jhk == 0)[..., None], 0., xyz)
    return np.where(valid[..., None], xyz, np.nan)


def _appearance(xyz):
    """Return signed J_A, chroma and hue for XYZ-D65 samples."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape[-1:] != (3,):
        raise ValueError('XYZ requires a final dimension of three')
    with np.errstate(all='ignore'):
        r, g, b = np.moveaxis(_response((xyz * 100) @ CAT16.T * ADAPTATION), -1, 0)
        a = r - 12*g/11 + b/11
        opponent_b = (r + g - 2*b) / 9
        hue = np.arctan2(opponent_b, a)
        achromatic = (2*r + g + .05*b - .305) / AW
        ja = 100 * np.sign(achromatic) * np.abs(achromatic)**(SURROUND_C * Z)
        chroma = 35 * (43 * SURROUND_N_C * _eccentricity(hue) * np.hypot(a, opponent_b)) / AW
    return ja, chroma, hue


def xyz_to_code(xyz):
    """Encode the positive-achromatic appearance branch independently of the mode."""
    xyz = np.asarray(xyz, dtype=np.float64)
    ja, chroma, hue = _appearance(xyz)
    black = (xyz == 0).all(axis=-1)
    with np.errstate(all='ignore'):
        jhk = np.hypot(ja, np.sqrt(HK_COEFFICIENT * chroma))
        raw_saturation = np.divide(chroma, ja, out=np.zeros_like(chroma), where=ja > 0)
        radius = np.minimum(raw_saturation / np.hypot(SATURATION_AXIS_SCALE, raw_saturation),
                            _RADIUS_BELOW_ONE)
        x, y = -radius * np.sin(hue), radius * np.cos(hue)
    valid = (np.isfinite(xyz).all(axis=-1) & np.isfinite(jhk) & (ja > 0)
             & np.isfinite(raw_saturation) & (np.hypot(x, y) < 1))
    code = np.where(black[..., None], 0., np.stack((jhk, x, y), axis=-1))
    return code, black | valid


def xyz_to_acescg(xyz):
    """Map XYZ-D65 to scene-linear AP1 using Bradford white adaptation."""
    return np.asarray(xyz, dtype=np.float64) @ np.asarray(XYZ_TO_ACESCG).T


def _cube_contains(rgb, peak):
    tolerance = CUBE_RELATIVE_EPSILON * np.maximum(1., np.max(np.abs(rgb), axis=-1))
    return (np.isfinite(rgb).all(axis=-1) & (np.min(rgb, axis=-1) >= -tolerance)
            & (np.max(rgb, axis=-1) <= peak + tolerance))


def source_valid(xyz, mode):
    """Return membership in the selected linear RGB cube."""
    gamut = MODES[mode]
    rgb = np.asarray(xyz, dtype=np.float64) @ np.asarray(gamut.xyz_to_rgb).T
    return _cube_contains(rgb, gamut.peak)


@lru_cache(maxsize=len(MODES))
def j_hk_max(mode):
    """Conservative lightness bound for the mode's entire RGB cube."""
    gamut = MODES[mode]
    corners = np.array(list(product((0., gamut.peak), repeat=3)))
    xyz = corners @ np.asarray(linear.inverse(gamut.xyz_to_rgb)).T
    # Cone extrema occur at cube corners. The response is monotone, so the
    # enclosing response box also bounds the opponent axes in the interior.
    response = _response((xyz * 100) @ CAT16.T * ADAPTATION) - .1
    lo, hi = response.min(axis=0), response.max(axis=0)

    def max_abs(weights):
        a, b = lo * weights, hi * weights
        return max(abs(np.minimum(a, b).sum()), abs(np.maximum(a, b).sum()))

    ja = 100 * (max_abs((2., 1., .05)) / AW)**(SURROUND_C * Z)
    a = max_abs((1., -12/11, 1/11))
    b = max_abs((1/9, 1/9, -2/9))
    # Upper bound from the sum of the absolute Fourier coefficients.
    chroma = 35 * 43 * SURROUND_N_C * 1.474 * np.hypot(a, b) / AW
    return int(np.ceil(np.hypot(ja, np.sqrt(HK_COEFFICIENT * chroma))))


@dataclass(frozen=True)
class Pick:
    """Scene-linear values are available when the selected cube contains the pick."""
    xyz: tuple
    rgb: tuple
    acescg: tuple
    valid: bool


def evaluate(j, x, y, mode):
    gamut = MODES[mode]
    xyz = code_to_xyz((j, x, y))
    rgb = xyz @ np.asarray(gamut.xyz_to_rgb).T
    valid = bool(_cube_contains(rgb, gamut.peak))
    scene = xyz_to_acescg(xyz) if valid else (np.nan,) * 3
    return Pick(tuple(xyz), tuple(rgb), tuple(scene), valid)


def from_acescg(rgb, mode):
    """Return appearance coordinates and selected-cube validity for scene-linear AP1."""
    xyz = np.asarray(rgb, dtype=np.float64) @ np.asarray(ACESCG_TO_XYZ).T
    code, valid = xyz_to_code(xyz)
    return code, valid & source_valid(xyz, mode)


def slice_dimensions(width, height):
    width, height = int(width), int(height)
    if width < 1 or height < 1 or width * height > 4096 * 4096:
        raise ValueError('Slice dimensions must be positive and at most 16M pixels')
    return width, height


def slice_source(j, width, height, mode):
    """Return double-precision source XYZ and its authoritative gamut mask."""
    width, height = slice_dimensions(width, height)
    x = 2 * np.arange(width) / (width - 1) - 1 if width > 1 else np.array([0.])
    y = 1 - 2 * np.arange(height) / (height - 1) if height > 1 else np.array([0.])
    xx, yy = np.meshgrid(x, y)
    xyz = code_to_xyz(np.stack((np.full_like(xx, j), xx, yy), axis=-1))
    return xyz, source_valid(xyz, mode)


def render_slice(j, width, height, mode):
    """Top-to-bottom scene-linear AP1 RGBA with transparent black outside the cube."""
    xyz, valid = slice_source(j, width, height, mode)
    output = np.zeros((*valid.shape, 4), dtype=np.float32)
    output[valid, :3] = xyz_to_acescg(xyz[valid])
    output[..., 3] = valid
    return output
