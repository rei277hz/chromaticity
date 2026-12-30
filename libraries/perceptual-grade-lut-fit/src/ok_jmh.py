"""PG study chart based on the ACES 2 input JMh conversion.

Reference: aces-aswf/aces-core 069b0bc3e1f6c62820f19fdae2fecec3f4fc0f80,
lib/Lib.Academy.OutputTransform.ctl, init_JMhParams and RGB_to_JMh.
Keep native M and signed cone responses. Extend J and the cone domain for
invertible grading. ACES display rendering and AP1 clipping are separate.
"""
from functools import lru_cache
import math

import jax.numpy as jnp
import numpy as np

from color_tools.color_core import linear as color
from . import ap1_guard, b16_cone as grid, chart, linear, pg01_spec as spec, responses


_CAM16_PRI = ((.8336, .1735), (2.3854, -1.4659), (.087, -.125))
_REF = 100.
_LA = 100.
_YB = 20.
_DIM = (.9, .59, .9)
_GAMMA = _DIM[1] * (1.48 + math.sqrt(_YB / _REF))
_K4 = (1. / (5. * _LA + 1.))**4
_FL = .2 * _K4 * (5. * _LA) + .1 * (1. - _K4)**2 * (5. * _LA)**(1. / 3.)
_WHITE = _FL**.42 / (27.13 + _FL**.42)
_M = 400. * 43. * _DIM[2]
_AB_TO_RESPONSE = responses.INVERSE[:, 1:] / _M


def _adapted_cones():
    # Use the Academy's sharpened primaries. Normalizing each cone by its
    # response to ACES white cancels the CAM16 basis white (.333, .333).
    # AP1 and AP0 have the same white so AP1 → AP0 → XYZ collapses to AP1 → XYZ.
    columns = np.array([(x, y, 1. - x - y) for x, y in _CAM16_PRI]).T
    matrix = np.linalg.solve(columns, color.rgb_to_xyz("ACEScg"))
    return matrix / matrix.sum(axis=1, keepdims=True)


_TO_CONES = _adapted_cones()
_TO_AP1 = np.linalg.inv(_TO_CONES)


def calibration():
    """Metadata for the native ACES model and its two grading extensions."""
    return dict(reference_luminance=_REF, adapting_luminance=_LA, background=_YB,
                surround=list(_DIM), gamma=_GAMMA, fl=_FL, scene_white_nits=spec.REFERENCE,
                chroma_scale=1., opponent_gain=_M, white_response=_WHITE, open_response=.5,
                signed_lightness=True, primaries=[list(xy) for xy in _CAM16_PRI])


def _response(cones):
    # Open t/(1+t) at the half-response point with a C¹ tangent in t.
    t = (_FL * jnp.where(cones == 0., 1., jnp.abs(cones)))**.42 / 27.13
    return jnp.sign(cones) * jnp.where(t <= 1., t / (1. + t), .25 * (1. + t))


def _expand(response):
    r = jnp.abs(response)
    t = jnp.where(r <= .5, r / jnp.maximum(1. - r, .5), 4. * r - 1.)
    return jnp.sign(response) * (27.13 * t)**(1. / .42) / _FL


def _height(response):
    return 100. * chart._signed_power(response / _WHITE, _GAMMA)


def _radius(height):
    return _WHITE * chart._signed_power(height / 100., 1. / _GAMMA)


def neutral(nits):
    """Map PG's signed scene luminance in nits to J, with J=100 at 203 nits."""
    return _height(_response(jnp.asarray(nits, dtype=jnp.float64) / spec.REFERENCE))


def nits(height):
    return spec.REFERENCE * _expand(_radius(jnp.asarray(height, dtype=jnp.float64)))


def enter(scene):
    """Signed ACEScg to (J, M cos h, M sin h), retaining M even at J=0."""
    rgb = jnp.asarray(scene, dtype=jnp.float64)
    gray = rgb[..., 1:2]
    cones = gray + (rgb - gray) @ _TO_CONES.T
    r, g, b = jnp.moveaxis(_response(cones), -1, 0)
    x, z = r - g, b - g
    return jnp.stack((_height(g + (2. * x + .05 * z) / 3.05),
                      _M * (x + z / 11.), (_M / 9.) * (x - 2. * z)), axis=-1)


def leave(points):
    """Algebraic inverse, including arbitrary edits outside the ACES response domain."""
    points = jnp.asarray(points, dtype=jnp.float64)
    response = _radius(points[..., :1]) + points[..., 1:] @ _AB_TO_RESPONSE.T
    cones = _expand(response)
    gray = cones[..., 1:2]
    return gray + (cones - gray) @ _TO_AP1.T


def _matrix(gamut):
    return ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65 @ _TO_AP1


def _primaries(matrix, u):
    """Trace the three pure RGB ridges in the signed chart's positive half."""
    powers = np.geomspace(1.e-12, 1.e12, 16385)[:, None, None] * np.linalg.inv(matrix).T**.42
    response = np.where(powers <= 1., powers / (1. + powers), .25 * (1. + powers))
    ab = response @ responses.OPPONENT.T
    hue = np.rad2deg(np.arctan2(ab[..., 1], ab[..., 0])) % 360.
    radius = response @ np.array([2., 1., .05]) / 3.05
    position = radius / (radius + .5)
    angles = np.stack([np.interp(u, position[:, i], hue[:, i]) for i in range(3)], axis=-1)
    if not np.all(np.diff(angles, axis=-1) > 0.):
        raise ValueError("Unordered JMh primary hues")
    return angles


def _direct(matrix, hue, u):
    """Offline M/radius crossing for the new chart, including both limiting rows."""
    angle, u = np.broadcast_arrays(np.deg2rad(hue), u)
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1) @ _AB_TO_RESPONSE.T
    lo = np.zeros_like(angle)
    hi = -1. / direction.min(axis=-1)
    u = u[..., None]
    t = 1. - u
    inverse = t / np.where(u == 0., 1., u)
    # Divide out the common scale before expanding the three responses.
    # This keeps both u=0 and u=1 finite while locating the first RGB zero.
    for _ in range(28):
        q = .5 * (lo + hi)
        s = np.maximum(0., 1. + q[..., None] * direction)
        low = u * s < t
        power = np.where(low, s * t / np.where(low, 2. * t - u * s, 1.), 2. * s - inverse)
        inside = (power**(1. / .42) @ matrix.T).min(axis=-1) >= 0.
        lo, hi = np.where(inside, q, lo), np.where(inside, hi, q)
    return lo


@lru_cache(maxsize=3)
def _table(gamut):
    """Calibrate one 33 × 96 moving-ridge table outside the traced evaluator."""
    matrix = _matrix(gamut)
    samples = 4
    u = grid._response_grid(samples)[:, None]
    ridges = _primaries(matrix, u[:, 0])
    hue = grid._angles(ridges, samples)
    exact = _direct(matrix, hue, u)
    table = np.column_stack((ridges[::samples], 1. / exact[::samples, ::samples])).astype(np.float32)
    # Shrink all four corners by each cell's largest observed overestimate.
    j, _, i, _ = grid._cell(table, hue, u, np)
    excess = grid._ratio(table, hue, u, np) / exact - 1.
    cell = np.zeros((grid.INTERVALS, grid.KNOTS))
    np.maximum.at(cell, (j, i), excess)
    row = np.maximum(cell, np.roll(cell, 1, axis=1))
    guard = np.maximum(np.pad(row, ((0, 1), (0, 0))), np.pad(row, ((1, 0), (0, 0))))
    table[:, 3:] *= 1. + 1.25 * guard + .0005
    if not np.all(np.isfinite(table) & (table > 0.)):
        raise ValueError(f"Invalid {gamut} JMh cone table")
    table.flags.writeable = False
    return table


@lru_cache(maxsize=1)
def tables():
    data = np.stack([_table(g) for g in grid.GAMUTS])
    data.flags.writeable = False
    return data


def capacity(hue, light, gamut):
    """Read native M capacity by hue in degrees and signed J, with no solver."""
    table = jnp.asarray(_table(gamut), dtype=jnp.float64)
    radius = jnp.abs(_radius(jnp.asarray(light, dtype=jnp.float64)))
    angle = jnp.asarray(hue, dtype=jnp.float64)
    return radius * grid._ratio(table, angle, radius / (radius + .5), jnp)
