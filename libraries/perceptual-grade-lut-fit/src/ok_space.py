"""Signed Oklab charts and first-exit RGB cone boundaries for the PG 0.1 study.

The evaluation coordinates are native. Only the grading chart is calibrated
to PG slider units and only the grading chart opens the Oklch+ chroma pole.
"""
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from . import ap1_guard, chart, linear, pg01_spec as spec


SPACES = ("oklch", "oklch-plus")
# CSS Color 4, conversions.js XYZ_to_OKLab (D65, Y = 1).
_XYZ_LMS = np.array([
    [.8190224379967030, .3619062600528904, -.1288737815209879],
    [.0329836539323885, .9292868615863434, .0361446663506424],
    [.0481771893596242, .2642395317527308, .6335478284694309],
])
_LMS_LAB = np.array([
    [.2104542683093140, .7936177747023054, -.0040720430116193],
    [1.9779985324311684, -2.4285922420485799, .4505937096174110],
    [.0259040424655478, .7827717124575296, -.8086757549230774],
])
_AP1_LMS = _XYZ_LMS @ linear.AP1_TO_XYZ_D65
_LMS_AP1 = np.linalg.inv(_AP1_LMS)
_AB_LMS = np.linalg.inv(_LMS_LAB)[:, 1:]

# Uchida, Oklch+, arXiv:2606.05255v1. Extend the lightness power oddly.
_LIGHT = .73
_RADIAL = .87
_HALF = .34
_KNOTS = 32768


def _plus(space):
    if space not in SPACES:
        raise ValueError(f"Unknown study space {space}")
    return space == "oklch-plus"


def _power(x, exponent, xp=jnp):
    # Zero sensitivity at the singular origin, including under reverse AD.
    return xp.sign(x) * xp.where(x == 0., 1., xp.abs(x))**exponent


def _chroma(c, *, opened, xp):
    t = _power(c / _HALF, _RADIAL, xp)
    bounded = t / (1. + t)
    # Tangent continuation in t at C=.34. Both slopes are 1/4 there.
    return xp.where(t > 1., (1. + t) / 4., bounded) if opened else bounded


def _cartesian(light, ab):
    return jnp.concatenate((light[..., None], ab), axis=-1)


def _plus_axes(ab, *, opened, inverse=False):
    c2 = jnp.sum(ab * ab, axis=-1)
    c = jnp.sqrt(jnp.where(c2 == 0., 1., c2))
    if inverse:
        t = jnp.where(c > .5, 4. * c - 1., c / jnp.maximum(1. - c, .5))
        radius = _HALF * t**(1. / _RADIAL)
    else:
        radius = _chroma(c, opened=opened, xp=jnp)
    # The strictly neutral derivative is singular. Choose reciprocal finite
    # secants to the join so the composite neutral derivative stays identity.
    secant = 2. * _HALF if inverse else .5 / _HALF
    return ab * jnp.where(c2 == 0., secant, radius / c)[..., None]


def _encode(lms, space, *, opened):
    root = _power(lms, 1. / 3.)
    green = root[..., 1:2]
    delta = (root - green) @ _LMS_LAB.T
    light, ab = green[..., 0] + delta[..., 0], delta[..., 1:]
    if _plus(space):
        light = _power(light, _LIGHT)
        ab = _plus_axes(ab, opened=opened)
    return _cartesian(light, ab)


def coordinates(xyz, space):
    """Unscaled Cartesian evaluation coordinates, including bounded C+."""
    xyz = jnp.asarray(xyz, dtype=jnp.float64)
    y = xyz[..., 1:2]
    return _encode(y + (xyz - y * linear.WHITE_XYZ) @ _XYZ_LMS.T, space, opened=False)


@lru_cache(maxsize=2)
def calibration(space):
    """Match median PG chart chroma on the six 75% Rec.709 bars once per chart."""
    level = ((.75 + .099) / 1.099)**(1. / .45)
    bars = np.concatenate((np.eye(3), 1. - np.eye(3))) * level
    xyz = bars @ linear.REC709_TO_XYZ_D65.T
    pg = chart.reference_enter(xyz @ linear.XYZ_D65_TO_AP1.T)
    pg_median = np.median(np.linalg.norm(pg[:, 1:], axis=1))
    lab = np.cbrt(xyz @ _XYZ_LMS.T) @ _LMS_LAB.T
    radii = np.linalg.norm(lab[:, 1:], axis=1)
    if _plus(space):
        radii = _chroma(radii, opened=True, xp=np)
    native = np.median(radii)
    return dict(light_scale=100., chroma_scale=float(pg_median / native),
                pg_bar_median=float(pg_median), native_bar_median=float(native), bar_level=level)


def enter(scene, space):
    """Signed ACEScg to calibrated Grade coordinates, with no display clipping."""
    rgb = jnp.asarray(scene, dtype=jnp.float64)
    gray = rgb[..., 1:2]
    lab = _encode(gray + (rgb - gray) @ _AP1_LMS.T, space, opened=True)
    return _cartesian(100. * lab[..., 0], calibration(space)["chroma_scale"] * lab[..., 1:])


def leave(points, space):
    """Algebraic inverse of the open chart back to signed ACEScg."""
    points = jnp.asarray(points, dtype=jnp.float64)
    light = points[..., 0] / 100.
    ab = points[..., 1:] / calibration(space)["chroma_scale"]
    if _plus(space):
        light = _power(light, 1. / _LIGHT)
        ab = _plus_axes(ab, opened=True, inverse=True)
    lms = (light[..., None] + ab @ _AB_LMS.T)**3
    gray = lms[..., 1:2]
    return gray + (lms - gray) @ _LMS_AP1.T


def neutral(nits, space):
    """Calibrated achromatic height for signed D65 luminance in cd/m²."""
    y = jnp.asarray(nits, dtype=jnp.float64) / spec.REFERENCE
    return 100. * _power(y, (_LIGHT if _plus(space) else 1.) / 3.)


def nits(height, space):
    light = jnp.asarray(height, dtype=jnp.float64) / 100.
    return spec.REFERENCE * _power(light, 3. / (_LIGHT if _plus(space) else 1.))


def _largest_root(a, b, c):
    """Largest real root of x³ + a x² + b x + c via the depressed cubic."""
    shift = a / 3.
    p = b / 3. - shift**2
    q = shift**3 - .5 * shift * b + .5 * c
    discriminant = q**2 + p**3
    # Use the larger Cardano term and recover the other via their product.
    u = -np.copysign(np.cbrt(abs(q) + np.sqrt(np.maximum(discriminant, 0.))), q)
    single = u - p / np.where(u == 0., 1., u)
    r = np.sqrt(np.where(discriminant < 0., -p, 1.))
    triple = 2. * r * np.cos(np.arccos(np.clip(-q / r**3, -1., 1.)) / 3.)
    return np.where(discriminant < 0., triple, single) - shift


def _reciprocal(angle, gamut, step=0.):
    """First exit along a positive chroma ray at unit Oklab L.

    Put t = L/C and d = inverse opponent direction. After division by C³,
    each RGB channel is the cubic F(t,h) = M (t + d(h))³. Decreasing t from
    infinity encounters the largest positive crossing first, even if the
    same channel later reenters, e.g. near the Rec.709 blue primary.
    """
    matrix = ap1_guard.gamut_matrix(gamut) @ np.linalg.inv(_XYZ_LMS)
    d = np.stack((np.cos(angle), np.sin(angle)), axis=-1) @ _AB_LMS.T
    a, b, c = 3. * d @ matrix.T, 3. * d**2 @ matrix.T, d**3 @ matrix.T
    if step:
        # For t >= 0 and r = ||row||, both |d| and |d'| <= r, d'' = -d.
        # The linear interpolation error of F versus hue is bounded by
        # step²/8 times |F''| <= 3 |M| (r t² + 4 r² t + 3 r³).
        r = np.linalg.norm(_AB_LMS, axis=1)
        margin = (3. * step**2 / 8.) * abs(matrix)
        a -= margin @ r
        b -= margin @ (4. * r**2)
        c -= margin @ (3. * r**3)
    leading = matrix.sum(axis=1)
    return _largest_root(a / leading, b / leading, c / leading).max(axis=-1)


@lru_cache(maxsize=3)
def _table(gamut):
    """Conservative periodic radii shared by both charts. No solver in JAX."""
    step = 2. * np.pi / _KNOTS
    roots = _reciprocal(step * np.arange(_KNOTS), gamut, step)
    # For t larger than both guarded endpoint roots all three channel
    # cubics are nonnegative throughout the cell. Guard each knot for
    # both adjacent cells so linear interpolation preserves that guarantee.
    safe = np.maximum.reduce((roots, np.roll(roots, 1), np.roll(roots, -1)))
    radii = (1. - 1.e-10) / safe
    if not np.all(np.isfinite(radii) & (radii > 0.)):
        raise ValueError(f"Invalid {gamut} Oklab cone table")
    radii.flags.writeable = False
    return radii


def _lookup(hue, gamut, xp):
    t = xp.mod(hue, 360.) * (_KNOTS / 360.)
    index = xp.minimum(t.astype(xp.int32), _KNOTS - 1)
    table = xp.asarray(_table(gamut))
    first = table[index]
    return first + (t - index) * (table[(index + 1) % _KNOTS] - first)


def capacity(hue, light, gamut, space):
    """Chart chroma limit for hue in degrees and signed calibrated height."""
    radius = _lookup(jnp.asarray(hue, dtype=jnp.float64), gamut, jnp)
    level = jnp.abs(jnp.asarray(light, dtype=jnp.float64)) / 100.
    if _plus(space):
        c = _chroma(radius * _power(level, 1. / _LIGHT), opened=True, xp=jnp)
    else:
        c = radius * level
    return calibration(space)["chroma_scale"] * c


def _boundary_audit(gamut):
    # Include off-grid probes and each primary, where competing channel
    # constraints meet. Magnitude and sign are covered by homogeneity.
    matrix = ap1_guard.gamut_matrix(gamut)
    primaries = np.cbrt(np.linalg.inv(matrix).T @ _XYZ_LMS.T) @ _LMS_LAB.T
    angles = np.arctan2(primaries[:, 2], primaries[:, 1])
    hue = np.r_[(np.arange(4 * _KNOTS) + .375) * 360. / (4 * _KNOTS), np.rad2deg(angles)]
    angle = np.deg2rad(hue)
    limit = _lookup(hue, gamut, np)
    relative = limit * _reciprocal(angle, gamut) - 1.
    ab = np.stack((np.cos(angle), np.sin(angle)), axis=-1) * limit[:, None]
    rgb = (1. + ab @ _AB_LMS.T)**3 @ (matrix @ np.linalg.inv(_XYZ_LMS)).T
    floor = rgb.min(axis=1) / np.max(np.abs(rgb), axis=1)
    if not (relative.max() <= 1.e-10 and floor.min() >= -1.e-10):
        raise ValueError(f"{gamut} Oklab first-exit interpolation escaped its cone")
    return dict(knots=_KNOTS, samples=len(hue), minimum_rgb_fraction=float(floor.min()),
                max_overestimate=float(relative.max(initial=0.)), max_loss=float(-relative.min()),
                p99_loss=float(np.percentile(-relative, 99.)),
                worst_hue=float(hue[relative.argmin()] % 360.))


def audit():
    """Conversion and boundary diagnostics independent of training and validation."""
    axis = [-16., -1., -.02, -1.e-8, 0., 1.e-8, .02, .18, 1., 5., 16.]
    scene = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    spaces = {}
    for space in SPACES:
        points = np.asarray(enter(scene, space))
        error = np.abs(np.asarray(leave(points, space)) - scene) / (1. + np.abs(scene))
        # For +, d log(C+) / d log(C) <= .87 on either side of the join.
        # In Relative Chroma the Density multiplier 4x/(1+x)² is at most 1.
        elasticity = _RADIAL / _LIGHT if _plus(space) else 1.
        slope = 1. + np.log(2.) * spec.DENSITY_MIN * elasticity
        if not (error.max() < 1.e-10 and slope > 0.):
            raise ValueError(f"{space} signed conversion or absolute-chroma bound failed")
        scale = calibration(space)
        opened = _plus(space) & (np.linalg.norm(points[:, 1:], axis=1) > .5 * scale["chroma_scale"])
        spaces[space] = dict(calibration=scale, signed_samples=len(scene), max_error=float(error.max()),
                             opened_samples=int(opened.sum()), min_log_slope=float(slope))
    return dict(spaces=spaces, gamuts={g: _boundary_audit(g) for g in ap1_guard.GAMUTS})
