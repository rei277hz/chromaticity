"""Analytical reachability of XYZ-D65 correction matrices by PG 0.1 Linear."""
from functools import lru_cache
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from color_tools.color_core import linear as color
from . import linear, pg01_linear, pg01_spec as spec


class Domain(NamedTuple):
    lower: tuple
    upper: tuple


PRODUCT = Domain(*zip(*(spec.LIMITS[name] for name in linear.NAMES), strict=True))
EXPANDED = Domain((-12., 0., 0., -4., -4., -100., -100., -180., -180.),
                  (12., 1., 1., 4., 4., 400., 400., 180., 180.))
DET_MIN = 1.e-6
_TOL = 1.e-10
_CAT = np.asarray(color.CAT16)
_CAT_INV = np.asarray(color.ICAT16)
_WHITE = linear.WHITE_XYZ
_CONES = _CAT @ _WHITE
_AXES = linear.opponent_axes(pg01_linear.AXES)
_PRIMARIES = _AXES.basis[:, 1:].T
_OFFSETS = _PRIMARIES - _WHITE
# Each axis and its quarter turn span Y=0. Recover the coefficients from X,Z.
_TO_POLAR = np.linalg.inv(np.stack((_OFFSETS, _AXES.quarter_turns), axis=-1)[:, (0, 2)])
_Y_MIN = -pg01_linear.WHITE_PLANES[2][2]
_CONE_PLANES = np.asarray(pg01_linear.WHITE_PLANES[4:])


def expand(domain, values):
    """Double just the search limits reached by one or more physical vectors."""
    values = np.asarray(values, dtype=float).reshape(-1, 9)
    low, high = np.array(domain, dtype=float)
    margin = 1.e-6 * (high - low)
    for i in (0, 3, 4):
        if np.any(values[:, i] <= low[i] + margin[i]):
            low[i] *= 2.
        if np.any(values[:, i] >= high[i] - margin[i]):
            high[i] *= 2.
    for i in (5, 6):
        if np.any(values[:, i] >= high[i] - margin[i]):
            high[i] = 2. * (100. + high[i]) - 100.
    return Domain(tuple(low.tolist()), tuple(high.tolist()))


@lru_cache(maxsize=16)
def _white_domain(domain):
    """Clip the chosen source box by the fixed CAT16 and normalized-Y guards."""
    x0, y0 = domain.lower[1:3]
    x1, y1 = domain.upper[1:3]
    y0 = max(_Y_MIN, y0)
    polygon = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for a, b, c in _CONE_PLANES:
        clipped = []
        for p, q in zip(polygon, polygon[1:] + polygon[:1]):
            u, v = a*p[0] + b*p[1] + c, a*q[0] + b*q[1] + c
            if u >= 0.:
                clipped.append(p)
            if u * v < 0.:
                clipped.append(tuple(s + u/(u-v)*(t-s) for s, t in zip(p, q)))
        polygon = clipped
    if len(polygon) < 3:
        raise ValueError("Empty source-white domain")
    vertices = np.asarray(polygon)
    planes = np.vstack((_CONE_PLANES, (0., 1., -y0), (0., -1., y1)))
    lines = -planes[:, (0, 2)] / planes[:, 1, None]
    return (vertices, vertices[:, 0].min(), vertices[:, 0].max(),
            lines[planes[:, 1] > 0.], lines[planes[:, 1] < 0.])


def _white_limits(x, domain, xp):
    _, _, _, lower, upper = _white_domain(domain)
    return xp.max(lower[:, 0] * x + lower[:, 1]), xp.min(upper[:, 0] * x + upper[:, 1])


def _white_margin(xy):
    return float(np.min(_CONE_PLANES[:, :2] @ xy + _CONE_PLANES[:, 2]))


def _violations(values, domain):
    outside = ((values < np.asarray(domain.lower) - _TOL) | (values > np.asarray(domain.upper) + _TOL))
    return [name for name, hit in zip(linear.NAMES, outside, strict=True) if hit]


def contains(values, domain=PRODUCT):
    """Test physical slider bounds and the actual source-white polygon."""
    values = np.asarray(values, dtype=float)
    return bool(values.shape == (9,) and np.isfinite(values).all() and not _violations(values, domain)
                and values[2] >= _Y_MIN - _TOL and _white_margin(values[1:3]) >= -_TOL)


def project(values, domain=PRODUCT):
    """Project an infeasible warm start. Classification never uses this helper."""
    values = np.asarray(values, dtype=float)
    if values.shape != (9,) or not np.isfinite(values).all():
        raise ValueError("Expected nine finite values")
    result = np.clip(values, domain.lower, domain.upper)
    if (not np.array_equal(values[1:3], result[1:3]) or result[2] < _Y_MIN
            or _white_margin(result[1:3]) < 0.):
        vertices = _white_domain(domain)[0]
        edges = np.roll(vertices, -1, axis=0) - vertices
        t = np.sum((values[1:3] - vertices) * edges, axis=1) / np.sum(edges * edges, axis=1)
        points = vertices + np.clip(t, 0., 1.)[:, None] * edges
        result[1:3] = points[np.argmin(np.sum((points - values[1:3])**2, axis=1))]
    return result


def to_unit(values, domain=PRODUCT):
    """Encode a feasible vector. Only explicitly projected warm starts may move."""
    values = np.asarray(values, dtype=float)
    if not contains(values, domain):
        raise ValueError("Linear controls outside domain")
    low, high = np.asarray(domain)
    unit = (values - low) / (high - low)
    _, x0, x1, _, _ = _white_domain(domain)
    x, y = values[1:3]
    y0, y1 = _white_limits(x, domain, np)
    unit[1] = (x - x0) / (x1 - x0)
    unit[2] = (y - y0) / (y1 - y0) if y1 > y0 else 0.
    return np.clip(unit, 0., 1.)


def from_unit(z, domain=PRODUCT, xp=jnp):
    """Map onto the entire source polygon in JAX or in host feasibility checks."""
    z = xp.asarray(z, dtype=xp.float64)
    low, high = np.asarray(domain)
    _, x0, x1, _, _ = _white_domain(domain)
    x = x0 + z[1] * (x1 - x0)
    y0, y1 = _white_limits(x, domain, xp)
    values = low + z * (high - low)
    y = y0 + z[2] * (y1 - y0)
    if xp is np:
        values[1:3] = x, y
        return values
    return values.at[1:3].set(jnp.stack((x, y)))


def _matrix(values, xp):
    """Unprojected native construction shared by evaluation and fitting."""
    x, y = values[1:3]
    source = xp.stack((x, y, 1. - x - y)) / y
    ratios = _CONES / (_CAT @ source)
    cat = xp.eye(3) + (_CAT_INV * (ratios - 1.)) @ _CAT
    angle = xp.deg2rad(values[7:9, None])
    direction = xp.cos(angle) * _OFFSETS + xp.sin(angle) * _AXES.quarter_turns
    targets = (_WHITE + (1. + values[5:7, None] / 100.) * direction) * xp.exp2(-values[3:5, None])
    directional = xp.eye(3) + (targets - _PRIMARIES).T @ _AXES.inverse[1:]
    return xp.exp2(values[0]) * (directional @ cat)


def matrix_from_values(values):
    """Reconstruct from physical controls without clamping or projecting."""
    return _matrix(np.asarray(values, dtype=float), np)


def jax_matrix(values):
    return _matrix(jnp.asarray(values, dtype=jnp.float64), jnp)


def _determinants(matrix):
    rows = np.stack((matrix, _CAT @ matrix @ linear.AP1_TO_XYZ_D65))
    scale = np.max(np.abs(rows), axis=2, keepdims=True)
    return np.linalg.det(rows / np.where(scale > 0., scale, 1.))


def safe(matrix):
    """Match the relative determinant guards on XYZ and AP1-to-cone matrices."""
    matrix = np.asarray(matrix, dtype=float)
    return bool(matrix.shape == (3, 3) and np.isfinite(matrix).all()
                and np.all(np.abs(_determinants(matrix)) > DET_MIN))


def decompose(matrix):
    """Recover the unique controls of an invertible XYZ-D65 matrix, before any limits.

    M⁻¹ W is the unit-Y source white divided by the exposure gain. Removing
    exposure and CAT16 therefore leaves a white-preserving map whose action
    on each primary directly determines Balance, Spread and Heading.
    """
    reasons = []
    result = dict(values=None, reasons=reasons, violations=[], reachable=False, safe=False,
                  det_xyz=None, det_cones=None, condition=None, source_xy=None, cone_margin=None,
                  exposure_gain=None, gains=None, residual=None)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        reasons.append("invalid_matrix")
        return result

    dx, dc = _determinants(matrix)
    result.update(det_xyz=float(dx), det_cones=float(dc))
    if abs(dx) <= DET_MIN:
        reasons.append("xyz_inverse_guard")
    if abs(dc) <= DET_MIN:
        reasons.append("cone_inverse_guard")
    result["safe"] = not reasons
    condition = np.linalg.cond(matrix)
    if np.isfinite(condition):
        result["condition"] = float(condition)
    try:
        q = np.linalg.solve(matrix, _WHITE)
    except np.linalg.LinAlgError:
        reasons.append("singular")
        return result
    if q[1] <= 0. or not np.isfinite(q).all():
        reasons.append("nonpositive_exposure")
        return result
    source = q / q[1]
    if source.sum() <= 0.:
        reasons.append("nonpositive_source_y")
        return result
    xy = source[:2] / source.sum()
    margin = _white_margin(xy)
    result.update(exposure_gain=float(1. / q[1]), source_xy=xy.tolist(), cone_margin=margin)
    if xy[1] < _Y_MIN - _TOL:
        reasons.append("source_y_floor")
    cones = _CAT @ source
    if np.any(cones <= 0.):
        reasons.append("nonpositive_source_cones")
        return result
    if margin < -_TOL:
        reasons.append("source_cone_margin")

    unadapt = np.eye(3) + (_CAT_INV * (cones / _CONES - 1.)) @ _CAT
    targets = _PRIMARIES @ ((matrix * q[1]) @ unadapt).T
    gains = targets[:, 1]
    result["gains"] = gains.tolist()
    for name, gain in zip(("red", "blue"), gains):
        if gain <= 0.:
            reasons.append("nonpositive_" + name + "_gain")
    if np.any(gains <= 0.):
        return result
    offsets = targets / gains[:, None] - _WHITE
    c, s = np.einsum("ijk,ik->ij", _TO_POLAR, offsets[:, (0, 2)]).T
    values = np.array([-np.log2(q[1]), *xy, *-np.log2(gains), *(100. * (np.hypot(c, s) - 1.)),
                       *np.rad2deg(np.arctan2(s, c))])
    residual = np.linalg.norm(matrix_from_values(values) - matrix) / np.linalg.norm(matrix)
    if not np.isfinite(residual) or residual > 1.e-8:
        reasons.append("reconstruction")
    if np.isfinite(residual):
        result["residual"] = float(residual)
    violations = _violations(values, PRODUCT)
    result.update(values=values.tolist(), violations=violations, reachable=not reasons and not violations)
    return result
