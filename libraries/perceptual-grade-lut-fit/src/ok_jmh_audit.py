"""Validate ACES JMh gamut interpolation independently of fitting."""
import math

import numpy as np

from . import ap1_guard, b16_cone as grid, linear, pg01_spec as spec
from .ok_jmh import (
    _AB_TO_RESPONSE, _FL, _GAMMA, _TO_CONES, _WHITE, _direct, _matrix, _primaries, _table,
    calibration, enter, leave, nits,
)


def _lowest_cell(table, matrix, hue, bounds):
    """Compare log slopes at a common interior point near the lowest cell bound."""
    edge, _, row, col = np.unravel_index(np.argmin(bounds), np.shape(bounds))
    lo, hi = grid._response_grid(1)[row:row + 2]
    # Stay on the chosen side of the moving edge, avoiding both singular
    # one-sided derivatives at the knots and evaluating at the true ridge.
    u = lo + (hi - lo) * np.linspace(.001, .999, 129)
    corners = hue[row:row + 2, col:col + 2]
    side = .001 if edge == 0 else .999
    angles = np.interp(u, [lo, hi], corners @ [1. - side, side])
    r = .5 * u / (1. - u)
    step = 1.e-7
    pair = r * np.exp(np.array([[-step], [step]]) / _GAMMA)
    positions = pair / (pair + .5)
    j, _, i, _ = grid._cell(table, angles, positions, np)
    if not np.all((j == row) & (i == col)):
        raise ValueError("JMh log slope probe left the selected cell")
    sampled = pair * grid._ratio(table, angles, positions, np)
    slopes = np.log(sampled[1] / sampled[0]) / (2. * step)
    k = slopes.argmin()
    # Differentiate the limiting linear RGB channel F(r, M) = 0 implicitly
    # at the direct crossing. Its cone responses are r + M * direction.
    angle = np.deg2rad(angles[k])
    direction = _AB_TO_RESPONSE @ [np.cos(angle), np.sin(angle)]
    ratio = _direct(matrix, angles[k], u[k])
    s = r[k] * (1. + ratio * direction)
    p = np.where(s <= .5, s / np.maximum(1. - s, .5), 4. * s - 1.)
    derivative = p**(1. / .42 - 1.) / np.maximum(1. - s, .5)**2
    limiting = matrix[(matrix @ p**(1. / .42)).argmin()] * derivative
    direct = -limiting.sum() / (limiting @ direction) / (_GAMMA * ratio)

    def luminance(position):
        if position == 1.:
            return None
        radius = .5 * position / (1. - position)
        return float(nits(100. * (radius / _WHITE)**_GAMMA))

    return dict(row=int(row), sector_knot=int(col), nits_range=[luminance(lo), luminance(hi)],
                nits=luminance(u[k]), hue=float(angles[k] % 360.),
                table_log_slope=float(slopes[k]), direct_log_slope=float(direct))


def _density_bounds(table, matrix):
    """Bound d log M_limit / d log |J| in every cell and at both sides of each ridge."""
    hue = grid._angles(table[:, :3], 1)
    hue = np.column_stack((hue, hue[:, :1] + 360.))
    value = np.column_stack((table[:, 3:], table[:, 3]))

    def rows(a):
        return np.stack([a[:-1], a[1:]])

    def product(a, b, c):
        # Cubic coefficients in the shared basis (1-t)^(3-i) t^i.
        p = a[0] * b[0]
        q = a[0] * b[1] + a[1] * b[0]
        r = a[1] * b[1]
        return np.stack((p * c[0], p * c[1] + q * c[0], q * c[1] + r * c[0], r * c[1]))

    u = rows(grid._response_grid(1)[:, None])
    width = rows(np.diff(hue, axis=1))
    difference = rows(np.diff(value, axis=1))
    # At fixed hue the change of the bilinear reciprocal radius D over
    # a row fraction is ΔD - Δh dD/dh, including motion of the hue knots.
    # Dividing by D gives a ratio of linear functions in the angular
    # fraction, so its extrema are on the two curved hue edges.
    bounds = []
    for edge in (slice(None, -1), slice(1, None)):
        d = rows(value[:, edge])
        shift = np.diff(hue[:, edge], axis=0)
        # B = r/D, du/dlog(r) = u(1-u). Positive denominator coefficients
        # make the ratio a weighted average of the coefficient ratios.
        slope = (d[1] - d[0]) * width - shift * difference
        denominator = product(d, width, (u[1] - u[0],) * 2)
        if not np.all(denominator > 0.):
            raise ValueError("Degenerate JMh capacity cell")
        bounds.append((1. - product(u, 1. - u, slope) / denominator) / _GAMMA)
    limits = (float(np.min(bounds)), float(np.max(bounds)))
    # Relative Chroma's Density displacement contributes 4x/(1+x)² ∈ [0,1].
    minimum = min(1. + math.log(2.) * d * e for d in (spec.DENSITY_MIN, spec.DENSITY_MAX) for e in limits)
    if not minimum > 0.:
        raise ValueError(f"Uncertified JMh capacity elasticity {limits}")
    # Capacity itself may decrease slightly with lightness near a ridge.
    # A negative log slope is permitted provided absolute M still falls
    # monotonically as Strength rises throughout the full Density range.
    candidate = np.min(bounds, axis=(0, 1)) < 0.
    return dict(elasticity=limits, min_log_slope=minimum, lowest_cell=_lowest_cell(table, matrix, hue, bounds),
                possible_negative_slope_cells=int(candidate.sum()))


def _boundary_audit(gamut):
    matrix = _matrix(gamut)
    table = _table(gamut).astype(float)
    # Hold out random off-grid samples plus a dense sweep on both sides
    # of the true primary ridges, where interpolation is most sensitive.
    rng = np.random.default_rng(203)
    rows = (np.arange(2048) + .5) / 2048
    ridges = _primaries(matrix, rows)
    angles = ridges[..., None] + np.array([-.1, -.01, 0., .01, .1])
    u = np.r_[rng.random(65536), np.broadcast_to(rows[:, None, None], angles.shape).ravel()]
    hue = np.r_[rng.random(65536) * 360., angles.ravel()]
    limit = grid._ratio(table, hue, u, np)
    relative = limit / _direct(matrix, hue, u) - 1.
    radius = .5 * u / (1. - u)
    angle = np.deg2rad(hue)
    ab = (limit * radius)[:, None] * np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    points = np.column_stack((100. * (radius / _WHITE)**_GAMMA, ab))
    rgb = np.asarray(leave(points)) @ (ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65).T
    floor = rgb.min(axis=1) / np.max(np.abs(rgb), axis=1)
    if not (relative.max() <= 1.e-10 and floor.min() >= -1.e-10):
        raise ValueError(f"{gamut} JMh cone overestimate {relative.max()}, minimum {floor.min()}")
    worst = relative.argmin()
    return dict(knots=table.shape[0] * grid.KNOTS, samples=len(hue), minimum_rgb_fraction=float(floor.min()),
                max_overestimate=float(relative.max(initial=0.)), max_loss=float(-relative.min()),
                p99_loss=float(np.percentile(-relative, 99.)), worst_hue=float(hue[worst] % 360.),
                worst_u=float(u[worst]), **_density_bounds(table, matrix))


def audit():
    """Signed conversion, extended highlights and gamut diagnostics beyond the fit charts."""
    axis = [-16., -1., -.02, -1.e-8, 0., 1.e-8, .02, .18, 1., 5., 16.]
    scene = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    # Include either side of the opening and far into its unbounded branch.
    scene = np.vstack((scene, np.array([-1.e5, -4.e3, -3.e3, 3.e3, 4.e3, 1.e5])[:, None] * np.ones(3)))
    points = np.asarray(enter(scene))
    error = np.abs(np.asarray(leave(points)) - scene) / (1. + np.abs(scene))
    opened = np.any((_FL * np.abs(scene @ _TO_CONES.T))**.42 > 27.13, axis=1)
    if not error.max() < 1.e-10:
        raise ValueError(f"JMh signed round trip failed at {error.max()}")
    gamuts = {g: _boundary_audit(g) for g in grid.GAMUTS}
    return dict(calibration=calibration(), signed_samples=len(scene), max_error=float(error.max()),
                opened_samples=int(opened.sum()), gamuts=gamuts,
                min_log_slope=min(row["min_log_slope"] for row in gamuts.values()))
