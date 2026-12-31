"""Offline signed JMh ray intersections for the PG 0.1.3 gamut study."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import colour
import numpy as np

from color_tools.color_core import linear
from . import ap1_guard, b16_cone as grid, ok_jmh, pg013_spec as spec, responses


SPACES = {
    "ap1": "ACEScg", "rec2020": "ITU-R BT.2020", "rec709": "ITU-R BT.709",
    "dwg": "DaVinci Wide Gamut", "ap0": "ACES2065-1",
    "awg3": "ARRI Wide Gamut 3", "awg4": "ARRI Wide Gamut 4",
    "sgamut3": "S-Gamut3", "sgamut3cine": "S-Gamut3.Cine",
}
GAIN = spec.OPPONENT_GAIN
POWER = 1. / .42
# A shared calibration grid includes every knot of the 96, 36 and 72 sample arcs.
SAMPLES = 576
NITS = (.01, 1., 36.54, 203., 1000., 10000.)
HUES = np.arange(3600) * .1
MAX_J = spec.neutral(NITS[-1])
MAX_RADIUS = spec.WHITE_RESPONSE * (MAX_J / 100.)**(1. / spec.GAMMA)
MAX_U = MAX_RADIUS / (MAX_RADIUS + .5)
ROWS = np.linspace(0., MAX_U, 4 * grid.INTERVALS + 1)


def gamut(name):
    space = colour.RGB_COLOURSPACES[SPACES[name]]
    white = linear.ACES_WHITE if name in ("ap0", "ap1") else linear.D65
    np.testing.assert_allclose(space.whitepoint, white, atol=1.e-12, rtol=0.)
    if name in grid.GAMUTS:
        rgb = ap1_guard.gamut_matrix(name)
    else:
        rgb = np.linalg.inv(space.matrix_RGB_to_XYZ) @ linear.bradford(linear.D65, white)
    # The published camera matrices have rounded coefficients.
    np.testing.assert_allclose(rgb @ linear.xyz(linear.D65), 1., atol=2.e-6, rtol=0.)
    matrix = rgb @ spec.CONES_TO_XYZ_D65
    if name in grid.GAMUTS:
        np.testing.assert_allclose(matrix, ok_jmh._matrix(name), atol=1.e-13, rtol=0.)
    return matrix, dict(name=SPACES[name], white=list(white), xyz_d65_to_rgb=rgb.tolist(),
                        source="colour-science " + colour.__version__, adaptation="Bradford")


def directions(hue):
    angle = np.deg2rad(hue)
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1) @ (np.asarray(spec.AB_TO_RESPONSE).T * GAIN)


def _cones(z, d, u, differentiate=False):
    """Scale out (2r/(1-z))**POWER. z=q/(1+q), q=M/(r*GAIN).

    This positive scale preserves RGB signs even for unbounded rays. Evaluate
    the two limiting rows and the far end of each ray by continuity.
    """
    v = 1. - z
    s = v + z * d
    a = np.abs(s)
    t = 1. - u
    high = (u > 0.) & (a * u >= t * v)
    inverse = t / np.where(u == 0., 1., u)
    ratio = a * u / np.where(high | (t * v == 0.), 1., t * v)
    low_den = np.where(high, 1., 2. - ratio)
    f = np.where(high, 2. * a - v * inverse, a / low_den)
    value = np.sign(s) * f**POWER
    if not differentiate:
        return value
    # The scaled inverse response is convex above zero and concave below
    # (the perspective of the original response inverse). Its signed power
    # shares this property. Derivative extrema occur at endpoints or s=0.
    slope = (2. * (d - 1.) + np.sign(s) * np.where(high, 1., ratio**2) * inverse) / low_den**2
    return value, POWER * f**(POWER - 1.) * slope


def _brackets(matrix, d, u):
    """Subdivide only where an RGB interval can hide a crossing or a re-entry."""
    ids = np.arange(len(u))
    lo, hi = np.zeros(len(u)), np.ones(len(u))
    first_lo, first_hi = hi.copy(), hi.copy()
    grazing = np.ones(len(u))
    entries = np.zeros(len(u), np.int32)
    exits = np.zeros_like(entries)
    for depth in range(52):
        a, b = d[ids], u[ids]
        x, dx = _cones(lo[:, None], a, b, True)
        y, dy = _cones(hi[:, None], a, b, True)
        left, right = x @ matrix.T, y @ matrix.T
        crosses = np.sign(x) != np.sign(y)
        lower = np.minimum(dx, dy)
        upper = np.maximum(dx, dy)
        lower = np.where(crosses, np.minimum(0., lower), lower)
        upper = np.where(crosses, np.maximum(0., upper), upper)
        center = (.5 * (lower + upper)) @ matrix.T
        spread = (.5 * (upper - lower)) @ np.abs(matrix).T
        # Use derivative bounds from both ends for non-monotone channels.
        step = (hi - lo)[:, None]
        fall = step * np.minimum(0., center - spread)
        rise = step * np.maximum(0., center + spread)
        positive = np.maximum(left + fall, right - rise) >= 0.
        negative = np.minimum(left + rise, right - fall) < 0.
        resolved = positive | negative | (np.abs(center) >= spread)
        inside_l = np.all(left >= 0., axis=1)
        inside_r = np.all(right >= 0., axis=1)
        # Two outside endpoints with different failing channels can enclose
        # an entire inside interval. Keep splitting until one channel excludes it.
        done = negative.any(axis=1) | (resolved.all(axis=1) & (inside_l | inside_r))
        if depth == 51:
            # At a pure primary two zeroes may coincide to machine precision.
            # Report an ambiguous *later* lobe only when the first exit has
            # already been isolated strictly before the grazing interval.
            touch = ~done & ~inside_l & ~inside_r
            np.minimum.at(grazing, ids[touch], lo[touch])
            done |= touch
        exit_at = done & inside_l & ~inside_r
        np.minimum.at(first_lo, ids[exit_at], lo[exit_at])
        np.minimum.at(first_hi, ids[exit_at], hi[exit_at])
        np.add.at(exits, ids[exit_at], 1)
        np.add.at(entries, ids[done & ~inside_l & inside_r], 1)
        if done.all():
            if not np.all((exits >= entries) & (exits <= entries + 1)):
                raise ValueError("Inconsistent ray transitions")
            if np.any((grazing < 1.) & (first_hi > grazing)):
                raise ValueError("Grazing interval before first exit")
            return first_lo, first_hi, entries, grazing < 1.
        lo, hi, ids = lo[~done], hi[~done], ids[~done]
        mid = .5 * (lo + hi)
        ids, lo, hi = np.tile(ids, 2), np.r_[lo, mid], np.r_[mid, hi]
    raise ValueError(f"Unresolved grazing intersection for {len(ids)} intervals at {u[ids[0]]}, {d[ids[0]]}")


def _trace(matrix, hue, position):
    d, u = directions(hue), position[:, None]
    lo, hi, entries, grazing = _brackets(matrix, d, u)
    finite = lo < 1.
    # Offline only. Never interpret the first zero cone as an RGB zero.
    a, b = d[finite], u[finite]
    left, right = lo[finite], hi[finite]
    for _ in range(45):
        mid = .5 * (left + right)
        inside = (_cones(mid[:, None], a, b) @ matrix.T).min(axis=1) >= 0.
        left, right = np.where(inside, mid, left), np.where(inside, right, mid)
    lo[finite] = left
    # Store GAIN*r/M. Zero represents an infinite connected radius.
    boundary = (1. - lo) / lo
    return np.column_stack((boundary, np.maximum(boundary, -d.min(axis=1)), entries, grazing))


def trace(matrix, hue, position):
    angle, row = np.broadcast_arrays(hue, position)
    data = np.concatenate([_trace(matrix, h, u) for h, u in zip(
        np.array_split(angle.ravel(), 1 + angle.size // 16384),
        np.array_split(row.ravel(), 1 + row.size // 16384), strict=True)])
    return data.T.reshape((4,) + angle.shape)


def _inner_vertices(matrix):
    """Extreme rays of the RGB cone intersected with positive adapted cones."""
    planes = np.vstack((matrix, np.eye(3)))
    corners = []
    for a, b in combinations(planes, 2):
        p = np.cross(a, b)
        p *= np.sign(p.sum())
        if p.sum() > 1.e-10 and (planes @ p).min() >= -1.e-12:
            corners.append(np.maximum(p, 0.) / (matrix @ p).sum())
    vertices = np.array(corners)
    indices = (vertices @ matrix.T).argmax(axis=0)
    return vertices[indices], vertices


def _ridges(vertices, positions):
    """Only ordered, positive-lightness primary traces are interpolation guides."""
    powers = np.geomspace(1.e-12, 1.e12, 16385)[:, None, None] * np.abs(vertices).T**.42
    response = np.sign(vertices).T * np.where(powers <= 1., powers / (1. + powers), .25 * (1. + powers))
    radius = np.array([2., 1., .05]) @ response / 3.05
    ab = responses.OPPONENT @ response
    hue = np.unwrap(np.arctan2(ab[:, 1], ab[:, 0]), axis=0) * (180. / np.pi)
    result = []
    for r, h in zip(radius.T, hue.T, strict=True):
        stop = np.argmax(r > MAX_RADIUS) + 1
        if stop < 2 or (np.diff(r[:stop]) <= 0.).any() or r[0] < 0.:
            continue
        result.append(np.interp(positions, r[:stop] / (r[:stop] + .5), h[:stop] - 360. * np.floor(h[0] / 360.)))
    return np.stack(result, axis=-1) if result else np.empty((len(positions), 0))


def _ordered(ridges):
    return (ridges.shape[1] == 3 and (np.diff(ridges, axis=1) > 0.).all()
            and (ridges[:, -1] < ridges[:, 0] + 360.).all())


def angles(ridges, count):
    end = np.column_stack((ridges[:, 1:], ridges[:, 0] + 360.))
    w = np.arange(count) / count
    return (ridges[..., None] + (end - ridges)[..., None] * w).reshape(len(ridges), -1)


def _probes(primaries, vertices):
    rng = np.random.default_rng(203)
    uniform_h, uniform_u = rng.random(65536) * 360., rng.random(65536) * MAX_U
    rows = (np.arange(2048) + .5) / 2048 * MAX_U
    curves = np.column_stack([_ridges(v, rows) for v in (primaries, vertices)])
    curves = curves[:, np.unique(curves.round(8), axis=1, return_index=True)[1]]
    near = curves[..., None] + np.array([-.1, -.01, 0., .01, .1])
    shipping = grid._response_grid(1)[1:]
    special = np.r_[1.e-8, ROWS[::4], MAX_U - 1.e-8, shipping[shipping < MAX_U]]
    edge = np.r_[np.arange(720) * .5 + .125, -.00001, 0., .00001]
    r = spec.WHITE_RESPONSE * (np.array(list(map(spec.neutral, NITS))) / 100.)**(1. / spec.GAMMA)
    hue = np.r_[uniform_h, near.ravel(), np.tile(edge, len(special)), np.tile(HUES, len(r))]
    u = np.r_[uniform_u, np.broadcast_to(rows[:, None, None], near.shape).ravel(),
              np.repeat(special, len(edge)), np.repeat(np.minimum(MAX_U, r / (r + .5)), len(HUES))]
    return hue, u


def _transitions(matrix):
    """Follow the four largest first-exit changes per slice down to 1/65536 degree."""
    u = (np.arange(96) + .37) * (MAX_U / 96.)
    h = np.arange(361, dtype=float)
    data = trace(matrix, h, u[:, None])
    samples = [np.vstack((np.tile(h, len(u)), np.repeat(u, len(h)), data.reshape(4, -1)))]
    jumps = np.abs(np.diff(data[0], axis=1))
    start = h[np.argsort(jumps, axis=1)[:, -4:]].ravel()
    u = np.repeat(u, 4)
    for level in range(1, 5):
        h = start[:, None] + np.arange(17) / 16.**level
        data = trace(matrix, h, u[:, None])
        samples.append(np.vstack((h.ravel(), np.repeat(u, 17), data.reshape(4, -1))))
        where = np.abs(np.diff(data[0], axis=1)).argmax(axis=1)
        start = h[np.arange(len(h)), where]
    return np.hstack(samples)


def prepare(name):
    matrix, meta = gamut(name)
    primaries = np.linalg.inv(matrix).T
    inner, vertices = _inner_vertices(matrix)
    guides = _ridges(inner, ROWS)
    if not _ordered(guides):
        raise ValueError(f"Unordered inner hue guides for {name}")
    primary = _ridges(primaries, ROWS)
    full = primary if _ordered(primary) else guides
    if name in grid.GAMUTS:
        full = guides = ok_jmh._primaries(matrix, ROWS)
    hue, u = _probes(primaries, vertices)
    true, inside, reentry, grazing = trace(matrix, hue, u)
    meta["transition_probes"] = 0
    if reentry.any():
        extra = _transitions(matrix)
        meta["transition_probes"] = extra.shape[1]
        end = -len(HUES) * len(NITS)
        hue, u, true, inside, reentry, grazing = [
            np.r_[a[:end], b, a[end:]]
            for a, b in zip((hue, u, true, inside, reentry, grazing), extra, strict=True)]

    def evidence(mask):
        if not np.any(mask):
            return dict(count=0, witness=None)
        selected = np.flatnonzero(mask)
        interior = selected[(u[selected] > 0.) & (u[selected] < 1.)]
        i = (interior if len(interior) else selected)[0]
        return dict(count=int(mask.sum()), witness=dict(hue=float(hue[i] % 360.), u=float(u[i])),
                    u_range=[float(u[mask].min()), float(u[mask].max())])
    meta.update(gamut=name, probes=len(u), ordered_primaries=bool(_ordered(primary)),
                unbounded=evidence(true == 0.), reentry=evidence(reentry > 0.),
                negative_cones=evidence(inside > true), vertices=len(vertices),
                later_grazing=evidence(grazing > 0.))
    # Share all calibration rays across layouts and reuse coincident guides.
    calibrated = trace(matrix, angles(guides, SAMPLES // 3), ROWS[:, None])
    data = dict(u=u, hue=hue, true=true, inner=inside,
                inner_grid=calibrated[1], inner_hues=guides)
    if not np.allclose(guides, full, atol=1.e-10, rtol=0.):
        calibrated = trace(matrix, angles(full, SAMPLES // 3), ROWS[:, None])
    data.update(true_grid=calibrated[0], true_hues=full)
    meta["unbounded_knots_and_probes"] = int((calibrated[0] == 0.).sum())
    return meta, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamut", choices=SPACES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    info, arrays = prepare(args.gamut)
    np.savez(args.output_dir / "samples.npz", **arrays)
    (args.output_dir / "rays.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
