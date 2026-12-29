"""Compact, conservative B16 gamut boundary curves for the fitter and DCTL.

Each row stores three moving primary hues and 32 inverse-radius samples on
each of the arcs between them. The public lookup has no solver. Only the
offline generator needs the direct RGB crossing calculation.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import ap1_guard, appearance, chart, linear


GAMUTS = ("ap1", "rec2020", "rec709")
INTERVALS = 32
SECTOR = 32
KNOTS = 3 * SECTOR


def _response_grid(samples):
    # The opened response bends most quickly at u=1/2.
    x = np.linspace(-16., 16., INTERVALS * samples + 1)
    a = np.abs(x)
    return .5 + np.sign(x) * np.maximum.reduce((a / 96., (a - 4.) / 32., (a - 8.) / 16.))


def _cell(table, hue, u, xp):
    """Follow the three primary ridges as neutral response changes."""
    x = u - .5
    a = xp.abs(x)
    y = 16. + xp.where(a <= .0625, 96. * x, xp.sign(x) * xp.minimum(4. + 32. * a, 8. + 16. * a))
    j = xp.minimum(y.astype(xp.int32), INTERVALS - 1)
    fy = y - j

    def mix(col):
        a, b = table[j, col], table[j + 1, col]
        return a + fy * (b - a)

    red, green, blue = mix(0), mix(1), mix(2)
    h = xp.mod(hue - red, 360.) + red
    start = xp.where(h < green, red, xp.where(h < blue, green, blue))
    end = xp.where(h < green, green, xp.where(h < blue, blue, red + 360.))
    sector = xp.where(h < green, 0, xp.where(h < blue, 1, 2))
    t = SECTOR * (h - start) / (end - start)
    idx = xp.minimum(t.astype(xp.int32), SECTOR - 1)
    return j, fy, sector * SECTOR + idx, t - idx


def _ratio(table, hue, u, xp):
    j, fy, i, fx = _cell(table, hue, u, xp)

    def mix(col):
        a, b = table[j, col], table[j + 1, col]
        return a + fy * (b - a)

    left, right = mix(i + 3), mix((i + 1) % KNOTS + 3)
    return 1. / (left + fx * (right - left))


def lookup(table, hue, ja, *, xp=np):
    """Chroma capacity for one gamut, hue in degrees and signed J_A."""
    j = xp.abs(xp.asarray(ja, dtype=xp.float64)) / 100.
    r = chart.AW / 3.05 * xp.where(j == 0., 0., xp.where(j == 0., 1., j)**(1. / chart.GAMMA))
    return r * _ratio(table, hue, r / (r + 200.), xp)


def _matrix(gamut):
    return ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65 @ chart.CONES_TO_AP1


def _direct(matrix, hue, u):
    """Offline bisection of C/r at fixed compact response (including the limits)."""
    angle, u = np.broadcast_arrays(np.deg2rad(hue), u)
    ab = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    direction = appearance.response_from_ja_ab(np.zeros_like(angle), ab, chart.AW)
    lo = np.zeros_like(angle)
    hi = -1. / direction.min(axis=-1)
    t = 1. - u[..., None]
    inverse = t / np.where(u[..., None] == 0., 1., u[..., None])
    for _ in range(28):
        q = .5 * (lo + hi)
        s = np.maximum(0., 1. + q[..., None] * direction)
        low = u[..., None] * s < t
        power = np.where(low, s * t / np.where(low, 2. * t - u[..., None] * s, 1.), 2. * s - inverse)
        rgb = power**(1. / .42) @ matrix.T
        inside = rgb.min(axis=-1) >= 0.
        lo, hi = np.where(inside, q, lo), np.where(inside, hi, q)
    return lo


def _primaries(matrix, u):
    """Trace pure RGB to obtain each turning hue without searching in hue."""
    p = np.geomspace(1.e-10, 1.e14, 32769)[:, None, None] * np.linalg.inv(matrix).T**.42
    response = np.where(p <= 1., 400. * p / (1. + p), 100. * (1. + p))
    points = appearance.state_from_response(response, chart.AW)
    hue = np.rad2deg(np.arctan2(points.q[..., 2], points.q[..., 1])) % 360.
    r = response @ np.array([2., 1., .05]) / 3.05
    pos = r / (r + 200.)
    angles = np.stack([np.interp(u, pos[:, i], hue[:, i]) for i in range(3)], axis=-1)
    if not np.all(np.diff(angles, axis=-1) > 0.):
        raise ValueError("Unordered primary hues")
    return angles


def _angles(primaries, samples):
    end = np.concatenate((primaries[:, 1:], primaries[:, :1] + 360.), axis=-1)
    t = np.arange(SECTOR * samples) / (SECTOR * samples)
    return (primaries[..., None] + t * (end - primaries)[..., None]).reshape(len(primaries), -1)


def _error(table, hue, u, reference):
    relative = _ratio(table, hue, u, np) / reference - 1.
    absolute = abs(relative)
    index = np.unravel_index(absolute.argmax(), absolute.shape)
    return dict(count=absolute.size, p99_relative=float(np.percentile(absolute, 99)),
                max_relative=float(absolute[index]), max_overestimate=float(relative.max(initial=0.)),
                worst_hue=float(np.broadcast_to(hue, absolute.shape)[index] % 360.),
                worst_u=float(np.broadcast_to(u, absolute.shape)[index]))


def fit(gamut):
    matrix = _matrix(gamut)
    u = _response_grid(1)
    primaries = _primaries(matrix, u)
    values = 1. / _direct(matrix, _angles(primaries, 1), u[:, None])
    table = np.column_stack((primaries, values)).astype(np.float32)

    # Bias the four vertices of each interpolation cell inward by the largest
    # measured overshoot there. Each sample is a convex combination of them.
    u = _response_grid(6)[:, None]
    hue = _angles(_primaries(matrix, u[:, 0]), 6)
    reference = _direct(matrix, hue, u)
    j, _, i, _ = _cell(table, hue, u, np)
    excess = _ratio(table, hue, u, np) / reference - 1.
    cell = np.zeros((INTERVALS, KNOTS))
    np.maximum.at(cell, (j, i), excess)
    row = np.maximum(cell, np.roll(cell, 1, axis=1))
    guard = np.maximum(np.pad(row, ((0, 1), (0, 0))), np.pad(row, ((1, 0), (0, 0))))
    table[:, 3:] *= 1. + 1.1 * guard + .0003
    report = dict(calibration=_error(table, hue, u, reference))
    rng = np.random.default_rng(16)
    hue, u = rng.random(65536) * 360., rng.random(65536)
    report["random"] = _error(table, hue, u, _direct(matrix, hue, u))
    u = (np.arange(128)[:, None] + .5) / 128.
    hue = (np.arange(512)[None, :] + .5) * 360. / 512.
    report["grid"] = _error(table, hue, u, _direct(matrix, hue, u))
    u = (np.arange(2048)[:, None] + .5) / 2048.
    hue = _primaries(matrix, u[:, 0])
    report["primaries"] = _error(table, hue, u, _direct(matrix, hue, u))
    return table, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    target = parser.parse_args().output_dir
    target.mkdir(parents=True, exist_ok=True)
    curves, reports = zip(*(fit(gamut) for gamut in GAMUTS))
    table = np.stack(curves)
    if not (np.isfinite(table).all() and np.all(table > 0.) and table.nbytes < 48 * 1024):
        raise ValueError("Invalid compact cone table")
    report = dict(shape=table.shape, bytes=table.nbytes, gamuts=dict(zip(GAMUTS, reports, strict=True)))
    np.save(target / "cone.npy", table, allow_pickle=False)
    (target / "accuracy.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
