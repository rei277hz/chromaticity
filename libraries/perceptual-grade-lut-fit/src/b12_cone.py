"""Tabulate chroma at the first zero linear AP1 channel in the open B12 chart."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import appearance, chart


HUE_COUNT = 1024
INTERVALS = 128


def _response(ja, xp):
    # Use the neutral tangent at zero, also on the signed JAX path.
    j = xp.abs(ja) / 100.
    power = xp.where(j == 0., 1., j)**(1. / chart.GAMMA)
    return xp.where(j == 0., 0., (chart.AW / 3.05) * power)


def _boundary_ratio(hue, u):
    """Bisect C/r at fixed u = r/(r+200), including both limiting rows."""
    angle = np.deg2rad(hue)
    ab = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    direction = appearance.response_from_ja_ab(np.zeros_like(angle), ab, chart.AW)
    # The adapted cones are positive combinations of AP1. At least one
    # AP1 channel must reach zero by the first zero cone response.
    hi = -1. / direction.min(axis=-1)
    lo = np.zeros_like(hi)
    u = np.asarray(u)[..., None]
    t = 1. - u
    inverse = np.divide(t, u, out=np.zeros_like(t), where=u > 0.)
    for _ in range(40):
        q = .5 * (lo + hi)
        s = np.maximum(0., 1. + q[..., None] * direction)
        # The response of each cone is r*s. Divide the inverse response
        # power by the common positive 27.13*r/200 before converting to
        # AP1. This avoids both the black singularity and a pole at 400.
        low = u * s < t
        power = np.where(low, s * t / np.where(low, 2. * t - u * s, 1.), 2. * s - inverse)
        rgb = power**(1. / .42) @ chart.CONES_TO_AP1.T
        inside = rgb.min(axis=-1) >= 0.
        lo, hi = np.where(inside, q, lo), np.where(inside, hi, q)
    return lo


def boundary(hue, ja):
    """Reference capacity for hue in degrees and signed achromatic lightness."""
    r = _response(ja, np)
    return r * _boundary_ratio(hue, r / (r + 200.))


def fit():
    hue = 360. * np.arange(HUE_COUNT) / HUE_COUNT
    u = np.arange(INTERVALS) / INTERVALS
    values = _boundary_ratio(hue, u[:, None])
    # At u=0 and u=1 the inverse response powers approach s/2 and 2s
    # respectively. Uniform scaling leaves the AP1 zero crossing unchanged.
    return np.vstack((values, values[0])).astype(np.float32)


def lookup(table, hue, ja, *, xp=np):
    """Bilinear C/r on a periodic hue axis and compact neutral response."""
    steps, width = table.shape[0] - 1, table.shape[1]
    x = xp.mod(hue, 360.) * (width / 360.)
    i = xp.minimum(xp.floor(x).astype(xp.int32), width - 1)
    right = (i + 1) % width
    r = _response(ja, xp)
    y = steps * (r / (r + 200.))
    k = xp.minimum(xp.floor(y).astype(xp.int32), steps - 1)

    def row(index):
        a, b = table[index, i], table[index, right]
        return a + (x - i) * (b - a)

    low = row(k)
    return r * (low + (y - k) * (row(k + 1) - low))


def _errors(table, hue, ja, reference):
    hue, ja = np.broadcast_arrays(hue, ja)
    relative = lookup(table, hue, ja) / reference - 1.
    error = np.abs(relative)
    worst = np.unravel_index(error.argmax(), error.shape)
    return dict(count=error.size, p99_relative=float(np.percentile(error, 99)),
                max_relative=float(error[worst]), max_overestimate=float(relative.max(initial=0.)),
                worst_hue=float(hue[worst]), worst_ja=float(ja[worst]))


def _sample_errors(table, hue, u):
    r = 200. * u / (1. - u)
    j = 100. * (r * 3.05 / chart.AW)**chart.GAMMA
    return _errors(table, hue, j, boundary(hue, j))


def accuracy(table):
    """Check cell centers, random samples and the moving AP1 primary ridges."""
    hue = 360. * (np.arange(HUE_COUNT) + .5) / HUE_COUNT
    u = (np.arange(INTERVALS)[:, None] + .5) / INTERVALS
    off_grid = _sample_errors(table, hue, u)
    rng = np.random.default_rng(12)
    random = _sample_errors(table, rng.uniform(0., 360., 65536), rng.random(65536))

    # Known AP1 primary rays provide an independent forward reference from
    # near black through the tangent join of each cone into the linear tail.
    cones = np.geomspace(1.e-8, 1.e18, 1025)[:, None, None] * np.linalg.inv(chart.CONES_TO_AP1).T
    p = (chart.FL * cones)**.42
    responses = np.where(p <= 27.13, 400. * p / (27.13 + p), 100. * (1. + p / 27.13))
    points = appearance.state_from_response(responses, chart.AW)
    a, b = points.q[..., 1], points.q[..., 2]
    h = np.rad2deg(np.arctan2(b, a)) % 360.
    c = np.hypot(a, b)
    primaries = _errors(table, h, points.ja, c)
    primaries["max_boundary_relative"] = float(np.max(np.abs(boundary(h, points.ja) / c - 1.)))
    return dict(shape=table.shape, bytes=table.nbytes, off_grid=off_grid, random=random,
                primaries=primaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    target = parser.parse_args().output_dir
    target.mkdir(parents=True, exist_ok=True)
    table = fit()
    if not (np.isfinite(table).all() and np.all(table > 0.)):
        raise ValueError("Invalid AP1 cone table")
    np.save(target / "ap1_cone.npy", table, allow_pickle=False)
    report = accuracy(table)
    (target / "accuracy.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
