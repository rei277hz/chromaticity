"""Offline range selection for the T17 density-ray inverse."""
import argparse
import json
import math
from pathlib import Path

import jax
import numpy as np

from . import b16_capacity, b16_cone, b22_capacity, b22_spec, chart


def _height(u):
    return 100. * (200. * u / (1. - u) * 3.05 / chart.AW)**chart.GAMMA


def _grid(gamut):
    """Include both sides of every moving primary and inverse-radius knot."""
    table = b16_capacity.tables()[b16_cone.GAMUTS.index(gamut)].astype(float)
    rows = np.arange(0., b16_cone.INTERVALS + 1, .25)
    u = np.interp(rows, np.arange(len(table)), b16_cone._response_grid(1))
    anchors = np.stack([np.interp(rows, np.arange(len(table)), t) for t in table.T[:3]], axis=1)
    h = b16_cone._angles(anchors, 1)
    hue = np.concatenate((h, h - 1.e-5, h + 1.e-5, h + .5), axis=1)
    level = _height(np.clip(u[:, None], 1.e-8, 1. - 1.e-8))
    return tuple(a.ravel() for a in np.broadcast_arrays(hue, level))


def _elasticity(gamut, hue, level):
    """d logit(Y)/dt = 1/(t(1-t)) + 4 D ln(2) d ln(B)/d ln(J).

    At any hue and current level the worst t is 1/2. Evaluate one-sided
    derivatives at the table breaks, where a uniform ray sweep misses folds.
    """
    def boundary(delta):
        return b16_capacity.capacity(hue, level * np.exp(delta), gamut)

    step = 1.e-7
    log_b = np.log(boundary(0.))
    e = np.array([(np.log(boundary(d)) - log_b) / d for d in (-step, step)])
    return [dict(elasticity=float(e.flat[i]), hue=float(hue[i % hue.size] % 360.),
                 height=float(level[i % level.size])) for i in (e.argmin(), e.argmax())]


def _knots(gamut, hue, level, density, steps):
    """Place the exact output on atlas knots inside the widest interpolation cells.

    The first/last cells of each half stress both the neutral and unbounded
    limits and the slowest part of the inverse at the gamut boundary.
    """
    width = .5 / steps
    b = b16_capacity.capacity(hue, level, gamut)

    def at(delta):
        return b16_capacity.capacity(hue, level * np.exp2(4. * density * delta), gamut)

    worst = dict(relative=-1.)
    for fraction in np.arange(1, 8) / 8.:
        left, right = at(-fraction * width), at((1. - fraction) * width)
        for i in (0, steps - 1, steps, 2 * steps - 1):
            t = (i + fraction) * width
            cb = at(.5 - t)

            def y(x, boundary):
                return x * boundary / (x * boundary + (1. - x) * cb)

            lo, hi = y(i * width, left), y((i + 1) * width, right)
            if np.any(hi <= lo):
                raise ValueError(f"Fold in {gamut} at {density}")
            offset = (y(t, b) - lo) / (hi - lo) - fraction
            error = np.abs(np.exp2(4. * density * width * offset) - 1.)
            index = error.argmax()
            if error[index] > worst["relative"]:
                worst = dict(relative=float(error[index]), gamut=gamut, hue=float(hue[index] % 360.),
                             height=float(level[index]), t=t)
    return worst


def _limit(sign, extrema):
    e = min(sign * side["elasticity"] for bounds in extrema.values() for side in bounds)
    return sign * (1. if e > -1. / math.log(2.) else (math.ceil(-1000. / (math.log(2.) * e)) - 1.) / 1000.)


def _probe(gamut, extrema, bounds):
    """Check the position ordering directly, including both sides of the boundary."""
    hue, height = np.meshgrid(np.arange(-180., 180., 5.), _height(np.arange(1, 32) / 32.))
    hue = np.r_[hue.ravel(), [case["hue"] for case in extrema]][:, None]
    jb = np.r_[height.ravel(), [case["height"] for case in extrema]][:, None]
    cb = b16_capacity.capacity(hue, jb, gamut)
    t = np.sort(np.r_[np.linspace(0., 1., 257), .5 - 1.e-7, .5 + 1.e-7])
    checks = []
    for d in (bounds[0], -.35, .35, bounds[1]):
        a = t * b16_capacity.capacity(hue, jb * np.exp2(4. * d * (t - .5)), gamut)
        y = a / (a + (1. - t) * cb)
        slopes = np.diff(y) / np.diff(t)
        checks.append(dict(density=d, rays=len(hue), min_slope=float(slopes.min()),
                           folds=int(np.sum(np.any(slopes <= 0., axis=1))),
                           extra_crossings=int(np.sum(np.any((y - .5) * (t - .5) < 0., axis=1)))))
    return checks


def _reference(gamut, grid, bounds):
    """Check the actual fitter against an independent, offline inverse.

    Include every 0.001 Density position, emphasizing limits and B21 settings.
    Construct samples in input coordinates. Even at partial strength the final
    absolute chroma, rather than the shoulder target, determines the new J_A.
    """
    rng = np.random.default_rng(22)
    hue, height = grid
    hue = np.r_[hue, rng.uniform(-180., 180., len(hue)), -180., 180., 0.]
    height = np.r_[height, _height(rng.uniform(1.e-7, 1. - 1.e-7, len(height))), 1., 1., 100.]
    n = height.size
    density = np.resize(np.arange(round(bounds[0] * 1000), round(bounds[1] * 1000) + 1) / 1000., n)
    density[n // 3:] = np.resize([*bounds, -.35, 0., .35], n - n // 3)
    rng.shuffle(density)

    def slider(low, reset, high):
        values = rng.uniform(low, high, n)
        values[::2] = rng.choice([low, reset, high], size=values[::2].size)
        return values

    knee = slider(0., .65, b22_spec.KNEE_MAX)
    strength = slider(0., .72, 1.)
    ratio = np.exp2(rng.uniform(-10., 12., n))
    ratio[::3] = rng.choice([.65, .99, 1., 1.00001, 2., 20.], size=ratio[::3].size)
    chroma = ratio * b16_capacity.capacity(hue, height, gamut)
    angle = np.deg2rad(hue)
    points = np.stack((height * rng.choice([-1., 1.], size=n),
                       chroma * np.cos(angle), chroma * np.sin(angle)), axis=1)
    apply = jax.jit(lambda *args: b22_capacity.compress(*args, gamut=gamut))
    out = np.asarray(apply(points, knee, density, strength))
    if not np.isfinite(out).all():
        raise ValueError("Non-finite T17 output")
    target = np.hypot(out[:, 1], out[:, 2])
    jb = height * np.exp2(4. * density * (.5 - ratio / (1. + ratio)))
    lo, hi = np.zeros(n), np.ones(n)
    for _ in range(32):
        t = (lo + hi) * .5
        moved = jb * np.exp2(4. * density * (t - .5))
        lower = t * b16_capacity.capacity(hue, moved, gamut) < (1. - t) * target
        lo, hi = np.where(lower, t, lo), np.where(lower, hi, t)
    exact = jb * np.exp2(4. * density * ((lo + hi) * .5 - .5))
    error = np.abs(np.abs(out[:, 0]) / exact - 1.)
    i = error.argmax()
    return dict(samples=n, max_relative=error[i], p99_relative=np.percentile(error, 99),
                worst=dict(hue=hue[i], height=height[i], ratio=ratio[i], density=density[i]),
                sign_errors=int(np.sum(np.signbit(out[:, 0]) != np.signbit(points[:, 0]))),
                direction_errors=int(np.sum((np.abs(out[:, 0]) / height - 1.) * density > 1.e-12)))


def audit():
    grids = {gamut: _grid(gamut) for gamut in b16_cone.GAMUTS}
    extrema = {g: _elasticity(g, *grid) for g, grid in grids.items()}
    bounds = [_limit(sign, extrema) for sign in (-1, 1)]
    results = []
    for n in (8, 16, 32, 64):
        worst = [max((_knots(g, *grid, d, n) for g, grid in grids.items()),
                     key=lambda r: r["relative"]) for d in bounds]
        results.append(dict(steps=n, errors=worst))
    probes = {g: _probe(g, extrema[g], bounds) for g in grids}
    checked = {g: _reference(g, grid, bounds) for g, grid in grids.items()}
    return dict(elasticity=extrema, monotone_bounds=bounds, candidates=results, probes=probes,
                vs_bisection=checked)


def main():
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    output.mkdir(exist_ok=True, parents=True)
    (output / "audit.json").write_text(json.dumps(audit(), allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
