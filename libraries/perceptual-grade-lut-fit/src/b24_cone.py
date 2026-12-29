"""B24 positive-gamut capacity at constant signed HK lightness and hue.

A point in the nonnegative RGB cone has J_A >= 0, so H² = J_A² + 66 C.
The limiting chroma is quadratic in H near zero and proportional to the
neutral response r(H) at high levels. Tabulate (J_A/H) r(H)/C and solve
the resulting quadratic analytically. Only the offline generator searches
for RGB zeros.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import appearance, b16_cone, chart
from .b16_cone import GAMUTS, INTERVALS, KNOTS, SECTOR
from .b22_spec import RAY_STEPS
from .responses import HK


# The tiny finite proxy at the black endpoint underestimates the slope
# close to H = 0. Guard the radius itself where the slope has little effect.
RADIUS_GUARD = .99998


def _response(height):
    return chart.AW / 3.05 * (height / 100.)**(1. / chart.GAMMA)


def _height(u):
    return 100. * (200. * u / (1. - u) * 3.05 / chart.AW)**chart.GAMMA


def _coordinates(u):
    level = _height(np.clip(u, 1.e-12, 1. - 1.e-12))
    # Normalize the offline C search by the harmonic blend of H²/66
    # and 6r. Return scale/(H²/66) and scale/r, including both limits.
    arc = np.where(u >= 1., 0., 1. / (1. + level**2 / (HK * 6. * _response(level))))
    arc = np.where(u <= 0., 1., arc)
    return arc, 6. * (1. - arc)


def _grid(samples):
    # Reserve eight rows for the transition from H² to r(H). Keep the
    # high-end distribution of B16 around the response continuation.
    y = np.linspace(0., INTERVALS, INTERVALS * samples + 1)
    return np.where(y < 8., (y / 16.)**2, np.interp(
        y, (8., 10., 12., 16., 22., 28., 32.), (.25, .375, .4375, .5, .5625, .75, 1.)))


def _cell(table, hue, u, xp=np):
    d = xp.abs(u - .5)
    low = xp.minimum(64. * d, xp.minimum(2. + 32. * d, 4. + 16. * d))
    high = xp.minimum(96. * d, xp.minimum(4. + 32. * d, 8. + 16. * d))
    y = xp.where(u < .25, 16. * xp.sqrt(u), xp.where(u < .5, 16. - low, 16. + high))
    j = xp.minimum(y.astype(xp.int32), INTERVALS - 1)
    fy = y - j
    anchors = table[j, :3] + fy[..., None] * (table[j + 1, :3] - table[j, :3])
    red, green, blue = xp.moveaxis(anchors, -1, 0)
    h = xp.mod(hue - red, 360.) + red
    start = xp.where(h < green, red, xp.where(h < blue, green, blue))
    end = xp.where(h < green, green, xp.where(h < blue, blue, red + 360.))
    x = SECTOR * (h - start) / (end - start)
    i = xp.minimum(x.astype(xp.int32), SECTOR - 1)
    sector = xp.where(h < green, 0, xp.where(h < blue, 1, 2))
    return j, fy, sector * SECTOR + i, x - i


def _sample(table, hue, u, xp=np):
    j, fy, i, fx = _cell(table, hue, u, xp)

    def mix(column):
        a = table[j, column]
        return a + fy * (table[j + 1, column] - a)

    left, right = mix(i + 3), mix((i + 1) % KNOTS + 3)
    return left + fx * (right - left)


def lookup(table, hue, height, *, xp=np):
    """Interpolate one gamut at a hue in degrees and a signed HK height."""
    height = xp.asarray(height, dtype=xp.float64)
    # Keep the inactive branch away from the square-root singularity at black.
    level = xp.where(height > 0., height, 1.)
    r = _response(level)
    slope = _sample(xp.asarray(table, dtype=xp.float64), xp.asarray(hue), r / (r + 200.), xp)
    # Interpolate the smooth quantity slope = (J_A / H) r / C. Recover
    # C from (slope C / r)² = 1 - 66 C/H² using the rationalized root.
    half = (.5 * HK * r) / level**2
    return xp.where(height > 0., RADIUS_GUARD * r / (xp.hypot(slope, half) + half), 0.)


def _direct(matrix, hue, u):
    """Bisect C/scale at fixed H and test each candidate in linear RGB."""
    angle, u = np.broadcast_arrays(np.deg2rad(hue), u)
    ab = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    direction = appearance.response_from_ja_ab(np.zeros_like(angle), ab, chart.AW)
    arc, chroma = _coordinates(u)
    # A valid RGB triple has no negative cone. Both the neutral energy
    # and the first cone zero give bounds on our search interval.
    hi = 1. / np.maximum(arc, -chroma * direction.min(axis=-1))
    lo = np.zeros_like(hi)
    t = 1. - u[..., None]
    inverse = t / np.where(u[..., None] == 0., 1., u[..., None])
    for _ in range(32):
        q = .5 * (lo + hi)
        neutral = np.maximum(0., 1. - q * arc)**(.5 / chart.GAMMA)
        response = neutral[..., None] + (q * chroma)[..., None] * direction
        # Invert the opened responses in units of the neutral response.
        s = np.maximum(response, 0.)
        low = u[..., None] * s < t
        power = np.where(low, s * t / np.where(low, 2. * t - u[..., None] * s, 1.), 2. * s - inverse)
        rgb = power**(1. / .42) @ matrix.T
        inside = (response.min(axis=-1) >= 0.) & (rgb.min(axis=-1) >= 0.)
        lo, hi = np.where(inside, q, lo), np.where(inside, hi, q)
    return lo


def _primaries(matrix, u):
    p = np.geomspace(1.e-10, 1.e14, 32769)[:, None, None] * np.linalg.inv(matrix).T**.42
    response = np.where(p <= 1., 400. * p / (1. + p), 100. * (1. + p))
    hk, a, b = np.moveaxis(appearance.state_from_response(response, chart.AW).q, -1, 0)
    hue = np.rad2deg(np.arctan2(b, a)) % 360.
    r = _response(hk)
    if not np.all(np.diff(r, axis=0) > 0.):
        raise ValueError("Primary HK is not monotonic")
    target = 200. * u / np.maximum(1. - u, 1.e-16)
    angles = np.stack([np.interp(target, r[:, i], hue[:, i]) for i in range(3)], axis=-1)
    if not np.all(np.diff(angles, axis=-1) > 0.):
        raise ValueError("Unordered primary hues")
    return angles


def _error(table, hue, u, reference):
    arc, chroma = _coordinates(u)
    scaled = chroma * _sample(table, hue, u)
    ratio = RADIUS_GUARD / (np.hypot(scaled, .5 * arc) + .5 * arc)
    error = ratio / reference - 1.
    index = np.unravel_index(np.abs(error).argmax(), error.shape)
    return dict(count=error.size, p99_relative=float(np.percentile(np.abs(error), 99)),
                max_relative=float(np.abs(error).max()), max_overestimate=float(error.max(initial=0.)),
                outside=int(np.sum(error > 0.)), worst_hue=float(np.broadcast_to(hue, error.shape)[index] % 360.),
                worst_u=float(np.broadcast_to(u, error.shape)[index]))


def fit(gamut):
    matrix = b16_cone._matrix(gamut)
    u = _grid(1)
    primaries = _primaries(matrix, u)

    def slopes(ratio, u):
        arc, chroma = _coordinates(u)
        return np.sqrt(1. - arc * ratio) / (chroma * ratio)

    # The slope diverges slowly at zero while the radius converges to
    # H²/66. A small finite proxy for row zero bounds its influence.
    u[0] = (.125 / 16.)**2
    values = slopes(_direct(matrix, b16_cone._angles(primaries, 1), u[:, None]), u[:, None])
    table = np.column_stack((primaries, values)).astype(np.float32).astype(np.float64)

    # Guard each cell at all four vertices by its measured overestimate.
    u = _grid(6)[1:, None]
    hue = b16_cone._angles(_primaries(matrix, u[:, 0]), 6)
    reference = _direct(matrix, hue, u)
    j, _, i, _ = _cell(table, hue, u)
    excess = slopes(reference, u) / _sample(table, hue, u) - 1.
    cell = np.zeros((INTERVALS, KNOTS))
    np.maximum.at(cell, (j, i), excess)
    row = np.maximum(cell, np.roll(cell, 1, axis=1))
    guard = np.maximum(np.pad(row, ((0, 1), (0, 0))), np.pad(row, ((1, 0), (0, 0))))
    table[:, 3:] *= 1. + 1.1 * guard + .0003
    table = table.astype(np.float32).astype(np.float64)
    report = dict(calibration=_error(table, hue, u, reference))
    rng = np.random.default_rng(24)
    hue, u = rng.random(65536) * 360., rng.random(65536)**2
    report["random"] = _error(table, hue, u, _direct(matrix, hue, u))
    u = _grid(4)[1:, None]
    hue = (np.arange(512)[None, :] + .5) * 360. / 512.
    report["grid"] = _error(table, hue, u, _direct(matrix, hue, u))
    u = _grid(64)[:, None]
    hue = _primaries(matrix, u[:, 0])
    report["primaries"] = _error(table, hue, u, _direct(matrix, hue, u))
    if any(result["outside"] or result["max_relative"] >= .02 for result in report.values()):
        raise ValueError(f"HK capacity outside the calibration envelope for {gamut}: {report}")
    return table, report


def _knots(table):
    u = _grid(4)
    y = np.arange(len(u)) / 4.
    anchors = np.stack([np.interp(y, np.arange(len(table)), a) for a in table.T[:3]], axis=1)
    hue = b16_cone._angles(anchors, 1)
    hue = np.concatenate((hue, hue - 1.e-5, hue + 1.e-5), axis=1)
    level = _height(np.clip(u[:, None], 1.e-8, 1. - 1.e-8))
    return tuple(a.ravel() for a in np.broadcast_arrays(hue, level))


def _elasticity(table, hue, height):
    # d log(C(t))/dt = 1/(t(1-t)) + 4 D ln(2) d log(K)/d log(H).
    # Sample one-sided derivatives, especially at the moving primary hues.
    step = 1.e-7
    log_k = np.log(lookup(table, hue, height))
    e = np.array([(np.log(lookup(table, hue, height * np.exp(d))) - log_k) / d
                  for d in (-step, step)])
    return [dict(elasticity=float(e.flat[i]), hue=float(hue[i % hue.size] % 360.),
                 height=float(height[i % hue.size])) for i in (e.argmin(), e.argmax())]


def _audit(table, hue, height, density, steps=RAY_STEPS):
    # Straddle each knot in the first and last cells of either half-ray.
    # The corresponding rays reach the widest interpolation cells, and
    # the derivative of log(C(t)) can be smallest near the middle.
    width = .5 / steps
    worst = 0.
    slowest = math.inf
    k = lookup(table, hue, height)
    for fraction in (.125, .25, .5, .75, .875):
        left = lookup(table, hue, height * np.exp2(-4. * density * fraction * width))
        right = lookup(table, hue, height * np.exp2(4. * density * (1. - fraction) * width))
        for i in (0, steps - 1, steps, 2 * steps - 1):
            t = (i + fraction) * width
            kb = lookup(table, hue, height * np.exp2(4. * density * (.5 - t)))

            def position(x, capacity):
                return x * capacity / (x * capacity + (1. - x) * kb)

            lo = position(i * width, left)
            hi = position((i + 1) * width, right)
            if np.any(hi <= lo):
                raise ValueError(f"Fold in HK density ray at {density}")
            slowest = min(slowest, float((hi - lo).min() / width))
            offset = (position(t, k) - lo) / (hi - lo) - fraction
            worst = max(worst, float(np.max(np.abs(np.exp2(4. * density * width * offset) - 1.))))
    return dict(density=density, steps=steps, max_relative=worst, min_slope=slowest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    target = parser.parse_args().output_dir
    target.mkdir(parents=True, exist_ok=True)
    curves, reports = zip(*(fit(gamut) for gamut in GAMUTS))
    tables = np.stack(curves).astype(np.float32)
    if not (np.isfinite(tables).all() and np.all(tables > 0.) and tables.nbytes < 48 * 1024):
        raise ValueError("Invalid compact HK table")
    knots = [_knots(t) for t in curves]
    extrema = [_elasticity(t, *k) for t, k in zip(curves, knots, strict=True)]
    bounds = []
    for sign in (-1, 1):
        e = min(sign * item["elasticity"] for pair in extrema for item in pair)
        limit = 1. if e > -1. / math.log(2.) else (math.ceil(-1000. / (math.log(2.) * e)) - 1.) / 1000.
        bounds.append(sign * limit)
    for report, table, grid, limits in zip(reports, curves, knots, extrema, strict=True):
        report["elasticity"] = limits
        report["density"] = [_audit(table, *grid, density) for density in bounds]
        if any(case["max_relative"] >= .01 for case in report["density"]):
            raise ValueError("HK density interpolation error exceeds 1%")
    report = dict(shape=tables.shape, bytes=tables.nbytes, monotone_bounds=bounds, radius_guard=RADIUS_GUARD,
                  gamuts=dict(zip(GAMUTS, reports, strict=True)))
    np.save(target / "cone.npy", tables, allow_pickle=False)
    (target / "audit.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
