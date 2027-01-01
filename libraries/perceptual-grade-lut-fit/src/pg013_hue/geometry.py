"""Independent RGB exits, interpolation seams and hue sweeps of shipping Output."""
import argparse
from dataclasses import asdict
from itertools import product
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")

import numpy as np

from color_tools.perceptual_grade_lut_fit import pg013_gamut_rays as rays
from . import charts as c
from .metrics import HUES, STEP, NITS, RADII, differences, refine, witness


def settings():
    result = dict(c.LOOKS)
    for s, k, d in product((.5, .72, 1.), (0., .35, .65, .90, .99999), (-.6, -.4, 0., .4, 1.)):
        value = c.OutputSettings(s, k, d)
        if value not in result.values():
            result[f"{s:g}/{k:g}/{d:g}"] = value
    return result


def limit(gamut, j, density, hue):
    """For full Strength and M → infinity, compact chroma moves from 1 to 1/2."""
    end = j * 2.**(-2. * density)
    return np.stack(np.broadcast_arrays(end, c.capacity(gamut, end, hue)), axis=-1)


def knots(gamut, j):
    radius = c.response(j)
    # All rows in the practical range precede the first change of grid spacing.
    row = 16 * radius / (radius + .5)
    i = int(row)
    a, b = c.TABLES[gamut][i:i+2, :3]
    primary = a + (row - i) * (b - a)
    end = np.r_[primary[1:], primary[0] + 360.]
    return (primary[:, None] + (end - primary)[:, None] * (np.arange(32) / 32)).ravel() % 360.


def boundaries(gamut, matrix, j):
    r = c.response(j)
    scale = c.envelope(j)
    edges = knots(gamut, j)
    offsets = np.array([-.01, -.001, -.0001, 0., .0001, .001, .01])
    samples = np.r_[HUES, (edges[:, None] + offsets).ravel()]
    radius, _, entries, grazing = rays.trace(matrix, samples, r / (r + .5))
    if np.any(radius <= 0):
        raise ValueError("No finite RGB first exit")
    exact = r * rays.GAIN / radius
    fitted = c.capacity(gamut, j, samples)
    error = fitted / exact - 1.
    worst = int(np.argmax(abs(error)))
    n = len(HUES)
    # Left/right slopes at all 96 table cell boundaries, including moving primaries.
    def slopes(values):
        y = values[n:].reshape(-1, len(offsets)) / scale
        left = (y[:, 3:4] - y[:, 2::-1]) / offsets[4:]
        right = (y[:, 4:] - y[:, 3:4]) / offsets[4:]
        return right - left
    actual = slopes(exact)
    table = slopes(fitted)
    edges_data = [dict(hue=h, primary=i % 32 == 0, atlas=table[i].tolist(), direct=actual[i].tolist())
                  for i, h in enumerate(edges)]
    def inspect(h):
        ref = rays.trace(matrix, h, r / (r + .5))[0]
        return (r * rays.GAIN / ref / scale)[:, None]
    _, d2 = differences((fitted[:n] / scale)[:, None])
    _, exact_d2 = differences((exact[:n] / scale)[:, None])
    peak = HUES[d2.argmax()]
    result = dict(rays=len(samples), reentries=int(entries.sum()), grazing=int(grazing.sum()),
                  loss=max(0., float(-error.min())), excess=max(0., float(error.max())),
                  worst_hue=float(samples[worst] % 360.),
                  edges=edges_data, offsets=offsets[4:].tolist(),
                  peak=witness(d2), direct_at_atlas_peak=refine(inspect, peak),
                  direct_peak=witness(exact_d2), direct_refinement=refine(inspect, HUES[exact_d2.argmax()]),
                  atlas_refinement=refine(lambda h: (c.capacity(gamut, j, h) / scale)[:, None], peak))
    return result, exact[:n], fitted[:n]


def normalized(q, j):
    return np.stack([q[..., 0] / j, np.hypot(q[..., 1], q[..., 2]) / c.envelope(j)], axis=-1)


def sweep(gamut, nits, curves):
    j = c.spec.neutral(nits)
    scale = c.envelope(j)
    source = c.points(j, np.asarray(RADII)[:, None] * scale, HUES)
    maximum = c.spec.neutral(10000.)
    rows, excluded = [], 0
    for name, setting in settings().items():
        mapped = c.compress(source, setting, gamut)
        data = normalized(mapped, j)
        d1, d2 = differences(data)
        angles = np.arctan2(mapped[..., 2], mapped[..., 1])
        delta = (np.roll(angles, -1, axis=1) - angles + np.pi) % (2 * np.pi) - np.pi
        for i, radius in enumerate(RADII):
            # Discard the entire ring rather than joining separated valid segments.
            if (abs(mapped[i, :, 0]) > maximum).any():
                excluded += 1
                continue
            row = dict(setting=name, nits=nits, radius=radius, step=witness(d1[i]),
                       bend=witness(d2[i]), reversals=int((delta[i] <= 0).sum()),
                       hue_error=float(abs(np.rad2deg(delta[i]) - STEP).max()),
                       hue_drift=float(abs((np.rad2deg(angles[i]) - HUES + 180.) % 360. - 180.).max()),
                       max_gain=float(data[i, :, 1].max() / radius),
                       peak_j_move=float(abs(data[i, :, 0] - 1).max()),
                       m_min=float(data[i, :, 1].min()), m_max=float(data[i, :, 1].max()))
            rows.append(row)
            if name in c.LOOKS and nits == 36.54 and radius in (.5, c.EXTREME):
                curves[f"{name}_{radius}"] = data[i]
    return rows, excluded


def measure(gamut, output):
    matrix, _ = rays.gamut(gamut)
    rows, bounds, curves, limits = [], [], {}, []
    excluded = 0
    for nits in NITS:
        j = c.spec.neutral(nits)
        atlas, direct, fitted = boundaries(gamut, matrix, j)
        bounds.append(dict(nits=nits, **atlas))
        if nits == 36.54:
            curves.update(direct=direct, atlas=fitted)
        selected, skipped = sweep(gamut, nits, curves)
        rows.extend(selected)
        excluded += skipped
        for d in (-.6, -.4, 0., .4, 1.):
            target = limit(gamut, j, d, HUES)
            if target[0, 0] > c.spec.neutral(10000.):
                continue
            normalized_limit = target / [j, c.envelope(j)]
            _, second = differences(normalized_limit)
            source = c.points(j, c.EXTREME * c.envelope(j), HUES)
            q = c.compress(source, c.OutputSettings(1., .65, d), gamut)
            m = np.hypot(q[:, 1], q[:, 2])
            limits.append(dict(nits=nits, density=d, j_limit=target[0, 0], bend=witness(second),
                               peak_relative_m_gap=float(abs(m / target[:, 1] - 1.).max())))
    rows.sort(key=lambda r: -r["bend"]["peak"])
    looks = settings()
    # Follow each setting's strongest step and bend plus the worst bend at each lightness.
    worst = {}
    for row in rows:
        worst.setdefault(row["setting"], row)
        worst.setdefault(row["nits"], row)
    for row in sorted(rows, key=lambda r: -r["step"]["peak"]):
        worst.setdefault(("step", row["setting"]), row)
    for key, row in worst.items():
        j = c.spec.neutral(row["nits"])
        m = row["radius"] * c.envelope(j)
        s = looks[row["setting"]]
        def evaluate(h):
            return normalized(c.compress(c.points(j, m, h), s, gamut), j)
        if isinstance(key, tuple):
            row["step_refinement"] = refine(evaluate, row["step"]["hue"])
        else:
            row["refinement"] = refine(evaluate, row["bend"]["hue"])
    result = dict(space=gamut, rows=rows, excluded=excluded, boundaries=bounds, limits=limits,
                  settings={k: asdict(v) for k, v in looks.items()})
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output / "curves.npz", **curves)
    (output / "geometry.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gamut", choices=c.SPACES)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    measure(args.gamut, args.output_dir)
