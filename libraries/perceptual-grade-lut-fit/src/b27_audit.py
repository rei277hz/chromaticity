"""Probe the two direct Density laws on independent chart samples."""
import argparse
import json
import os
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from color_tools.color_core import linear
from . import b22_spec, b27_capacity as model


SPACES = {"ap1": "ACEScg", "rec2020": "Linear Rec.2020", "rec709": "Linear Rec.709"}
DENSITIES = (b22_spec.DENSITY_MIN, -.4, -.2, 0., .2, .4, b22_spec.DENSITY_MAX)
STRENGTHS = (0., .1, .25, .5, .72, .9, .99, 1.)
TOL = 1.e-10


def _points(gamut, hue, ja, ratio):
    c = ratio * model.capacity(hue, ja, gamut)
    theta = np.deg2rad(hue)
    return np.column_stack((ja, c * np.cos(theta), c * np.sin(theta)))


def _grid(gamut):
    # Positive-J_A probes only. A negative neutral already has negative RGB.
    hue, ja, ratio = np.meshgrid(
        np.arange(-180., 180., 5.), [1.e-6, .05, 2., 18., 50., 100., 500., 2000., 1.e6],
        [.1, .55, .7, .9, 1. - 1.e-8, 1., 1. + 1.e-8, 1.1, 1.5, 2., 4., 10., 100., 1.e5],
    )
    return _points(gamut, hue.ravel(), ja.ravel(), ratio.ravel())


def _chroma(points):
    return np.hypot(points[..., 1], points[..., 2])


def _gamut_report(gamut, out, ratio):
    space = SPACES[gamut]
    matrix = linear.mm(linear.xyz_to_rgb(space), linear.bradford(linear.D65, linear.SPACES[space][1]))
    rgb = model.exit_xyz(out) @ np.asarray(matrix).T
    floor = rgb.min(axis=-1) / np.max(np.abs(rgb), axis=-1)
    return dict(outside_capacity_fraction=float(np.mean(ratio > 1. + TOL)),
                max_capacity_ratio=float(ratio.max()),
                negative_rgb_fraction=float(np.mean(floor < -TOL)),
                min_channel_over_peak=float(floor.min()))


def _primary_ridges(gamut, compress, densities):
    """Stress the sharpest parts of the cone, including the two Knee limits."""
    rows = model.tables()[model.GAMUTS.index(gamut), 1:-1, :3].astype(float)
    x = np.arange(-15., 16.)
    a = np.abs(x)
    u = .5 + np.sign(x) * np.maximum.reduce((a / 96., (a - 4.) / 32., (a - 8.) / 16.))
    ja = 100. * (200. * u / (1. - u) * 3.05 / model.AW)**model.GAMMA
    r, primary, offset, c, k, d = (v.ravel() for v in np.meshgrid(
        np.arange(31), np.arange(3), [-.1, 0., .1], [.99, 1., 1.001, 1.05, 1.5, 4., 1.e5],
        [0., .55, b22_spec.KNEE_MAX], [densities[0], -.4, .4, densities[-1]],
    ))
    hue = rows[r, primary] + offset
    points = _points(gamut, hue, ja[r], c)
    out = compress(points, k, d, 1., gamut=gamut)
    ratio = _chroma(out) / model.capacity(hue, out[:, 0], gamut)
    worst = ratio.argmax()
    return dict(samples=len(out), **_gamut_report(gamut, out, ratio),
                worst=dict(hue=hue[worst], ja=ja[r[worst]], input_ratio=c[worst],
                           knee=k[worst], density=d[worst]))


def _strength(gamut, compress, points, density):
    """Measure absolute and gamut-relative chroma separately as Strength rises."""
    outputs = np.stack([compress(points, .55, density, s, gamut=gamut) for s in STRENGTHS])
    c = _chroma(outputs)
    hue = np.rad2deg(np.arctan2(points[:, 2], points[:, 1]))
    # Extra lookups measure the completed output, outside the two-lookup model.
    ratio = c / model.capacity(hue, outputs[..., 0], gamut)
    light = outputs[..., 0] / points[:, 0]
    if not np.isfinite(outputs).all() or not np.array_equal(outputs[0], points):
        raise ValueError(f"Invalid Strength sweep for {gamut} at Density {density}")

    def reversals(values):
        return int(np.count_nonzero(np.any(np.diff(values, axis=0) > TOL, axis=0)))

    return dict(density=density, chroma_reversals=reversals(c / c[0]),
                relative_chroma_reversals=reversals(ratio / ratio[0]),
                lightness_reversals=reversals(np.sign(density) * light),
                gamut={str(s): _gamut_report(gamut, outputs[i], ratio[i])
                       for i, s in enumerate(STRENGTHS) if s in (.72, 1.)})


def _signed(gamut, compress, densities):
    """Exercise all 0.001 Density ticks on both signs at and between slider limits."""
    rng = np.random.default_rng(27)
    density = np.repeat(np.arange(round(densities[0] * 1000),
                                  round(densities[-1] * 1000) + 1) / 1000., 18)
    n = len(density)
    ja = 10. ** rng.uniform(-8., 8., n)
    ja[::2] *= -1.
    points = _points(gamut, rng.uniform(-180., 180., n), ja, 10. ** rng.uniform(-6., 6., n))
    # Each tick covers a pair of signs for every combination of low, high
    # and a sampled interior position on both remaining controls.
    knee = rng.uniform(0., b22_spec.KNEE_MAX, (n // 18, 3, 3, 2))
    knee[:, 0], knee[:, 1] = 0., b22_spec.KNEE_MAX
    strength = rng.random(knee.shape)
    strength[:, :, 0], strength[:, :, 1] = 0., 1.
    strength = strength.ravel()
    out = compress(points, knee.ravel(), density, strength, gamut=gamut)
    if not np.isfinite(out).all():
        raise ValueError(f"Nonfinite signed result for {gamut}")
    before = points[:, 1:] / _chroma(points)[:, None]
    after = out[:, 1:] / _chroma(out)[:, None]
    return dict(samples=n, sign_errors=int(np.count_nonzero(np.sign(ja) != np.sign(out[:, 0]))),
                direction_errors=int(np.count_nonzero(np.sign(density) * (out[:, 0] / ja - 1.) > TOL)),
                reset_errors=int(np.count_nonzero(np.any(out != points, axis=-1) & (strength == 0.))),
                max_hue_vector_error=float(np.abs(after - before).max()))


def audit(laws=None, densities=DENSITIES):
    if laws is None:
        laws = {law: partial(model.compress, law=law) for law in model.LAWS}
    report = dict(tolerance=TOL, knee=.55, strengths=STRENGTHS, gamuts={})
    for gamut in model.GAMUTS:
        grid = _grid(gamut)
        report["gamuts"][gamut] = {
            law: dict(signed=_signed(gamut, compress, densities),
                      full_strength_primaries=_primary_ridges(gamut, compress, densities),
                      positive_samples_per_setting=len(grid),
                      strength_sweeps=[_strength(gamut, compress, grid, d) for d in densities])
            for law, compress in laws.items()
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    output.mkdir(exist_ok=True, parents=True)
    (output / "audit.json").write_text(json.dumps(audit(), allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
