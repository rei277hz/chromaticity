"""Replay stored AP1 and isolated JMh Warp round trips on both full charts."""
import argparse
from functools import partial
import os
from pathlib import Path
import warnings

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fits", "chart", "validation", "calibration", "profile", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--lane", type=int, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, cpu.partitions(4, 4, cpus_per_worker=1)[args.lane])

import jax
import numpy as np

from . import alt_order_run as run, b22_weights, jmh_density as wd, linear, xyz


@partial(jax.jit, static_argnames=("design", "inverse", "warp"))
def evaluate(theta, pixels, design, *, inverse, warp):
    if not warp:
        return wd.grade(theta, pixels, design=design, inverse=inverse)
    moved = wd.model.prepare_stage(theta, design)("X", pixels, inverse=inverse)
    return moved if design.variant == "current" else wd.compensate(pixels, moved, design.coefficients)


def measure(theta, pixels, design, dtype, warp, colors, weights):
    t, x = theta.astype(dtype), pixels.astype(dtype)
    with jax.enable_x64(dtype == np.float64), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*float64.*truncated to dtype float32.*", category=UserWarning)
        opened = np.asarray(evaluate(t, x, design, inverse=False, warp=warp))
        restored = np.asarray(evaluate(t, opened, design, inverse=True, warp=warp))
    if opened.dtype != dtype or restored.dtype != dtype or not np.isfinite(opened).all():
        raise ValueError("Unexpected chart precision or invalid forward result")
    error = np.max(np.abs(restored.astype(float) - x) / (1. + np.abs(x)), axis=-1)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite inverse result")
    tolerance = 2.e-8 if dtype == np.float64 else .001
    missed = error > tolerance
    i = int(error.argmax())
    return dict(maximum=float(error[i]), p99=float(np.quantile(error, .99)), tolerance=tolerance,
                misses=int(missed.sum()), samples=len(x), index=i,
                nonnegative_misses=int(np.sum(missed & np.all(colors >= 0., axis=1))),
                supported_misses=int(np.sum(missed & (weights > 0.))),
                photo_fraction=float(np.average(missed, weights=weights)),
                source_ap1=colors[i].tolist(), before=x[i].tolist(), after=opened[i].tolist(),
                recovered=restored[i].tolist())


def replay(d, paths, primary, validation, profile, baseline):
    colors = np.concatenate((primary.pixels, validation.pixels)) @ linear.XYZ_D65_TO_AP1.T
    weights = np.concatenate([b22_weights.load_profile(profile, chart)[0] for chart in (primary, validation)])
    results = {}
    for path in paths:
        row = run.read(path)
        stamp = row["provenance"]
        if (stamp["design"] != d.fields() or stamp["code"] != d.key or
                stamp["inputs"]["chart_sha256"] != primary.digest or
                row["validation"]["chart_sha256"] != validation.digest):
            raise ValueError("Warp settings do not match the chart or calibration")
        theta = wd.ref.parameters(row["controls"]["grade"])
        entered = np.asarray(wd.model.enter(colors @ linear.ap1_matrix(theta, d.linear_axes).T))
        def check(design, dtype, warp):
            return measure(theta, entered if warp else colors, design, dtype, warp, colors, weights)
        tests = dict(warp64=check(d, np.float64, True), warp32=check(d, np.float32, True),
                     grade32=check(d, np.float32, False))
        # Compare the very same slider settings with the density coupling disabled.
        if d != baseline:
            tests.update(warp32_uncoupled=check(baseline, np.float32, True),
                         grade32_uncoupled=check(baseline, np.float32, False))
        results[row["grade"]] = tests
    if len(results) != 9:
        raise ValueError("Incomplete grade set")
    return results


if __name__ == "__main__":
    calibration = run.read(args.calibration)
    d = wd.design(calibration, args.variant)
    rows = replay(d, sorted((args.fits / args.variant).glob("*.json")),
                  xyz.load_chart(args.chart), xyz.load_chart(args.validation), args.profile,
                  wd.design(calibration, "current"))
    run.save(args.output_dir, rows)
