"""Matched short refits and fresh four-start confirmation, conditional on the control study."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, required=True)
    lanes = cpu.partitions(36, 36, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[early.parse_known_args()[0].lane % len(lanes)])

import numpy as np

from . import alt_order_run as run, jmh_trial, jmh_trio_model as models


def selected(budget, decision):
    if budget == "short":
        keys = [] if decision["qualifying"] else ["current", *models.IDS]
    elif budget == "full":
        advance = decision["next"]
        if len(advance) > 2 or len(set(advance)) != len(advance) or not set(advance) <= set(models.IDS):
            raise ValueError("Select at most two distinct adaptive shadow designs")
        keys = ["current", *advance] if advance else []
    else:
        raise ValueError("Unexpected fit budget")
    return dict(budget=budget, keys=keys)


def transfer(d, original, mode):
    """Match original height and derivative at the new pivot and preserve the upper interval."""
    values, clips = jmh_trial.transfer(d, original, mode)
    if d.key == "current":
        return values, clips
    src, _, rates, slopes = models.curve(models.design("current"), original)
    warm = models.curve(d, values | dict(shadow_contrast=0., midtone_contrast=0.))
    pivot = warm[0][-4]
    i = np.searchsorted(src[1:-1], pivot, side="right")
    t = (pivot - src[i]) / (src[i + 1] - src[i])
    a, b, r = slopes[i], slopes[i + 1], rates[i]
    derivative = (r / (r + (a + b - 2. * r) * t * (1. - t)))**2 * (
        a * (1. - t)**2 + 2. * r * t * (1. - t) + b * t**2)
    for key, factor in (("shadow_contrast", derivative / warm[3][-4]),
                        ("midtone_contrast", slopes[2] / warm[3][-3])):
        raw = float(np.log2(factor))
        clips.pop(key, None)
        values[key] = float(np.clip(raw, *d.limits[key]))
        if abs(values[key] - raw) > 1.e-9:
            clips[key] = raw
    return values, clips


def batch(args):
    selection = run.read(args.selection)
    if selection["budget"] != args.budget:
        raise ValueError("Mismatched refit selection")
    short = args.budget == "short"
    args.steps = jmh_trial.SHORT if short else jmh_trial.FULL
    stride = 4 if short else 3
    return [jmh_trial.fit_design(args, models.design(k), transfer_fn=transfer)
            for k in selection["keys"][args.batch::stride]]


if __name__ == "__main__":
    import jax
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "profile", "grade", "selection", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("xyz", "aces"))
    parser.add_argument("--budget", required=True, choices=("short", "full"))
    parser.add_argument("--lane", required=True, type=int)
    parser.add_argument("--batch", required=True, type=int)
    arguments = parser.parse_args()
    run.save(arguments.output_dir, batch(arguments))
