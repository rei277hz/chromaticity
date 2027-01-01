"""Isolate the response of the original rounded JMh looks without any optimization."""
import argparse
from functools import partial
import os
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:12])

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, jmh_shadow as sh, linear, ok_model, ok_train


def variants(row):
    c = row["controls"]
    d = sh.design("current")
    base = sh.parameters(d, c)
    yield "current", base, d.layout
    for label, names in (("reset-input", [sh.LOW]), ("reset-contrast", ["shadow_contrast"]),
                         ("reset-shadows", sh.SHADOWS), ("reset-low-tint", sh.LOW_TINT)):
        yield label, sh.parameters(d, c | dict.fromkeys(names, 0.)), d.layout
    for key in sh.SHADOW_EV:
        layout = sh.design(key).layout
        pair = sh.compensate(c, d.layout, layout)
        yield key, base, layout
        yield key + "-compensated", sh.parameters(d, c | dict(zip(sh.SHADOWS, pair, strict=True))), layout


@partial(jax.jit, static_argnames=("d", "mode"))
def predict(theta, scene, layout, d, mode):
    stages = {}
    result = sh.grade(theta, scene, design=d, display=mode == "aces", layout=layout, trace=stages)
    return ok_train.features(ok_train.viewed(result, mode)), stages["input"][:, 0], stages["black"][:, 0]


def split(path, grades, profile, key):
    size = 512 if key == "validation" else 256
    d = sh.design("current")
    frozen = sh.frozen()
    fits = frozen["model"]["fits"]
    rows = {}
    for row in fits:
        grade, mode = row["grade"], row["mode"]
        origin = frozen["inputs"][grade]
        chart, target, mass, info = b22_fit.inputs(path, grades / (grade + ".exr"), profile, mode, "photo", size)
        if info != origin["training" if size == 256 else "validation"]:
            raise ValueError("Unmatched frozen JMh input")
        if size == 256:
            mass = np.where(chart.holdout == (key == "holdout"), mass, 0.)
        scene = chart.pixels @ linear.XYZ_D65_TO_AP1.T
        expected = ok_train.features(target)
        values = {}
        for name, theta, layout in variants(row):
            predicted, input_j, after_black = predict(theta, scene, np.asarray(layout), d, mode)
            if name == "current":
                tone_low = float(sh.curve(d, theta)[0][1])
                light = np.abs(np.asarray(after_black))
                minimum = float(light[mass > 0.].min())
                minimum_ev = float(np.log2(float(ok_model.nits(minimum, d.space)) / sh.spec.REFERENCE)) if minimum else None
                support = dict(tone_first=float(np.average(np.abs(input_j) <= tone_low, weights=mass)),
                               shadow_fade=float(np.average(light <= d.layout[3], weights=mass)),
                               shadow_support=float(np.average(light < d.layout[4], weights=mass)),
                               lowest_pre_toning_j=minimum, lowest_pre_toning_ev=minimum_ev)
            diff = np.asarray(predicted - expected).reshape(-1, 3, 3)
            loss = (np.sum(diff**2, axis=2) / origin["mse"]).mean(axis=1)
            actual = float(np.average(loss, weights=mass))
            if not np.isfinite(actual):
                raise ValueError("Nonfinite shadow response")
            values[name] = actual
        if key != "train" and not np.isclose(values["current"], row["losses"][key]["mix"], rtol=1.e-6, atol=1.e-9):
            raise ValueError("Frozen response differs from original")
        rows[grade] = dict(loss=values, changes={k: 100. * (v / values["current"] - 1.) for k, v in values.items()},
                           input_ev=frozen["model"]["grid"]["Tone Low Midtones"] + row["controls"][sh.LOW],
                           black=row["controls"]["merged_black_level"], **support)
    stats = {}
    for name in values:
        changes = [r["changes"][name] for r in rows.values()]
        stats[name] = dict(mean=mean(changes), worst=max(changes), largest_abs=max(map(abs, changes)))
    return dict(grades=rows, stats=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "validation", "primary-grades", "validation-grades", "profile", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    run.save(args.output_dir, dict(train=split(args.chart, args.primary_grades, args.profile, "train"),
                                   holdout=split(args.chart, args.primary_grades, args.profile, "holdout"),
                                   validation=split(args.validation, args.validation_grades, args.profile, "validation")))
