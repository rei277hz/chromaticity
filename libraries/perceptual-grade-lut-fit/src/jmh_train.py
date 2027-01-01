"""Matched four-start confirmation of rounded and continuous PG 0.1 layouts."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, linear, ok_model, ok_score, ok_train
from . import pg01_model as pg, pg01_solver, pg01_spec as spec

FORMAT = "pg01-jmh-round-v1"
STEPS = 500
STARTS = ((0., 0., 0.), (.25, .55, 0.), (-.35, .25, -.15), (.5, .8, .25))
PEAKS = (2, 6, 13)


def starts(d, mode):
    result = []
    for exposure, strength, density in STARTS:
        unit = d.origin.copy()
        unit[0] += exposure / (linear.UPPER[0] - linear.LOWER[0])
        if mode == "aces":
            unit[pg.STRENGTH] = strength
            unit[pg.DENSITY] = (density - spec.DENSITY_MIN) / (spec.DENSITY_MAX - spec.DENSITY_MIN)
        result.append(unit)
    return result


def stamp(d, info, mse, key):
    meta = ok_train.stamp(d, info, mse, key != "pg", ok_train.REFITS)
    return dict(meta, format=FORMAT, id=key, budgets=[STEPS], starts=[list(x) for x in STARTS])


def candidate(key, selection):
    if key == "pg":
        if selection is not None:
            raise ValueError("PG reference must use the shipped landmarks")
        return ok_model.design("cam")
    if selection["format"] != FORMAT:
        raise ValueError("Wrong JMh selection format")
    if key in ("free", "fixed"):
        if selection["id"] != key:
            raise ValueError("Mismatched continuous layout")
        layout = selection["best"]["layout"]
    else:
        rows = [item for item in selection["next"] if item["id"] == key]
        if not rows:
            return None
        item, = rows
        if not item["legal"]:
            raise ValueError("Illegal rounded layout")
        layout = item["layout"]
    d = ok_model.design("jmh", layout)
    if key != "free" and not np.allclose(np.asarray(d.layout)[list(PEAKS)],
                                         ok_model.neutral(1000., "jmh"), rtol=0., atol=1.e-10):
        raise ValueError("Expected exactly three 1,000-nit anchors")
    return d


def train(args):
    selection = run.read(args.selection) if args.selection else None
    d = candidate(args.id, selection)
    if d is None:
        return dict(unused=True, id=args.id)
    workers = run.pin(args.lane, 9)
    rows, mse, info = ok_train.training(args.chart, args.grade, args.profile, args.mode)
    if selection and info not in selection["inputs"]:
        raise ValueError("Changed photographic inputs")
    fit = pg01_solver.solve(d, args.mode, rows, workers, STEPS, starts(d, args.mode), b22_fit.PILOT_STEPS,
                            b22_fit.TRAVEL_WEIGHT, evaluator=ok_train.Objective(mse))
    controls, theta = ok_train.check_settings(d, args.mode, fit)
    data = b22_fit.inputs(args.chart, args.grade, args.profile, args.mode, "photo", 256)
    scores, inverse, _ = ok_score.chart_scores(d, theta, args.mode, mse, data, validation=False)
    if not np.isclose(scores["train"]["mix"], fit["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError("Recovered controls changed the training loss")
    row = dict(grade=info["grade"], mode=args.mode, steps=STEPS, optimizer=fit, controls=controls,
               losses=scores, inverse=[inverse], inverse_error=inverse["error"])
    return dict(provenance=stamp(d, info, mse, args.id), fit=row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "profile", "grade"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--selection", type=Path)
    p.add_argument("--id", required=True)
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--mode", choices=("xyz", "aces"), required=True)
    args = p.parse_args()
    run.save(args.output_dir, train(args))


if __name__ == "__main__":
    main()
