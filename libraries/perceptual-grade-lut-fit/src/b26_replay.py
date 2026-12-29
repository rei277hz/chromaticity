"""Re-select the four-start winners on training loss and audit the frozen grades."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, b25_effective, b25_fit, b25_replay
from . import b26_audit, b26_curves, b26_fit, b26_model as model, linear
from .b25_saturation_fit import GRADES


def references(study):
    result = []
    for key, name in (("a02", "A02_1000"), ("b25", "B25 Original (continuous)")):
        grades = {}
        for grade in GRADES:
            design, theta, row = b25_effective.frozen(study, grade)[key]
            grades[grade] = dict(row, curves=b26_curves.curves(design, theta))
        result.append(dict(name=name, count=int(design.mask("xyz").sum()), design=design.fields(),
                           eligible=False, failures=[], inputs=study["inputs"], grades=grades))
    return result


def candidate(args):
    selection = run.read(args.layout)
    if not selection["next"]:
        return dict(skipped=True, placement=selection)
    entry, = selection["next"]
    d = b26_fit.design(entry)
    if selection["blocked"] or entry["design"] != selection["seeds"][entry["seed"]]["design"]:
        raise ValueError("Ineligible landmark selection")
    inputs = [r for r in entry["inputs"] if r["mode"] == "xyz"]
    if tuple(r["grade"] for r in inputs) != GRADES:
        raise ValueError("Expected both XYZ grades in placement order")
    grades = {}
    for (train, validation, path), grade in zip(args.input, GRADES, strict=True):
        item = run.read(path)
        if (train.stem != grade or validation.stem != grade or item["inputs"] != inputs[len(grades)]
                or item["mode"] != "xyz" or item["code"] != d.key or item["design"] != d.fields()
                or tuple(item["budget"]) != b25_fit.BUDGET):
            raise ValueError("Unmatched candidate Grade")
        row = b25_replay.replay(d, item["fit"], "xyz", args.chart, train, args.profile, item["inputs"], engine=model)
        theta = b25_replay.settings(d, "xyz", row["unit"], engine=model)
        test, target, weights, info = b22_fit.inputs(args.validation_chart, validation, args.profile, "xyz", "photo", 512)
        scores = b25_replay.errors(d, theta, "xyz", test, target, weights, engine=model)
        for trial in row["trials"]:
            t = b25_replay.settings(d, "xyz", trial["best_unit"], engine=model)
            trial.update(b25_replay.errors(d, t, "xyz", test, target, weights, engine=model))
        grades[grade] = dict(row, **scores, inputs=info, curves=b26_curves.curves(d, theta))

    # Open charts have no target-dependent display mask. Both grades use
    # identical input support, checked against the reference before ranking.
    source, _, mass, _ = b22_fit.inputs(args.chart, train, args.profile, "xyz", "photo", 256)
    scene = np.vstack((source.pixels, test.pixels)) @ linear.XYZ_D65_TO_AP1.T
    audit = b26_audit.audit(d, list(grades.values()), scene,
                            weights=(np.where(source.halves()[1], mass, 0.), weights))
    return dict(name=entry["label"], count=int(d.mask("xyz").sum()), design=d.fields(), inputs=inputs,
                grades=grades, audit=audit, placement=selection, budget=b25_fit.BUDGET)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "validation-chart", "profile", "study", "layout", "output-dir"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--input", type=Path, nargs=3, action="append")
    args = parser.parse_args()
    run.pin(args.lane, 24)
    result = references(run.read(args.study)) if args.study else candidate(args)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
