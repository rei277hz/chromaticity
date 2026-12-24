"""Choose six fresh refits by crossing the training-only response winners."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_appearance as study, control_protection_select as previous, control_toning_select as trials


PHASES = ("capacity", "combined")


def select(training):
    initial = [d for d, in study.INITIAL]
    if set(training) != {d.key for d in initial}:
        raise ValueError("Expected the complete initial response study")
    baseline = training[study.BASELINE.key]["grades"]
    if not baseline or any(g["loss"] <= 0. for g in baseline.values()):
        raise ValueError("A relative comparison requires positive baseline losses")
    scores = {}
    for d in initial:
        row = training[d.key]
        if row["design"] != d.fields() or row["grades"].keys() != baseline.keys():
            raise ValueError(f"Inconsistent training designs or grades for {d.key}")
        ratios = [row["grades"][g]["loss"] / baseline[g]["loss"] for g in sorted(baseline)]
        if not np.isfinite(ratios).all() or min(ratios) < 0.:
            raise ValueError(f"Invalid training losses for {d.key}")
        scores[d.key] = float(np.mean(ratios))

    def order(d):
        return scores[d.key], d.key

    appearance = [min((d for d in initial if d.appearance != "current" and d.appearance_count == count),
                      key=order) for count in (5, 4, 3)]
    follow = sorted((d for d in initial if d.follow not in ("current", "split")), key=order)[:2]
    return {
        "training": training, "mean_training_ratio": scores,
        "parents": {"appearance": [d.key for d in appearance], "follow": [d.key for d in follow]},
        "batches": [[study.Design(a.appearance, f.follow).fields()] for a in appearance for f in follow],
    }


def batches(selection):
    if select(selection["training"]) != selection:
        raise ValueError("Inconsistent training selection or combined designs")
    return [[study.Design.read(fields) for fields in group] for group in selection["batches"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    trials.add_common(parser)
    parser.add_argument("--trials", type=Path, required=True)
    args = parser.parse_args()
    training = previous.prepare(args, experiment=study, predictor=study, references=())
    selection = select(training)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(json.dumps(selection, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
