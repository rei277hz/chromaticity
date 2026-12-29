"""Freeze each fit using training error and unweighted numerical checks only."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_replay, b03_model as model, f9_search, xyz


def feasibility(design, theta, train_scene, mode):
    """Run the same screens as final replay, restricted to training rows and stage probes."""
    screens = b02_replay.screen(design, theta, train_scene, mode, None)
    failures = {name: record for name, record in screens.items() if not record["passed"]}
    errors = [record["max_error"] for name, record in screens.items() if name != "output"]
    result = dict(passed=not failures, failures=failures, max_error=None if None in errors else max(errors))
    if "strict" in screens["open_roundtrip"]:
        strict = {name: record for name, record in screens.items() if not record.get("strict", record)["passed"]}
        result.update(strict_passed=not strict, strict_failures=strict)
    return result


def choose(fit, ids):
    """Return the feasible training winner. Exact reset wins ties, then lower Sobol ID."""
    starts = {s["start"]: s for s in fit["starts"]}
    candidates = [(None, fit["reset_loss"], fit["reset_feasibility"])]
    # B09's optional travel penalty is part of selection only. Replay always
    # checks the unpenalized pixel loss, including for omitted-start tests.
    candidates.extend((i, starts[i].get("objective", starts[i]["loss"]), starts[i]["feasibility"]) for i in sorted(ids))
    if any(not np.isfinite(loss) or loss < 0. for _, loss, _ in candidates):
        raise ValueError("Invalid B03 training loss")
    admitted = [(index, loss) for index, loss, screen in candidates if screen["passed"]]
    if not admitted:
        raise ValueError("No feasible B03 start or reset")
    return min(admitted, key=lambda row: row[1])[0]


def freeze(design, backend, mode, train_scene, fits):
    """Use the same retained training rows for both weights, including zero photo mass."""
    reset = feasibility(design, design.reset, train_scene, mode)
    for fit in fits.values():
        fit["reset_feasibility"] = reset
        starts = {}
        for record in fit["starts"]:
            z = np.asarray(record["best_unit"])
            if (z.shape != design.origin.shape or not np.all((z >= 0.) & (z <= 1.))
                    or not design.certified(design.warp_values(z))):
                raise ValueError("Uncertified B03 start")
            theta = backend.decode(z, design.mask(mode), design)
            record["feasibility"] = feasibility(design, theta, train_scene, mode)
            starts[record["start"]] = record
        best = choose(fit, starts)
        choices = {None: dict(loss=fit["reset_loss"], best_unit=design.origin.tolist())}
        choices.update((i, starts[i]) for i in sorted(starts))
        def objective(i):
            return choices[i].get("objective", choices[i]["loss"])

        unconstrained = min(choices, key=objective)
        loss = choices[best]["loss"]
        fit.update(start=best, loss=loss, unit=choices[best]["best_unit"], unconstrained_start=unconstrained,
                   loss_cost=objective(best) - objective(unconstrained))
        if "penalty_weight" in fit:
            fit.update(objective=objective(best), penalty_cost=choices[best].get("penalty_cost", 0.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    screen_trials(args, model, model.LANES)


def screen_trials(args, model, lanes, *, budget=None):
    run.pin(args.index, lanes)
    selection = run.read(args.selection)
    code, design, backend = model.entry(selection, args.index)
    source = xyz.load_chart(args.chart)
    if source.digest != selection["chart"] or source.size != 256 or len(args.input) != 9:
        raise ValueError("Missing training inputs for B03 screening")
    for path, mode, profile in args.input:
        grade = Path(path)
        trial = f9_search.read_trial(args.trials, grade.stem, mode, design.fields(), budget or model.BUDGET, source.digest)
        if trial["code"] != code:
            raise ValueError("Unexpected trial in B03 training screens")
        # The uniform split retains all eligible training pixels, including
        # signed rows where the photographic weights vanish.
        scene = run.inputs(source, grade, mode, Path(profile))[-1]["uniform"][0]
        freeze(design, backend, mode, scene, trial["winners"])
        run.save(args.output_dir, trial, grade.stem + ".json")


if __name__ == "__main__":
    main()
