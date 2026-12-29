"""Joint, continuous B01 placement on the 18 matched training distributions."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import a02_highlights, alt_order_run as run, b01_loss, b01_model
from . import f9_layout as layout, f9_model as model, f9_place, f9_search, xyz


def training(args):
    source = xyz.load_chart(args.chart)
    baseline = run.read(args.calibration)
    if (source.digest != baseline["chart"] or baseline["code"] != a02_highlights.CODE
            or source.size != 256 or len(args.input) != 9
            or {Path(path).stem for path, _, _ in args.input} != baseline["targets"].keys()):
        raise ValueError("Missing matched A02_1000 training denominators")
    rows = []
    for path, mode, profile in args.input:
        grade = Path(path)
        row = baseline["targets"][grade.stem]
        if row["mode"] != mode:
            raise ValueError("Inconsistent B01 scoring mode")
        training = run.inputs(source, grade, mode, Path(profile))[-1]
        for key in run.OBJECTIVES:
            fit = row["winners"][key]
            rows.append((mode, fit["unit"], training[key], fit["loss"]))
    return rows


def rank(trial):
    placement = trial["placement"]
    return placement["ratio"], placement["seed"]


def search(rows, slot, workers, previous):
    placements, errors = [], []

    def solve(design, units, steps, phase, expanded=False):
        try:
            result, info = f9_place.joint(f9_search.start_rows(rows, units), design, steps, workers=workers,
                                          expanded=expanded, loss_fn=b01_loss.loss,
                                          curvature_fn=b01_loss.curvature)
        except FloatingPointError as exc:
            errors.append(dict(seed=seed, phase=phase, reason=str(exc)))
            return None
        fitted = info.pop("units")
        info.pop("scales")
        placement = dict(info, seed=seed, phase=phase, expanded=expanded, locations=list(result.locations))
        placements.append(placement)
        return dict(design=result.fields(), placement=placement, units=fitted)

    if not previous:
        seed = slot
        design = layout.seed(b01_model.FIXED, seed)
        initial = [model.remap(z, a02_highlights.A02_1000, design) for _, z, _, _ in rows]
        trial = solve(design, initial, 350, "seed")
    else:
        if sorted(job["seed"] for job in previous) != list(range(8)):
            raise ValueError("Expected eight B01 seed runs")
        candidates = sorted((job["trial"] for job in previous if job["trial"]), key=rank)
        if len(candidates) < 2:
            raise ValueError("Fewer than two valid B01 seeds")
        start = candidates[slot]
        seed = start["placement"]["seed"]
        trial = solve(model.Design.read(start["design"]), start["units"], 2400, "refine")
        if trial and trial["placement"]["boundaries"]:
            design = model.Design.read(trial["design"])
            if set(trial["placement"]["boundaries"]) - set(layout.boundaries(design, expanded=True)):
                trial = solve(design, trial["units"], 2400, "expand", expanded=True)
    return dict(seed=seed, placements=placements, trial=trial, errors=errors)


def select(jobs):
    if (len(jobs) != 10 or sorted(row["seed"] for row in jobs[:8]) != list(range(8))
            or len({row["seed"] for row in jobs[8:]}) != 2):
        raise ValueError("Incomplete B01 placement runs")
    trials = [job["trial"] for job in jobs[8:] if job["trial"]]
    if not trials:
        raise ValueError("No B01 refinement produced a finite training result")
    for trial in trials:
        design = model.Design.read(trial["design"])
        record = trial["placement"]
        if (len(layout.independent(design)) != 10 or design.ties or not np.isfinite(record["ratio"])
                or record["locations"] != list(design.locations)
                or record["boundaries"] != layout.boundaries(design, expanded=record["expanded"])):
            raise ValueError("Invalid B01 continuous placement")
    # Keep a constrained best result visible if both solutions hit hard bounds.
    best = min(trials, key=rank)
    return dict(next=[dict(code=b01_model.CONTINUOUS_CODE, design=best["design"])],
                winner=best["placement"], placements=[r for job in jobs for r in job["placements"]],
                errors=[e for job in jobs for e in job["errors"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chart", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--slot", type=int)
    parser.add_argument("--previous", type=Path, action="append", default=[])
    args = parser.parse_args()
    jobs = [run.read(path) for path in args.previous]
    if args.slot is None:
        result = select(jobs)
    else:
        workers = run.pin(9 + args.slot, 17) if not jobs else run.pin(3 + args.slot, 5)
        result = search(training(args), args.slot, workers, jobs)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
