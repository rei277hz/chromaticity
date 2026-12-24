"""Isolate the slope-axis law with equal-budget refits of all F9-044 grade controls."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_report as paired, alt_order_run as run, balance_model, balance_replay
from . import f9_fit, f9_model as model, f9_search, f9_transition as study, warp_fit, xyz


def fit(args, placement, workers):
    path, mode, profile = args.input[0]
    grade = Path(path)
    root = args.output_dir
    result = None
    if placement["rounded"] is not None:
        design = study.design_at(placement["rounded"])
        source = xyz.load_chart(args.chart)
        data = run.inputs(source, grade, mode, Path(profile))[-1]
        starts, limit = f9_fit.BUDGET["short"]
        backend = study.Model(placement["kind"])
        winners = warp_fit.fit(design, data, mode, workers, starts, limit, model=backend)
        result = dict(grade=grade.stem, mode=mode, kind=backend.kind, design=design.fields(), chart=source.digest,
                      starts=starts, limit=limit, winners=winners)
    run.save(root, result, grade.stem + ".json")
    (root / "done").write_text("complete\n")


def highlights(source, error, keep, mass):
    ids = keep & (source.pixels[:, 1] >= 1.)
    share = mass[ids].sum() / mass[keep].sum()
    contribution = np.sum(mass[ids, None] * error[ids]**2) / mass[keep].sum()
    return dict(pixels=int(ids.sum()), share=float(share), contribution=float(contribution),
                loss=float(contribution / share) if share else None)


def score(args, placement):
    if placement and placement["rounded"] is None:
        return dict(placement=placement, result=None)
    design = study.design_at(placement["rounded"]) if placement else model.BASELINE
    source = xyz.load_chart(args.chart)
    backend = study.Model(placement["kind"] if placement else "reciprocal")
    units, entries = [], {}
    fields = design.fields() if placement else balance_model.BASELINE.fields()
    for path, mode, profile in args.input:
        grade = Path(path)
        r = f9_search.read_trial(args.trials, grade.stem, mode, fields, f9_fit.BUDGET["short"], source.digest)
        if placement and r["kind"] != backend.kind:
            raise ValueError("Unmatched F9 slope curve")
        pixels, _, keep, weights, _ = run.inputs(source, grade, mode, Path(profile))
        entries[grade.stem] = r, paired.chart_fit.target_coordinates(pixels[keep], mode), keep, weights
        units.extend(r["winners"][k]["unit"] for k in run.OBJECTIVES)
    result = paired.replay(args, source, design, None, units, entries, backend=backend, screens=backend.screen,
                           physical=model.physical, region_stats=highlights)
    result["costs"] = balance_replay.cost(design, backend=backend)
    result["response"] = study.response(backend.kind, design.locations[5])
    return dict(placement=placement, result=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "output-dir", "calibration", "selection", "trials", "previous",
                 "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + name, type=Path, required=name in ("chart", "output-dir"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--slot", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    workers = run.pin(args.slot, args.lanes)
    entry = run.read(args.selection) if args.selection else None
    if args.trials:
        result = score(args, entry)
    elif entry:
        fit(args, entry, workers)
        return
    else:
        kind = study.axis.KINDS[args.index]
        rows = study.prepare(f9_search.training(args))
        result = study.placement(kind, rows, workers)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
