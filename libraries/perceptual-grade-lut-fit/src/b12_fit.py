"""Short B12 study, with the same two cold draws for all three layouts."""
import argparse
from dataclasses import replace
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_place, b03_feasibility, b09_layout, b09_model
from . import b10_fit, b10_model, b10_place, b10_replay, b12_model, f9_place, f9_search


def placement(args):
    workers = run.pin(0, 1)
    source = run.read(args.continuous)
    label = source["code"]
    base = b10_model.Design.read(source["design"])
    if (label != "B10-008" or base.key != label or source["budget"] != [4, 200] or not source["moderate"]
            or source["penalty"] != .008 or source["chart"] != run.read(args.calibration)["chart"]):
        raise ValueError("B12 requires the B10-008 training winners on the matched chart")
    fixed = replace(b12_model.Design.read(base.fields()), seed=0)
    if len(b09_layout.Domain(fixed, expanded=True).active) != 15 or fixed.ties:
        raise ValueError("Expected independent B10 landmarks")
    rows = b01_place.training(args)
    units = []
    for path, mode, _ in args.input:
        item = source["targets"][Path(path).stem]
        if item["mode"] != mode:
            raise ValueError("Wrong B10 training mode")
        for weight in run.OBJECTIVES:
            unit = np.asarray(item["values"][weight]["unit"])
            active = fixed.mask(mode)
            moved = np.where(active, unit, fixed.origin)
            before = b10_model.decode(unit, base.mask(mode), base)
            after = b12_model.decode(moved, active, fixed)
            if not np.allclose(before[active], after[active], atol=1.e-10, rtol=1.e-11):
                raise ValueError("B12 transport changed a shared control")
            units.append(moved)
    placed, info = f9_place.joint(
        f9_search.start_rows(rows, units), fixed, 40, workers=workers, program=fixed, expanded=True,
        layout_module=b09_layout, regularizer=partial(b10_place.regularizer, fixed, 13.),
        loss_fn=partial(f9_place._loss, backend=b12_model),
        curvature_fn=partial(f9_place._curvature, backend=b12_model))
    info.pop("scales")
    info.pop("units")
    layouts = [(base, "B10-008 short reference"), (fixed, "B12 fixed landmarks"),
               (replace(placed, seed=1), "B12 continuous refit")]
    entries = [dict(code=d.key, label=name, design=d.fields(), penalty=.008) for d, name in layouts]
    return dict(chart=source["chart"], next=entries, placement=info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "calibration", "continuous", "output-dir",
                "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=key in ("chart", "output-dir"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    for key in ("index", "lanes"):
        parser.add_argument("--" + key, type=int)
    args = parser.parse_args()
    args.starts, args.moderate = 2, True
    budget = b09_model.budget(args.starts)
    if args.continuous:
        run.save(args.output_dir, placement(args))
    elif args.validation:
        b10_replay.replay(args, b12_model)
    elif args.trials:
        b03_feasibility.screen_trials(args, b12_model, args.lanes, budget=budget)
    else:
        b10_fit.refit(args, budget, study=b12_model, cold_start=True)


if __name__ == "__main__":
    main()
