"""Fit one fresh Grade for the matched B26 photographic rounding experiment."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b13_fit, b22_fit, b25_a02, b25_fit
from . import b26_model, b26_place, b26_view


BUDGET = (4, 500)


def candidate(kind, selection, index):
    if kind == "a02":
        if selection is not None or index != 0:
            raise ValueError("A02_1000 has no B26 layout")
        return b25_a02.DESIGN
    if selection["view"] != b26_view.VIEW or selection.get("blocked") or index < 0:
        raise ValueError("Invalid B26 OpenDRT selection")
    if kind == "continuous":
        entry, = selection["next"]
        if (index or entry["steps"] != b26_place.ROUND_STEPS or entry["view"] != selection["view"]
                or entry["inputs"] != selection["inputs"]):
            raise ValueError("Expected matched continuous B26 placement")
        widening = entry["expanded"]
    elif kind == "rounded":
        if index >= len(selection["next"]):
            return None
        entry = selection["next"][index]
        if not entry["legal"]:
            raise ValueError("Infeasible rounded B26 design")
        widening = selection["expanded"]
    else:
        raise ValueError("Unknown B26 rounding model")
    d = b26_model.Design.read(entry["design"])
    if d.law != "precision" or b26_place.Domain(d, widening=widening).hits():
        raise ValueError("Expected interior B26 Precision placement")
    return d


def fit(args):
    selection = run.read(args.selection) if args.selection else None
    d = candidate(args.model, selection, args.index)
    if d is None:
        return dict(unused=True)
    workers = run.pin(args.lane, args.lanes)
    mode = args.mode
    rows, reference, info = b26_view.training(args.chart, args.grade, args.profile, mode, args.reference)
    if (info["photo_count"] != 100 or (selection and info not in selection["inputs"])
            or (mode == "xyz" and reference.get("view") is not None)):
        raise ValueError("Mismatched B26 training chart, pilot or photo profile")
    if not np.allclose(b26_view.decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-10, rtol=1.e-10):
        raise ValueError("Invalid neutral reset")
    if args.model == "a02":
        jobs, reserve, code = list(b25_a02.starts(mode)), b25_a02.reserve, b25_a02.CODE
    else:
        jobs, reserve, code = list(b25_fit.starts(d, mode)), b13_fit.grade_reserve, d.key
    scale = reference["pilot"]["loss"]
    if not 0. < scale < np.inf or len(jobs) != BUDGET[0]:
        raise ValueError("Invalid pilot normalization or start count")
    result = b10_fit.solve(d, mode, {mode: (rows, scale)}, workers, BUDGET,
                           b22_fit.TRAVEL_WEIGHT, lambda *_: jobs,
                           backend_factory=b26_view.Backend, reserve_factory=reserve)[mode]
    return dict(view=b26_view.VIEW, model=args.model, code=code, design=d.fields(), inputs=info,
                mode=mode, budget=BUDGET, fit=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "grade", "profile", "output-dir", "reference", "selection"):
        p.add_argument("--" + key, type=Path, required=key != "selection")
    p.add_argument("--mode", choices=("xyz", "aces"), required=True)
    p.add_argument("--model", choices=("a02", "continuous", "rounded"), required=True)
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--lanes", type=int, required=True)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    run.save(args.output_dir, fit(args))


if __name__ == "__main__":
    main()
