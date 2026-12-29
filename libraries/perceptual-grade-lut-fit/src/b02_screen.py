"""Training-only placement of one exact Tone and color combination."""
import argparse
from dataclasses import replace
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b01_fit, b01_place, b02_model as model, f9_fit, f9_place, f9_search
from .a02_highlights import A02_1000


def place(candidate, rows, b01, units, workers, *, count=2048, steps=100):
    solve = partial(f9_place.joint, program=candidate, workers=workers, expanded=True,
                    curvature_fn=partial(f9_place._curvature, backend=model),
                    loss_fn=partial(f9_place._loss, backend=model))
    initials = []
    for source, values, label in ((A02_1000, [r[1] for r in rows], model.REFERENCE),
                                  (b01, units, model.b01_model.CONTINUOUS_CODE)):
        design = replace(candidate, locations=source.locations)
        warm = [design.transfer(unit, source, tangent=source == A02_1000) for unit in values]
        initials.append((label, design, warm))
    return refine(rows, initials, solve, count=count, steps=steps)


def refine(rows, initials, solve, *, count, steps):
    """Full-data rescore of each sampled fit before selecting the one to refine."""
    sampled = f9_place.sample_rows(rows, count)
    seeds, starts = [], []
    for label, design, warm in initials:
        placed, info = solve(f9_search.start_rows(sampled, warm), design, steps)
        controls = info.pop("units")
        info.pop("scales")
        full = f9_search.start_rows(rows, controls)
        _, score = solve(full, placed, 0, fixed=True)
        seeds.append(dict(source=label, sample=info, ratio=score["ratio"], design=placed.fields()))
        starts.append((full, placed))

    chosen = min(range(len(seeds)), key=lambda i: seeds[i]["ratio"])
    refined, info = solve(*starts[chosen], steps)
    info.pop("units")
    info.pop("scales")
    return dict(code=refined.key, design=refined.fields(), seeds=seeds, seed=seeds[chosen]["source"], **info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "calibration", "selection", "trials"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    workers = run.pin(args.index % args.lanes, args.lanes)
    code, b01 = b01_fit.design_for(run.read(args.selection))
    rows = b01_place.training(args)
    chart = run.read(args.calibration)["chart"]
    units = []
    for path, mode, _ in args.input:
        trial = f9_search.read_trial(args.trials, Path(path).stem, mode, b01.fields(), f9_fit.BUDGET["final"], chart)
        if trial["code"] != code:
            raise ValueError("Invalid B01 warm start")
        units.extend(trial["winners"][w]["unit"] for w in run.OBJECTIVES)
    candidate = model.candidates()[args.index]
    result = place(candidate, rows, b01, units, workers)
    run.save(args.output_dir, dict(chart=chart, **result))


if __name__ == "__main__":
    main()
