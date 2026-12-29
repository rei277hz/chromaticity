"""Short B05 landmark fits with a common B03 warm start and full training rescore."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_place, b03_model, b05_layout, b05_model as model
from . import f9_place, f9_search


SEED = "B03-T9-C8-early"
RESPONSES = (2, 7)
GROUPS = [(g, r, False) for r in RESPONSES for g in model.RAMPS] + [(0, r, True) for r in RESPONSES]
LANES = len(GROUPS)
FINALISTS = 6


def lane(index):
    """Each lane shares its compiled ramp and parameter count across all spacing floors."""
    geometry, response, targeted = GROUPS[index]
    return [(geometry, response, s, targeted) for s in model.SPACINGS if not targeted or s > 1]


def initial(prior, geometry, response, spacing, targeted=False):
    lo, lower, mid, upper, hi = prior.saturation
    lower_gap = spacing / 100.
    other_gap = .01 if targeted else lower_gap
    # Project the same prior into the two domains. Give the optional neutral
    # band a 1%-wide opening so the free parameter starts off its boundary.
    half = .005 if response == 7 else 0.
    mid = np.clip(mid, other_gap + lower_gap + half, 1. - 2. * other_gap - half)
    left, right = mid - half, mid + half
    lo = min(lo, left - lower_gap - other_gap)
    hi = max(hi, right + 2. * other_gap)
    lower = np.clip(lower, lo + other_gap, left - lower_gap)
    upper = np.clip(upper, right + other_gap, hi - other_gap)
    neutral = (left, right) if response == 7 else (mid,)
    return model.Design(family=12, locations=prior.locations, saturation=(lo, lower, *neutral, upper, hi),
                        geometry=geometry, response=response, spacing=spacing, targeted=targeted)


def warm_start(design, unit, mode):
    # Only B03 C8 has the middle slider. B05's second coefficient is Highlight.
    z = np.array(unit, dtype=float)
    z[-2] = z[-1]
    return np.where(design.mask(mode), z, design.origin)


def solver(program, workers):
    return partial(f9_place.joint, program=program, workers=workers, expanded=True, layout_module=b05_layout,
                   curvature_fn=partial(f9_place._curvature, backend=model),
                   loss_fn=partial(f9_place._loss, backend=model))


def screen(rows, prior, units, candidates, workers):
    solve = solver(candidates[0], workers)
    sampled = f9_place.sample_rows(rows, 1024)
    warm = [warm_start(candidates[0], u, r[0]) for u, r in zip(units, rows, strict=True)]
    results = []
    for design in candidates:
        placed, info = solve(f9_search.start_rows(sampled, warm), design, 30)
        controls = info.pop("units")
        info.pop("scales")
        _, score = solve(f9_search.start_rows(rows, controls), placed, 0, fixed=True)
        results.append(dict(code=placed.key, design=placed.fields(), seed=prior.key,
                            units=controls, sample=info, ratio=score["ratio"], ratios=score["ratios"],
                            boundaries=info["boundaries"]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "calibration", "selection", "trials", "finalists"):
        parser.add_argument("--" + key, type=Path, required=key in ("output-dir", "chart", "calibration"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.index, FINALISTS if args.finalists else LANES)
    rows = b01_place.training(args)
    chart = run.read(args.calibration)["chart"]
    if args.finalists:
        finalists = run.read(args.finalists)
        start = finalists["selected"][args.index]
        design = model.Design.read(start["design"])
        if finalists["chart"] != chart or start["code"] != design.key:
            raise ValueError("Invalid B05 refinement seed")
        placed, info = solver(design, workers)(f9_search.start_rows(rows, start["units"]), design, 40)
        info.pop("scales")
        info.pop("units")
        run.save(args.output_dir, dict(chart=chart, code=placed.key, design=placed.fields(), **info))
        return
    selection = run.read(args.selection)
    i, = [i for i, row in enumerate(selection["next"]) if row["code"] == SEED]
    _, prior, _ = b03_model.entry(selection, i)
    units = []
    for path, mode, _ in args.input:
        trial = f9_search.read_trial(args.trials / str(i), Path(path).stem, mode, prior.fields(),
                                     b03_model.BUDGET, chart)
        if trial["code"] != SEED:
            raise ValueError("Invalid B03 warm start")
        units.extend(trial["winners"][w]["unit"] for w in run.OBJECTIVES)
    candidates = [initial(prior, *spec) for spec in lane(args.index)]
    results = screen(rows, prior, units, candidates, workers)
    run.save(args.output_dir, dict(chart=chart, results=results))


if __name__ == "__main__":
    main()
