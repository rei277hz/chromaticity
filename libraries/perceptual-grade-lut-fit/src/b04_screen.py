"""B04 short continuous placement and full-training rescore."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_place, b03_model, b04_layout, b04_model as model
from . import control_appearance, f9_place, f9_search


GROUPS = ((0, 1, 2, 3), (4, 5, 6, 7), (8,), (9,))
LANES = 24


def initial(prior, family, geometry, response):
    lo, lower, mid, upper, hi = prior.saturation
    gap = model.GAPS[geometry]
    mid = np.clip(mid, 2. * gap, 1. - 2. * gap)
    lo, hi = min(lo, mid - 2. * gap), max(hi, mid + 2. * gap)
    if geometry in (5, 7):
        lo, hi = 0., 1.
    if geometry in (6, 7):
        lower, upper = .5 * (lo + mid), .5 * (mid + hi)
    else:
        lower = np.clip(lower, lo + gap, mid - gap)
        upper = np.clip(upper, mid + gap, hi - gap)
    return model.Design(family, color=7 if response == 2 else 8, locations=prior.locations,
                        saturation=(lo, lower, mid, upper, hi), geometry=geometry, response=response,
                        skew={4: 1., 5: -1.}.get(response, 0.))


def warm_start(design, unit, mode):
    z = np.array(unit, dtype=float)
    if design.response == 2:
        z[-2] = z[-1]
    if design.response == 3:
        positions = [control_appearance.FOLLOW, -2, -1]
        z[positions] = .5 + (z[positions] - .5) * (.9 / .97)
    return np.where(design.mask(mode), z, design.origin)


def solver(program, workers):
    return partial(f9_place.joint, program=program, workers=workers, expanded=True, layout_module=b04_layout,
                   curvature_fn=partial(f9_place._curvature, backend=model),
                   loss_fn=partial(f9_place._loss, backend=model))


def screen(rows, prior, units, candidates, workers):
    # G0..7 differ only in the host layout. Share one compiled program within each lane.
    solve = solver(candidates[0], workers)
    sampled = f9_place.sample_rows(rows, 1024)
    results = []
    for design in candidates:
        warm = [warm_start(design, u, r[0]) for u, r in zip(units, rows, strict=True)]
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
    for key in ("chart", "output-dir", "calibration", "selection", "trials", "parents", "finalists"):
        parser.add_argument("--" + key, type=Path, required=key in ("output-dir", "chart", "calibration"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.index, 6 if args.finalists else LANES)
    rows = b01_place.training(args)
    chart = run.read(args.calibration)["chart"]
    if args.finalists:
        finalists = run.read(args.finalists)
        start = finalists["selected"][args.index]
        design = model.Design.read(start["design"])
        if finalists["chart"] != chart or start["code"] != design.key:
            raise ValueError("Invalid B04 refinement seed")
        placed, info = solver(design, workers)(f9_search.start_rows(rows, start["units"]), design, 40)
        info.pop("scales")
        info.pop("units")
        run.save(args.output_dir, dict(chart=chart, code=placed.key, design=placed.fields(), **info))
        return
    selection = run.read(args.selection)
    key = model.REFERENCES[1]
    i, = [i for i, row in enumerate(selection["next"]) if row["code"] == key]
    _, prior, _ = b03_model.entry(selection, i)
    units = []
    for path, mode, _ in args.input:
        trial = f9_search.read_trial(args.trials / str(i), Path(path).stem, mode, prior.fields(),
                                     b03_model.BUDGET, chart)
        if trial["code"] != key:
            raise ValueError("Invalid B03 warm start")
        units.extend(trial["winners"][w]["unit"] for w in run.OBJECTIVES)
    if args.parents:
        parents = run.read(args.parents)
        if parents["chart"] != chart:
            raise ValueError("B04 geometry chart mismatch")
        d = parents["selected"][args.index // 6]["design"]
        candidates = [initial(prior, d["family"], d["geometry"], args.index % 6 + 1)]
    else:
        family = model.FAMILIES[args.index // len(GROUPS)]
        candidates = [initial(prior, family, g, 0) for g in GROUPS[args.index % len(GROUPS)]]
    results = screen(rows, prior, units, candidates, workers)
    run.save(args.output_dir, dict(chart=chart, results=results))


if __name__ == "__main__":
    main()
