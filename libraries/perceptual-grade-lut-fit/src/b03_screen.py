"""Short two-start joint placement for B03 on training pixels alone."""
import argparse
from dataclasses import replace
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_knots, alt_order_run as run, alt_tone, b01_place, b02_color, b02_model, b02_screen
from . import b03_layout, b03_model as model, f9_fit, f9_place, f9_search
from .a02_highlights import A02_1000, CODE as REFERENCE


def warm_start(candidate, source, units, modes):
    # Same saturation controls on the archived C5/C6 fits. Copy slopes
    # only if their meanings and ranges agree. T1 uses the original box.
    target = alt_order_knots.knots(source.locations)[0]
    levels = np.asarray(b02_color.position(target, target[-1])).clip(0., 1.)
    design = replace(candidate, locations=source.locations, saturation=tuple(levels))
    warm = []
    for unit, mode in zip(units, modes, strict=True):
        z = np.array(unit, dtype=float)
        if design.family == 1:
            z[alt_tone.SHADOW] = np.clip(.5 + 1.5 * (z[alt_tone.SHADOW] - .5), 0., 1.)
            z[alt_tone.FIT] = .5
        warm.append(np.where(design.mask(mode), z, design.origin))
    return design, warm


def place(candidate, rows, prior, units, workers, *, count=2048, steps=60):
    solve = partial(f9_place.joint, program=candidate, workers=workers, expanded=True, layout_module=b03_layout,
                    curvature_fn=partial(f9_place._curvature, backend=model),
                    loss_fn=partial(f9_place._loss, backend=model))
    initial = [candidate.transfer(r[1], A02_1000, tangent=True) for r in rows]
    warm, previous = warm_start(candidate, prior, units, [r[0] for r in rows])
    initials = ((REFERENCE, candidate, initial), (prior.key, warm, previous))
    return b02_screen.refine(rows, initials, solve, count=count, steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "calibration", "selection", "trials"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.index, len(model.candidates()))
    candidate = model.candidates()[args.index]
    selection = run.read(args.selection)
    rows = b01_place.training(args)
    chart = run.read(args.calibration)["chart"]
    key = "B02-T4-C5-early" if candidate.color in (5, 7) else "B02-T3-C6-early"
    i, = [i for i, row in enumerate(selection["next"]) if row["code"] == key]
    _, prior, _ = b02_model.entry(selection, i)
    units = []
    for path, mode, _ in args.input:
        trial = f9_search.read_trial(args.trials / str(i), Path(path).stem, mode, prior.fields(),
                                     f9_fit.BUDGET["screen"], chart)
        if trial["code"] != key:
            raise ValueError("Invalid B02 warm start")
        units.extend(trial["winners"][w]["unit"] for w in run.OBJECTIVES)
    result = place(candidate, rows, prior, units, workers)
    run.save(args.output_dir, dict(chart=chart, **result))


if __name__ == "__main__":
    main()
