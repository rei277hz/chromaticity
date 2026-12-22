"""Learn common placements on training colors and replay each fitted Warp on the full chart."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_place as placement, alt_order_report as paired, alt_order_run as run
from . import warp_checks, warp_model as model, xyz


def region_stats(source, error, keep, mass):
    """Additive contributions to a matched validation MSE, including empty regions."""
    n = len(source.regions)
    region = source.region[keep]
    weights = mass[keep] / mass[keep].sum()
    squared = np.sum(error[keep]**2, axis=1)
    counts = np.bincount(region, minlength=n)
    totals = np.bincount(region, weights, minlength=n)
    losses = np.bincount(region, weights * squared, minlength=n)
    return {name: {"pixels": int(counts[i]), "mass": float(totals[i]), "contribution": float(losses[i])}
            for i, name in enumerate(source.regions)}


def score(args):
    refined = args.validation is not None
    source = xyz.load_chart(args.chart)
    selection = run.read(args.selection) if args.selection else None
    initial = (model.Design.read(selection["next"][args.batch]) if selection
               else model.Design(model.CONTROLS[args.batch]))
    rows, entries = paired.prepare(args, source, initial)
    for trial, *_ in entries.values():
        if (trial["chart"] != source.digest or (trial["starts"], trial["limit"]) !=
                ((32, 750) if refined else (8, 250))):
            raise ValueError("Wrong chart or fit budget in replay")
    if refined or initial.index == 0:
        # Anchor all comparisons to the published parents, with equal fit
        # budgets. Each finalist must keep its selected design constants.
        design, units = initial, [r[1] for r in rows]
        info = (selection["placement"][design.key] if refined else
                {"locations": list(design.locations), "ratios": [1.] * len(rows), "fixed": True})
    else:
        info = placement.place(initial.order, rows, design=initial, backend=model, pivot=initial.f9)
        units = info.pop("units")
        design = replace(initial, locations=tuple(info["locations"]))
    if info["locations"] != list(design.locations):
        raise ValueError("Landmark drift during replay")
    return paired.replay(args, source, design, info, units, entries, backend=model,
                         screens=warp_checks.screen, physical=model.physical, curves=warp_checks.curves,
                         region_stats=region_stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "trials", "output-dir", "selection", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=key in ("chart", "trials", "output-dir"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    run.pin(args.batch, 27 if args.validation else 67)
    run.save(args.output_dir, score(args))


if __name__ == "__main__":
    main()
