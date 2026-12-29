"""Training-only selection and independent B07 finalist fits."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_search, b03_feasibility, b06_search
from . import b07_adaptive, b07_model as model, b07_screen


def validate(row, chart, steps):
    design = model.Design.read(row["design"])
    info = row["sample"] if steps == 30 else row
    if (row["chart"] != chart or design.key != row["code"]
            or row["boundaries"] != model.boundaries(design, expanded=True)
            or not 0 < row["ratio"] < np.inf or not 0 <= info["iterations"] <= steps
            or len(row["ratios"]) != 18 or not np.isclose(np.mean(row["ratios"]), row["ratio"])):
        raise ValueError("Invalid B07 placement")
    if steps == 30 and model.Design.read(row["initial"]).key != design.key:
        raise ValueError("Incorrect B07 screen seed")


def tradeoff(row):
    limits = row["limits"]
    s = limits["shadow"]
    return (row["ratio"] + .002 * limits["pressure"] + .005 * s["exact"] + .002 * s["near"]
            + .1 * max(0., s["overlap"] - .9, s["mutual"] - .9), row["code"])


def shortlist(rows, proposals=None):
    chart, = {r["chart"] for r in rows}
    expected = proposals["designs"] if proposals else [
        d.fields() for d in b07_screen.initial(model.Design.read(rows[0]["initial"]))]
    if (len(rows) != (24 if proposals else 40) or len({r["code"] for r in rows}) != len(rows)
            or [r["initial"] for r in rows] != expected or proposals and chart != proposals["chart"]):
        raise ValueError("Mismatched B07 screen portfolio")
    for row in rows:
        validate(row, chart, 30)
    selected = {} if proposals else {r["code"]: r for r in rows[:2]}
    pool = rows if proposals else rows[2:]
    # Reject weak splits for family reservations. This is a screening proxy:
    # final eligibility uses the archived full-fit reference, not this sample.
    floor = proposals["floor"] if proposals else .25 * rows[0]["limits"]["shadow"]["strength"]
    strong = [r for r in pool if r["limits"]["shadow"]["strength"] >= floor]
    count = len(selected) + 8

    def reserve(choices, key=tradeoff):
        if choices and len(selected) < count:
            row = min(choices, key=key)
            selected[row["code"]] = row

    for family in sorted({r["design"]["shadow_id"] for r in strong}):
        reserve([r for r in strong if r["design"]["shadow_id"] == family])
    reserve(strong, lambda r: (r["limits"]["shadow"]["overlap"], tradeoff(r)))
    # Keep the best-performing smooth and rational single-slider alternatives.
    for smooth in (False, True):
        reserve([r for r in strong if r["design"]["smooth"] == smooth
                 and r["design"]["shadow_id"] not in model.PAIRS], lambda r: r["ratio"])
    for r in sorted(pool, key=lambda r: (r not in strong, tradeoff(r))):
        reserve([r])
    return dict(chart=chart, screen=[{k: v for k, v in r.items() if k != "units"} for r in rows],
                selected=list(selected.values()))


def selection(finalists, placements):
    if [p["code"] for p in placements] != [r["code"] for r in finalists["selected"]]:
        raise ValueError("Incorrect B07 finalists")
    for row in placements:
        validate(row, finalists["chart"], 40)
    return dict(chart=finalists["chart"], screen=finalists["screen"], placements=placements,
                next=[dict(code=p["code"], design=p["design"]) for p in placements])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "selection", "screens", "placements", "finalists", "trials", "proposals"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--index", type=int)
    parser.add_argument("--lanes", type=int)
    parser.add_argument("--trigger", type=Path)
    args = parser.parse_args()
    if args.trigger:
        if run.read(args.trigger) is not True:
            raise ValueError("A B07 winner already exists")
        run.save(args.output_dir, b07_adaptive.proposals(run.read(args.selection)))
    elif args.screens:
        rows = [run.read(args.screens / f"{i}.json") for i in range(24 if args.proposals else 40)]
        if any(len(row["units"]) != 18 for row in rows):
            raise ValueError("Expected all 18 B07 screen settings")
        run.save(args.output_dir, shortlist(rows, run.read(args.proposals) if args.proposals else None))
    elif args.placements:
        rows = [run.read(args.placements / f"{i}.json") for i in range(args.lanes)]
        run.save(args.output_dir, selection(run.read(args.finalists), rows))
    elif args.trials:
        b03_feasibility.screen_trials(args, model, args.lanes)
    else:
        b02_search.refit(args, entry=model.entry, lanes=args.lanes, budget=model.BUDGET,
                         make_jobs=b06_search.starts_for)


if __name__ == "__main__":
    main()
