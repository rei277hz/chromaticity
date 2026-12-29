"""Select B08 geometries on training data and refit against a matched S3 reference."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_search, b03_feasibility, b06_search
from . import b08_model as model, b08_layout, b08_screen as screen


def validate(row, chart, steps):
    design = model.Design.read(row["design"])
    domain = b08_layout.Domain(design)
    info = row["sample"] if steps == 30 else row
    if (row["chart"] != chart or design.key != row["code"]
            or row["boundaries"] != b08_layout.boundaries(design, expanded=True)
            or not domain.valid(domain.base)
            or not 0 < row["ratio"] < np.inf or not 0 <= info["iterations"] <= steps
            or len(row["ratios"]) != 18 or not np.isclose(np.mean(row["ratios"]), row["ratio"])):
        raise ValueError("Invalid B08 placement")


def tradeoff(row):
    p = row["proxy"]
    return (row["ratio"] + .004 * p["exact"] + .002 * p["near"] + .003 * max(0., p["curvature"] - 20.)
            + .01 * max(0., 2. - p["headroom"]) + .01 * len(row["boundaries"]), row["code"])


def shortlist(rows, prior):
    chart, = {r["chart"] for r in rows}
    expected = list(screen.initial(prior))
    if (len(rows) != screen.COUNT or len({r["code"] for r in rows}) != len(rows)
            or [r["initial"] for r in rows] != [d.fields() for d in expected]):
        raise ValueError("Mismatched B08 training portfolio")
    for row, d in zip(rows, expected, strict=True):
        validate(row, chart, 30)
        if row["code"] != d.key:
            raise ValueError("Mismatched B08 start")
    # Reserve independent comparisons for each endpoint, both laws on each side,
    # extra shadow headroom, moving crossover, and an unconstrained shadow width.
    selected = {}
    for end in ("peak", "plateau"):
        pool = [r for r in rows if r["design"]["ending"] == end]

        def reserve(predicate):
            choices = [r for r in pool if r["code"] not in selected and predicate(r["design"])]
            best = min(choices, key=tradeoff)
            selected[best["code"]] = best

        reserve(lambda d: d["crossover"])
        reserve(lambda d: not d["crossover"] and not d["full_span"])
        reserve(lambda d: not d["crossover"] and d["room"] > 3.)
        reserve(lambda d: not d["crossover"] and d["centered"])
        reserve(lambda d: not d["crossover"] and d["beta"] != 4.)
        reserve(lambda d: not d["crossover"] and d["full_span"] and d["odds"][0] != d["odds"][1])
    return dict(chart=chart, reference=prior.fields(), selected=list(selected.values()),
                screen=[{k: v for k, v in r.items() if k != "units"} for r in rows])


def selection(finalists, placements):
    if [r["code"] for r in placements] != [r["code"] for r in finalists["selected"]]:
        raise ValueError("Incorrect B08 refinements")
    for row in placements:
        validate(row, finalists["chart"], 40)
    ref = model.Design.read(finalists["reference"])
    return dict(chart=finalists["chart"], screen=finalists["screen"], placements=placements,
                next=[dict(code=ref.key, design=ref.fields()),
                      *(dict(code=r["code"], design=r["design"]) for r in placements)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "archive", "selection", "screens", "placements", "finalists", "trials"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--index", type=int)
    parser.add_argument("--lanes", type=int)
    parser.add_argument("--starts", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    budget = model.budget(args.starts)
    if args.screens:
        rows = [run.read(args.screens / f"{i}.json") for i in range(screen.COUNT)]
        if any(len(row["units"]) != 18 for row in rows):
            raise ValueError("Expected 18 settings per screen")
        prior = screen.reference(run.read(args.archive), rows[0]["chart"])
        run.save(args.output_dir, shortlist(rows, prior))
    elif args.placements:
        rows = [run.read(args.placements / f"{i}.json") for i in range(screen.FINALISTS)]
        run.save(args.output_dir, selection(run.read(args.finalists), rows))
    elif args.trials:
        b03_feasibility.screen_trials(args, model, args.lanes, budget=budget)
    else:
        b02_search.refit(args, entry=model.entry, lanes=args.lanes, budget=budget,
                         make_jobs=b06_search.starts_for)


if __name__ == "__main__":
    main()
