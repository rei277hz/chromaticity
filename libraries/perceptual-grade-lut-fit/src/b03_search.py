"""Freeze all continuous B03 layouts before short per-grade optimization."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_model, b02_search, b03_layout, b03_model as model


def select(placements, prior):
    """Do not filter candidates by training rank. All 24 proceed to the same budget."""
    if (len(placements) != len(model.candidates())
            or {r["code"] for r in placements} != {d.key for d in model.candidates()}):
        raise ValueError("Expected exactly one placement for every B03 candidate")
    for row in placements:
        d = model.Design.read(row["design"])
        if (d.key != row["code"] or row["chart"] != prior["chart"] or not np.isfinite(row["ratio"])
                or row["ratio"] <= 0. or row["boundaries"] != b03_layout.boundaries(d)):
            raise ValueError("Invalid B03 placement")
    ranked = sorted(placements, key=lambda r: (r["ratio"], r["code"]))
    refs = []
    for key in model.REFERENCES:
        index, = [i for i, p in enumerate(prior["next"]) if p["code"] == key]
        code, design, _ = b02_model.entry(prior, index)
        refs.append(dict(code=code, design=design.fields()))
    return dict(chart=prior["chart"], placements=ranked,
                next=refs + [dict(code=r["code"], design=r["design"]) for r in ranked])


def starts_for(batch, mode, *, starts):
    """Take one balanced half of the eight B02 draws for every backend."""
    if starts != model.BUDGET[0]:
        raise ValueError("Expected four B03 starts")
    jobs = b02_search.starts_for(batch, mode, starts=8)
    return [(jobs[i][0], j, jobs[i][2]) for j, i in enumerate((0, 1, 4, 5))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "selection", "placements"):
        parser.add_argument("--" + key, type=Path, required=key in ("selection", "output-dir"))
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.placements:
        rows = [run.read(args.placements / f"{i}.json") for i in range(len(model.candidates()))]
        run.save(args.output_dir, select(rows, run.read(args.selection)))
    else:
        b02_search.refit(args, entry=model.entry, lanes=model.LANES, budget=model.BUDGET, make_jobs=starts_for)


if __name__ == "__main__":
    main()
