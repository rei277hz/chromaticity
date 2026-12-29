"""B05 training-only selection, matched local refits and feasibility checks."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_search, b03_feasibility, b05_layout, b05_model as model, b05_screen


def rank(rows, expected):
    if len(rows) != len(expected) or {r["code"] for r in rows} != expected:
        raise ValueError("Incomplete B05 comparison")
    for row in rows:
        d = model.Design.read(row["design"])
        if (d.key != row["code"] or not np.isfinite(row["ratio"]) or row["ratio"] <= 0.
                or row["boundaries"] != b05_layout.boundaries(d, expanded=True)):
            raise ValueError("Invalid B05 placement")
    return sorted(rows, key=lambda r: (r["ratio"], r["code"]))


def shortlist(rows):
    """Always compare identical 1% and 5% standard ramps plus each model's best alternative."""
    expected = {model.code(*spec) for i in range(b05_screen.LANES) for spec in b05_screen.lane(i)}
    ranked = rank(rows, expected)
    required = {model.code(0, r, s) for r in b05_screen.RESPONSES for s in (1, 5)}
    for response in b05_screen.RESPONSES:
        required.add(next(row["code"] for row in ranked
                          if row["design"]["response"] == response and row["code"] not in required))
    return ranked, [row for row in ranked if row["code"] in required]


def summary(rows, selected):
    codes = {r["code"] for r in selected}
    lines = ["# B05 continuous training screen", "",
             "Ratios average 18 full training losses against their archived A02-1000 counterparts. "
             "Each fit used the same T9+C8 warm start and up to 30 steps on 1,024 samples per distribution. "
             "The gap columns give actual plot heights as percentages. The neutral band may collapse.",
             "", "| Rank | Design | Training ratio | Steps | Lower bend to neutral | Neutral band | Refine |",
             "|---:|---|---:|---:|---:|---:|---|"]
    for i, r in enumerate(rows, 1):
        v = r["design"]["saturation"]
        chosen = "Yes" if r["code"] in codes else ""
        lines.append(f'| {i} | {r["code"]} | {r["ratio"]:.8f} | {r["sample"]["iterations"]} | '
                     f'{v[2] - v[1]:.3%} | {v[-3] - v[2]:.3%} | {chosen} |')
    return "\n".join(lines) + "\n"


def starts_for(batch, mode, *, starts):
    if starts != model.BUDGET[0]:
        raise ValueError("Expected two B05 starts")
    return b02_search.starts_for(batch, mode, starts=8)[:2]


def select(placements, finalists):
    chart = finalists["chart"]
    if any(r["chart"] != chart for r in placements):
        raise ValueError("Mismatched B05 training charts")
    rows, selected = shortlist(finalists["screen"])
    expected = {r["code"] for r in selected}
    placed = rank(placements, expected)
    return dict(chart=chart, screen=rows, placements=placed,
                next=[dict(code=r["code"], design=r["design"]) for r in placed])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "selection", "geometry", "placements", "finalists", "trials"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.geometry:
        jobs = [run.read(args.geometry / f"{i}.json") for i in range(b05_screen.LANES)]
        chart, = {job["chart"] for job in jobs}
        rows, selected = shortlist([row for job in jobs for row in job["results"]])
        compact = [{k: v for k, v in row.items() if k != "units"} for row in rows]
        run.save(args.output_dir, dict(chart=chart, screen=compact, selected=selected))
        (args.output_dir / "screen.md").write_text(summary(rows, selected), encoding="utf-8")
    elif args.placements:
        placements = [run.read(args.placements / f"{i}.json") for i in range(model.LANES)]
        run.save(args.output_dir, select(placements, run.read(args.finalists)))
    elif args.trials:
        b03_feasibility.screen_trials(args, model, model.LANES)
    else:
        b02_search.refit(args, entry=model.entry, lanes=model.LANES, budget=model.BUDGET, make_jobs=starts_for)


if __name__ == "__main__":
    main()
