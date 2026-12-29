"""Training-only selection, matched local refits, and freezing for B04."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b02_search, b03_feasibility, b03_model, b04_model as model
from . import b04_layout, b04_screen


def rank(rows, expected):
    if len(rows) != len(expected) or {r["code"] for r in rows} != expected:
        raise ValueError("Incomplete B04 comparison")
    for r in rows:
        d = model.Design.read(r["design"])
        if (d.key != r["code"] or not np.isfinite(r["ratio"]) or r["ratio"] <= 0.
                or r["boundaries"] != b04_layout.boundaries(d, expanded=True)):
            raise ValueError("Invalid B04 placement")
    return sorted(rows, key=lambda r: (r["ratio"], r["code"]))


def parents(rows):
    """Take four different geometries and reserve integrated Tone and fixed/centered variants."""
    ranked = rank(rows, {model.code(t, g, 0) for t in model.FAMILIES for g in range(10)})
    chosen = {}

    def add(predicate):
        if not any(predicate(r["design"]) for r in chosen.values()):
            item = next(r for r in ranked if predicate(r["design"]) and r["design"]["geometry"] not in chosen)
            chosen[item["design"]["geometry"]] = item

    add(lambda d: True)
    add(lambda d: d["geometry"] in (5, 6, 7))
    add(lambda d: d["family"] in (13, 14))
    for r in ranked:
        if len(chosen) == 4:
            break
        chosen.setdefault(r["design"]["geometry"], r)
    return sorted(chosen.values(), key=lambda r: (r["ratio"], r["code"]))


def shortlist(geometries, responses):
    layouts = [p["design"] for p in parents(geometries)]
    expected = {model.code(d["family"], d["geometry"], i) for d in layouts for i in range(1, 7)}
    ranked = rank(geometries + responses, expected | {r["code"] for r in geometries})
    required = {next(r["code"] for r in ranked if r["design"][key] in group)
                for key, group in (("response", (1, 2)), ("geometry", (5, 6, 7)))}
    for row in ranked:
        if len(required) == 6:
            break
        required.add(row["code"])
    return ranked, [r for r in ranked if r["code"] in required]


def compact(rows):
    return [{k: v for k, v in row.items() if k != "units"} for row in rows]


def summary(rows, selected):
    codes = {r["code"] for r in selected}
    lines = ["# B04 continuous training screen", "",
             "Lower error is better. Each ratio averages 18 full training losses divided by their archived "
             "A02-1000 counterparts. All designs started from the T9+C8 controls and received up to 30 steps "
             "on 1,024 samples per distribution. The last column marks the six selected for full-data refinement.",
             "", "| Rank | Design | Training ratio | Steps | Refine |", "|---:|---|---:|---:|---|"]
    for i, r in enumerate(rows, 1):
        chosen = "Yes" if r["code"] in codes else ""
        lines.append(f'| {i} | {r["code"]} | {r["ratio"]:.8f} | {r["sample"]["iterations"]} | {chosen} |')
    return "\n".join(lines) + "\n"


def starts_for(batch, mode, *, starts):
    if starts != model.BUDGET[0]:
        raise ValueError("Expected two B04 starts")
    return b02_search.starts_for(batch, mode, starts=8)[:2]


def select(placements, finalists, prior):
    refs = []
    for key in model.REFERENCES:
        i, = [i for i, row in enumerate(prior["next"]) if row["code"] == key]
        code, design, _ = b03_model.entry(prior, i)
        refs.append(dict(code=code, design=design.fields()))
    if prior["chart"] != finalists["chart"] or any(r["chart"] != prior["chart"] for r in placements):
        raise ValueError("Mismatched B04 training charts")
    placed = rank(placements, {r["code"] for r in finalists["selected"]})
    return dict(chart=prior["chart"], screen=finalists["screen"], placements=placed,
                next=refs + [dict(code=r["code"], design=r["design"]) for r in placed])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "selection", "geometry", "responses", "placements", "finalists", "trials"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.geometry:
        charts = set()

        def load(path):
            jobs = [run.read(path / f"{i}.json") for i in range(b04_screen.LANES)]
            charts.update(job["chart"] for job in jobs)
            return [r for job in jobs for r in job["results"]]

        geometries = load(args.geometry)
        if args.responses:
            rows, selected = shortlist(geometries, load(args.responses))
            chart, = charts
            run.save(args.output_dir, dict(chart=chart, screen=compact(rows), selected=selected))
            (args.output_dir / "screen.md").write_text(summary(rows, selected), encoding="utf-8")
        else:
            chart, = charts
            run.save(args.output_dir, dict(chart=chart, selected=compact(parents(geometries))))
    elif args.placements:
        placements = [run.read(args.placements / f"{i}.json") for i in range(6)]
        run.save(args.output_dir, select(placements, run.read(args.finalists), run.read(args.selection)))
    else:
        lanes = 10 if args.index < 10 else 2
        if args.trials:
            b03_feasibility.screen_trials(args, model, lanes)
        else:
            b02_search.refit(args, entry=model.entry, lanes=lanes, budget=model.BUDGET, make_jobs=starts_for)


if __name__ == "__main__":
    main()
