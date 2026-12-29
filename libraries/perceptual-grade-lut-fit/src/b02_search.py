"""Select a diverse B02 shortlist on training only, then refit each frozen layout."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_fit, b01_loss, b01_model, b02_model as model
from . import control_model, control_toning_search, f9_fit, f9_layout, full_search, warp_fit, xyz
from .a02_highlights import A02_1000, CODE as REFERENCE


FINALISTS = 16
BUDGET = f9_fit.BUDGET["screen"]
_AUXILIARY = {
    "midtone_contrast": 0, "lower_bend": 0, "white_contrast": 1, "upper_bend": 1,
    "contrast_color": 2, "brightness_color": 2, "color_balance": 2,
    "shadow_color": 2, "midtone_color": 3, "highlight_color": 4,
}


def shortlist(placements):
    """Pick matched order pairs for C1–6 and a C0 ablation, preserving every Tone family."""
    ranked = sorted(placements, key=lambda p: (p["ratio"], p["code"]))
    by_code = {row["code"]: row for row in ranked}
    if len(ranked) != len(by_code) or set(by_code) != {d.key for d in model.candidates()}:
        raise ValueError("Expected each of the 98 B02 placements once")
    families = {}
    options = {}
    for row in ranked:
        d = model.Design.read(row["design"])
        if (d.key != row["code"] or not np.isfinite(row["ratio"]) or row["ratio"] <= 0.
                or row["boundaries"] != f9_layout.boundaries(d, expanded=True)):
            raise ValueError("Invalid B02 training placement")
        families[d.key] = d.family
        options.setdefault((d.color, d.family), []).append(d.key)

    def cost(codes):
        return sum(by_code[c]["ratio"] for c in codes), codes

    # Dynamic programming across color laws. For a given set of covered
    # families, store the cheapest paired selection so far. Keep the overall
    # training leader even when its partner is considerably weaker.
    leader = ranked[0]
    states = {frozenset(): ()}
    for color in range(7):
        updated = {}
        for (law, family), pair in options.items():
            if law != color or (color == leader["design"]["color"] and leader["code"] not in pair):
                continue
            for covered, previous in states.items():
                mask = covered | {family}
                new = previous + tuple(pair)
                if mask not in updated or cost(new) < cost(updated[mask]):
                    updated[mask] = new
        states = updated

    def complete(covered, selected):
        for t in sorted(set(range(1, 9)) - covered):
            selected += (next(code for code in by_code if families[code] == t),)
        extra = [code for code in by_code if code not in selected]
        return selected + tuple(extra[:FINALISTS - len(selected)])

    choices = [complete(covered, codes) for covered, codes in states.items()
               if 8 - len(covered) <= FINALISTS - len(codes)]
    winning = set(min(choices, key=cost))
    return [row for row in ranked if row["code"] in winning]


def select(placements, selection):
    chosen = shortlist(placements)
    digest, = {p["chart"] for p in placements}
    code, b01 = b01_fit.design_for(selection)
    refs = [dict(code=REFERENCE, design=A02_1000.fields()), dict(code=code, design=b01.fields())]
    return dict(chart=digest, placements=sorted(placements, key=lambda p: (p["ratio"], p["code"])),
                next=refs + [dict(code=r["code"], design=r["design"]) for r in chosen])


def starts_for(batch, mode, *, starts):
    """Keep the shared Sobol sequence and draw independent new dimensions."""
    jobs = control_toning_search.tasks(batch, mode, starts=starts)
    design, = batch
    if not isinstance(design, model.Design):
        return jobs
    # Always draw the same physical control from the same Sobol dimension.
    # In particular, omitting a Tone slope must not change any color start.
    names = design.names()
    additional = [i for i in model.numbers(design) if names[i] in _AUXILIARY]
    columns = [_AUXILIARY[names[i]] for i in additional]
    draws = control_model.balanced_samples(5, full_search.SEED + 102, starts)
    draws[control_model.local_rows(starts)] = .5 + .12 * (draws[control_model.local_rows(starts)] - .5)
    draws[:2 if mode == "aces" else 1] = .5
    for _, i, z in jobs:
        z[additional] = draws[i, columns]
    return jobs


def refit(args, *, entry=model.entry, lanes=18, budget=BUDGET, make_jobs=starts_for):
    workers = run.pin(args.index, lanes)
    selection = run.read(args.selection)
    code, d, module = entry(selection, args.index)
    source = xyz.load_chart(args.chart)
    if source.digest != selection["chart"] or source.size != 256 or len(args.input) != 9:
        raise ValueError("Refit requires all nine matched training grades")
    starts, limit = budget
    for mode, count in (("xyz", 2), ("aces", 7)):
        data = {}
        for path, kind, profile in args.input:
            if mode == kind:
                grade = Path(path)
                train = run.inputs(source, grade, mode, Path(profile))[-1]
                for key in run.OBJECTIVES:
                    data[grade.stem, key] = train[key]
        if len(data) != 2 * count:
            raise ValueError("Missing or duplicate training grades")
        wins = warp_fit.fit(d, data, mode, workers, starts, limit, model=module.backend(d),
                             kernels=b01_loss if module is b01_model else None, keep_starts=True,
                             make_jobs=make_jobs)
        for grade in sorted({name for name, _ in data}):
            record = dict(grade=grade, mode=mode, design=d.fields(), code=code, chart=source.digest,
                          starts=starts, limit=limit, winners={w: wins[grade, w] for w in run.OBJECTIVES})
            run.save(args.output_dir, record, grade + ".json")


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
        refit(args)


if __name__ == "__main__":
    main()
