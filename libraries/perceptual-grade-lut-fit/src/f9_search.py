"""Training-only comparison and joint continuous placement of F9-044 variants."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, balance_model, f9_fit, f9_layout as layout, f9_model as model, f9_place, xyz


def read_trial(folder, grade, mode, fields, budget, digest):
    r = run.read(folder / (grade + ".json"))
    if (r["design"] != fields or r["grade"] != grade or r["mode"] != mode or r["chart"] != digest
            or (r["starts"], r["limit"]) != budget or set(r["winners"]) != set(run.OBJECTIVES)):
        raise ValueError(f"Mismatched trial in {folder} for {grade}")
    for k in run.OBJECTIVES:
        fit = r["winners"][k]
        starts = fit["starts"]
        if (sorted(s["start"] for s in starts) != list(range(budget[0]))
                or any(not 0 <= s["iterations"] <= budget[1] for s in starts)
                or not np.isfinite(fit["loss"]) or fit["loss"] <= 0.):
            raise ValueError(f"Invalid {grade} {k} starts")
    return r


def training(args):
    source = xyz.load_chart(args.chart)
    rows = []
    for path, mode, profile in args.input:
        grade = Path(path)
        r = read_trial(args.calibration, grade.stem, mode, balance_model.BASELINE.fields(),
                       f9_fit.BUDGET["short"], source.digest)
        data = run.inputs(source, grade, mode, Path(profile))[-1]
        for k in run.OBJECTIVES:
            fit = r["winners"][k]
            rows.append((mode, fit["unit"], data[k], fit["loss"]))
    if len(rows) != 18:
        raise ValueError("Placement needs both distributions for all nine grades")
    return rows


def start_rows(rows, units):
    return [(mode, unit, data, loss) for (mode, _, data, loss), unit in zip(rows, units, strict=True)]


def screen(args):
    chart = xyz.load_chart(args.chart)
    result = []
    for index, (name, d) in enumerate(f9_fit.experiments()):
        losses, hits = [], {}
        for path, mode, _ in args.input:
            grade = Path(path).stem
            trial = read_trial(args.trials / str(index), grade, mode, d.fields(), f9_fit.BUDGET["screen"],
                               chart.digest)
            for k in run.OBJECTIVES:
                outcome = trial["winners"][k]
                hits[grade + "/" + k] = model.hits(d, outcome["unit"], mode)
                losses.append(outcome["loss"])
        if index == 0:
            reference = np.array(losses)
        changes = 100. * (np.array(losses) / reference - 1.)
        result.append(dict(name=name, change=float(changes.mean()), worst=float(changes.max()),
                           design=d.fields(), changes=changes.tolist(), losses=losses, hits=hits))
    return result


def proposals(scores):
    """Preserve matched controls, also trying combined improvements across families."""
    by_design = {model.Design.read(r["design"]): r["change"] for r in scores}
    best = min((d for d in by_design if not d.ranges and d.shapes == model.SHAPES and d.floor == .1),
               key=by_design.get)
    shapes = list(model.SHAPES)
    for k in range(3):
        options = [d for d in by_design if d.shapes[k] != model.SHAPES[k] or d == model.BASELINE]
        shapes[k] = min(options, key=by_design.get).shapes[k]
    wider = [d.ranges[0] for d in sorted(by_design, key=by_design.get) if d.ranges and by_design[d] < 0.]
    # Run the full set of meaningful ties on one common family to isolate
    # their effect. Every Black formula gets its own untied placement too.
    options = []

    def add(d, name, *, continuous=False, fixed=False):
        d = layout.seed(d)
        item = dict(design=d.fields(), continuous=continuous, fixed=fixed)
        if not any(all(v[k] == value for k, value in item.items()) for v in options):
            options.append(dict(item, name=name))

    add(model.BASELINE, "Fixed landmarks", fixed=True)
    add(model.BASELINE, "Continuous shapes", continuous=True)
    for black in model.BLACKS:
        d = model.Design(black=black)
        add(d, black)
        floors = [x for x in by_design if x.black == black and not x.ranges and x.shapes == model.SHAPES]
        winner = min(floors, key=by_design.get)
        add(winner, f"{black} floor {winner.floor:g}")
    for ties in layout.TIES:
        if ties:
            add(replace(best, ties=ties), "Share " + " + ".join(ties))
    combined = replace(best, shapes=tuple(shapes))
    add(combined, "Joint arithmetic shapes")
    for tag in wider[:2]:
        add(replace(best, ranges=(tag,)), "Wider " + tag)
    if wider:
        add(replace(combined, ranges=tuple(wider[:2])), "Combined ranges and shapes")
        add(replace(combined, ranges=tuple(wider[:2]), ties=("midtones", "fade-tone", "highlights")),
            "Shared with combined ranges")
    # A no-join design must still get a tied comparison if the current
    # family's other optima land on q=0.
    add(model.Design(black="quadratic", ties=("midtones", "fade-tone")), "Quadratic shared midtones")
    return options


def placement(rows, spec, workers):
    original = model.Design.read(spec["design"])
    continuous, fixed = spec["continuous"], spec["fixed"]
    archive, errors = [], []

    def attempt(d, start, steps, index, expanded, phase):
        try:
            result, info = f9_place.joint(start, d, steps, continuous_shapes=continuous, fixed=fixed,
                                          expanded=expanded, workers=workers)
        except FloatingPointError as error:
            errors.append(dict(seed=index, phase=phase, expanded=expanded, reason=str(error)))
            return None
        units = info.pop("units")
        info.pop("scales", None)
        trial = dict(info, name=spec["name"], seed=index, phase=phase, expanded=expanded,
                     shapes=list(result.shapes), locations=list(result.locations))
        archive.append(trial)
        return dict(design=result.fields(), placement=trial, units=units)

    def fit(expanded, previous=None):
        def key(r):
            return r["placement"]["ratio"]

        seeds = []
        for i in range(1 if fixed else 8):
            d = layout.seed(original, i, expanded=expanded, continuous_shapes=continuous)
            start = start_rows(rows, [model.remap(z, model.BASELINE, d) for _, z, _, _ in rows])
            if previous is not None and i == 0:
                d = model.Design.read(previous["design"])
                start = start_rows(rows, previous["units"])
            trial = attempt(d, start, 1200 if fixed else 350, i, expanded, "seed")
            if trial is not None:
                seeds.append(trial)
        if not seeds:
            return None
        if fixed:
            return seeds[0]
        refined = []
        for trial in sorted(seeds, key=key)[:2]:
            d = model.Design.read(trial["design"])
            solved = attempt(d, start_rows(rows, trial["units"]), 1200,
                             trial["placement"]["seed"], expanded, "refine")
            if solved is not None:
                refined.append(solved)
        return min(refined, key=key) if refined else None

    best = fit(False)
    if best and best["placement"]["boundaries"] and not fixed:
        d = model.Design.read(best["design"])
        # Widen artificial limits only. Repeating a wholly hard-bound
        # solution in a box that changes unrelated limits cannot resolve it.
        hits = set(layout.boundaries(d, continuous_shapes=continuous, expanded=True))
        if set(best["placement"]["boundaries"]) - hits:
            best = fit(True, best)
    return dict(spec=spec, best=best, placements=archive, errors=errors)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "calibration", "trials", "selection", "output-dir"):
        p.add_argument("--" + name, type=Path, required=name in ("chart", "output-dir"))
    p.add_argument("--input", nargs=3, action="append", required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--lanes", type=int, default=1)
    return p


def main():
    args = arguments().parse_args()
    workers = run.pin(args.index, args.lanes)
    if args.trials:
        scores = screen(args)
        result = dict(screen=scores, next=proposals(scores))
    else:
        choices = run.read(args.selection)["next"]
        result = placement(training(args), choices[args.index], workers) if args.index < len(choices) else None
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
