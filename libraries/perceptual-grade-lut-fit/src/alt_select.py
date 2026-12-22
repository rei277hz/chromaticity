"""Select reduced Output layouts and combinations without reading any holdout loss."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_dataset, alt_model as model, chart_fit, control_toning_select as trials, optimizer, xyz


BAND = .03
FINALISTS = 9
REFERENCE = model.BASELINE
INITIAL = ("reference", *model.STAGES, *model.EXTENSIONS)
PRINT_ONLY = ("output", "output_controls", "reductions")
PHASES = (*INITIAL, "shared", "orders", "reductions", "families", "combined")


def diagnostic(d):
    return any(set(options).intersection(law.DIAGNOSTIC) for law, options in d.laws.values())


def cost(d):
    """Ordered arithmetic estimates from the catalog, not measured kernel timings."""
    lookups = 0 if "W" in d.order else 1 if "X" in d.order else 2
    return 2 * lookups + sum(law.OPTIONS[key][3] for law, options in d.laws.values() for key in options)


def simplicity(d):
    return (int(d.mask("aces").sum()), int(d.mask("xyz").sum()), cost(d))


def combine(designs, order=model.DEFAULT_ORDER):
    groups, constants = {}, {}
    for d in designs:
        for stage, keys in d.edits:
            groups.setdefault(stage, []).extend(keys)
        constants.update(d.constants)
    return model.Design.make(groups, constants, order)


def designs(phase, selection):
    if phase in INITIAL:
        return model.initial(phase)
    result = [model.Design.read(fields) for fields in selection["next"]]
    if len(set(result)) != len(result):
        raise ValueError(f"Duplicate {phase} design")
    return result


def applies(d, mode):
    return mode == "aces" or d.order != model.DEFAULT_ORDER or tuple(d.laws) != ("output",)


def batches(group, mode):
    return [[d] if applies(d, mode) else None for d in group]


def training(args):
    source = xyz.load_chart(args.chart)
    profiles = alt_dataset.profiles(args, source)
    history = {}
    for name, mode in args.target:
        weights, profile, _ = profiles[name]
        grade = args.grades / (name + ".exr")
        scene, target, mass = chart_fit.training_inputs(source, xyz.read_image(grade, source.size), weights, mode)
        # Each design competes with its own reset, including fixed Output
        # presets. Pad only the supported training rows for JIT reuse.
        padded = np.pad(scene, ((0, len(source.pixels) - len(scene)), (0, 0)))
        for phase, folder in args.round:
            if phase in PRINT_ONLY and mode == "xyz":
                continue
            group = designs(phase, args.selections.get(phase))
            records, _ = trials.read_trials(Path(folder), batches(group, mode), grade, source, profile, mode,
                                             starts=model.STARTS, fit=model.FULL_FIT)
            for index, d in enumerate(group):
                if d not in records:
                    continue
                starts = records[d]
                path = Path(folder) / f"{grade.stem}-{index}.json"
                reset = json.loads(path.read_text()).get("reset_loss")
                if reset is None:
                    _, coords = model.render(d.reset, padded, mode=mode, design=d)
                    reset = optimizer.replay_loss(np.asarray(coords)[:len(scene)] - target, mass)
                best = min(starts, key=lambda r: r["jax_loss"])
                loss = min(reset, best["jax_loss"])
                if not np.isfinite(loss) or loss <= 0. or name in history.setdefault(d, {}):
                    raise ValueError(f"Invalid or repeated training result for {d.key} / {name}")
                history[d][name] = {"loss": loss, "start": best["start"] if loss < reset else None,
                                    "reset_loss": reset}
    return history


def ranking(history):
    base = history[REFERENCE]
    ratios = {}
    for d, grades in history.items():
        # Compare display-only edits on display grades. In the final nine-grade
        # report the bypassed XYZ grades contribute exactly zero change.
        ratios[d] = float(np.mean([item["loss"] / base[name]["loss"] for name, item in grades.items()]))
    return ratios


def reductions(ratios):
    # The five square-root layouts were measured unconditionally. Also try
    # them on the strongest other fixed shoulder at the full channel budget.
    shoulders = [d for d in ratios if len(d.ids) == 1 and d.ids[0] in model.FIXED_SHOULDERS[1:]]
    parent = min(shoulders, key=lambda d: (ratios[d], d.key))
    return [model.Design.make({"output": (*parent.ids, key)}) for key in model.REDUCED]


def appearance_pairs(ratios):
    """Cross the strongest full and reduced radial laws and shoulders, in both orders."""
    def shortlist(factor):
        candidates = sorted((d for d in ratios if tuple(d.laws) == ("appearance",) and len(d.ids) == 1
                             and d.laws["appearance"][0].OPTIONS[d.key][0] == factor
                             and d.key not in ("sat-unified", "sat-none", "comp-off") and not diagnostic(d)),
                            key=lambda d: (ratios[d], d.key))
        full = simplicity(REFERENCE)[0]
        # Include at least one model from each control budget even when
        # the two strongest curve choices have the same number of sliders.
        picks = [next((d for d in candidates if (simplicity(d)[0] < full) == reduced), None)
                 for reduced in (False, True)]
        return [d.key for d in dict.fromkeys(picks + candidates) if d is not None][:3]

    result = [model.Design.make({"appearance": ["sat-none", "comp-off"]})]
    for saturation in [None, *shortlist("contrast")]:
        for shoulder in [None, *shortlist("shoulder")]:
            keys = [k for k in (saturation, shoulder) if k]
            if not keys:
                continue
            for sequence in ([], ["compression-first"]):
                edits = keys + sequence
                if len(edits) > 1 and model.compatible("appearance", edits):
                    result.append(model.Design.make({"appearance": edits}))
    return result


def families(ratios):
    # Stack compatible, independently improving changes in each stage.
    result = appearance_pairs(ratios)
    for stage in model.STAGES:
        candidates = sorted((d for d in ratios if not diagnostic(d) and stage in d.laws and ratios[d] < 1.),
                            key=lambda d: (ratios[d], d.key))
        chosen = []
        for d in candidates:
            options = tuple(sorted(k for entry in [*chosen, d] for k in entry.ids))
            if model.compatible(stage, options):
                chosen.append(d)
        if len(chosen) > 1:
            result.append(combine(chosen))
    # Separate where we read a gain from how we interpolate it. Use the
    # same training-selected curves for all four source/destination pairs.
    interpolation = [d for d in ratios if tuple(d.laws) == ("warp",) and len(d.ids) == 1
                     and d.ids[0].startswith(("exposure-", "hue-", "density-", "bell-"))
                     and not diagnostic(d)]
    stack = []
    for d in sorted(interpolation, key=lambda x: (ratios[x], x.key)):
        if ratios[d] < 1. and model.compatible("warp", tuple(sorted([*stack, *d.ids]))):
            stack.extend(d.ids)
    for lookup in ([], ["destination-density"], ["destination-exposure"], ["destination-both"]):
        if stack:
            result.append(model.Design.make({"warp": [*stack, *lookup]}))
    for pattern in ("exposure-", "density-", "bell-", "hue-"):
        group = [d for d in interpolation if d.ids[0].startswith(pattern)]
        if group:
            key = min(group, key=lambda d: (ratios[d], d.key)).key
            result.append(model.Design.make({"warp": [key, "destination-both"]}))
    for key in ("drop-midpoint-density", "drop-midpoint-hue"):
        result.append(model.Design.make({"warp": [key, "destination-both"]}))
    return result


def combined(ratios):
    best, simple = [], []
    for stage in model.STAGES:
        candidates = [REFERENCE, *(d for d in ratios if stage in d.laws and not diagnostic(d))]
        winner = min(candidates, key=lambda d: (ratios[d], d.key))
        best.append(winner)
        simple.append(min((d for d in candidates if ratios[d] <= (1. + BAND) * ratios[winner]),
                          key=lambda d: (simplicity(d), ratios[d], d.key)))
    # Drop one stage at a time to measure the dependence on its new controls.
    result = [combine(best), combine(simple),
              *(combine(best[:i] + best[i + 1:]) for i in range(len(best)))]
    # Cross the strongest intact, decoupled Exposure and fully split
    # pipelines with the best and simpler compatible control sets.
    for pattern in ("W", "X", "H"):
        ranked = sorted((d for d in ratios if pattern in d.order and not d.edits and d != REFERENCE),
                        key=lambda d: (ratios[d], d.order))
        for d in ranked[:2]:
            for group in (best, simple):
                compatible = [x for x in group if ("A" in d.order or "appearance" not in x.laws)
                              and ("W" in d.order or "warp" not in x.laws
                                   or all(k.startswith("drop-") for k in x.ids))]
                result.append(combine(compatible, d.order))
    return result


def propose(phase, history):
    ratios = ranking(history)
    candidates = {"reductions": reductions, "families": families, "combined": combined}[phase](ratios)
    fresh = [d for d in dict.fromkeys(candidates) if d not in history]
    return {"phase": phase, "training": {d.key: {"design": d.fields(), "grades": grades, "ratio": ratios[d]}
                                          for d, grades in history.items()},
            "next": [d.fields() for d in fresh]}


def finalists(report):
    """Freeze a range of trade-offs from the 256 study before opening the independent chart."""
    rows = [r for r in report["ranking"] if r["eligible"]]
    designs = {key: model.Design.make(v["groups"], v["constants"], v["order"])
               for key, v in report["designs"].items()}
    picks = [REFERENCE.key, report["best_eligible"], report["recommended"]]
    # Include an isolated reorder and both combined and original-order
    # controls so a new order's contribution remains measurable.
    for test in (lambda d: d.order != model.DEFAULT_ORDER and not d.edits,
                 lambda d: d.order != model.DEFAULT_ORDER and d.edits,
                 lambda d: d.order == model.DEFAULT_ORDER and len(d.edits) > 1,
                 lambda d: tuple(d.laws) == ("appearance",),
                 lambda d: "W" not in d.order,
                 lambda d: any(k.startswith("drop-") for k in d.ids),
                 lambda d: tuple(d.laws) == ("appearance",) and simplicity(d)[0] < simplicity(REFERENCE)[0]):
        candidate = next((r["design"] for r in rows if test(designs[r["design"]])), None)
        if candidate:
            picks.append(candidate)
    if rows:
        picks.append(min(rows, key=lambda r: (simplicity(designs[r["design"]]),
                                             r["mean_change_pct"]["holdout"]))["design"])
    picks.extend(r["design"] for r in rows)
    selected = list(dict.fromkeys(picks))[:FINALISTS]
    return {"phase": "refine", "next": [designs[key].fields() for key in selected]}


def main():
    import sys
    if sys.argv[1:2] == ["refine"]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("report", type=Path)
        parser.add_argument("--output-dir", type=Path, required=True)
        args = parser.parse_args(sys.argv[2:])
        with args.report.open() as stream:
            report = finalists(json.load(stream))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "selection.json").write_text(json.dumps(report, allow_nan=False) + "\n")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    trials.add_common(parser)
    parser.add_argument("--phase", required=True, choices=PHASES[-3:])
    parser.add_argument("--display-profiles", type=Path, required=True)
    parser.add_argument("--round", action="append", nargs=2, required=True)
    parser.add_argument("--selection", action="append", nargs=2, default=[])
    args = parser.parse_args()
    args.selections = {phase: json.loads(Path(path).read_text()) for phase, path in args.selection}
    report = propose(args.phase, training(args))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
