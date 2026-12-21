"""Compare fixed and free transitions, common anchor layouts and local Tone edits."""
from dataclasses import replace
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_landmarks as model, control_landmark_replay as replay, control_landmark_select as select
from . import control_scores as scores, control_toning_replay as shared, control_toning_report as report
from . import control_landmark_html as html


def practical(d):
    return d.free and not d.probe and d.count("xyz") <= 62 and d.count("aces") <= 69


def describe(d, phase):
    x, z = (k[1:] for k in d.knots)
    levels = ["Shadows", "Midtones", "White", "Highlights"]
    if d.extra_toning is not None:
        levels.insert(1, "Low midtones")
    return {**d.fields(), "phase": phase, "label": html.label(d), "family": "linear",
            "levels": levels, "select_m": False,
            "level_j": z.tolist(), "level_nits": model.parent.nits(z).tolist(),
            "nominal_tone_nits": model.parent.nits(x).tolist(),
            "controls": list(d.names()), "reset": d.reset.tolist(), "active_count": int(d.mask("aces").sum()),
            "tint_basis": replay.basis(shared.RAMP_J, d).T.tolist()}


def _pairs(designs):
    base = model.BASELINE
    if model.FIXED.key in designs:
        yield "Free Shadow Slope Transition", [(model.FIXED, base)]
    for d in designs.values():
        if d.layout != "original" and not (d.intervals or d.probe or d.omit):
            yield html.label(d), [(base, d)]
        if d.probe:
            yield html.label(d), [(replace(d, probe=False), d)]
    rounded = [(replace(d, rounded=False), d) for d in designs.values()
               if d.rounded and not (d.intervals or d.probe or d.omit) and replace(d, rounded=False).key in designs]
    if rounded:
        yield "Round to half stops", rounded
    for i, label in enumerate(html.BENDS):
        pairs = []
        for d in designs.values():
            if i in d.intervals and not d.omit:
                reference = replace(d, intervals=tuple(j for j in d.intervals if j != i))
                pairs.append((reference, d))
        if pairs:
            yield "Add " + label, pairs


def _sweeps(layouts, *, include_bends=True):
    moves = []
    for d in layouts:
        edits = [(model.FIT, "Remap Fit"), (model.SHADOW, "Shadow Contrast")]
        if include_bends:
            edits.extend(enumerate(html.BENDS, start=model.RISES.start))
        for index, label in edits:
            design = replace(d, intervals=(index - model.RISES.start,)) if index >= model.RISES.start else d
            steps = np.arange(-2., 4.1 if index == model.FIT else 2.1, .25)
            views = []
            for mid, peak in ((d.reset[10], d.reset[11]), (65., 2500.)):
                theta = design.reset.copy()
                if d.extra_tone is not None:
                    a, b, c = np.log(theta[list(d.sources)])
                    theta[model.MIDDLE] = np.exp(a + (b - a) * (np.log(mid) - a) / (c - a))
                theta[[10, 11]] = mid, peak
                samples = []
                for step in steps:
                    theta[index] = step
                    y, dy = shared._curve_jit(shared.RAMP_J, theta, design, mapping=model.curve)
                    samples.append([y.tolist(), dy.tolist()])
                views.append(samples)
            moves.append({"label": f"{html.label(d)} · {label}", "steps": steps.tolist(), "views": views})
    return moves


def _removals(data, designs):
    effects = []
    for name in data["selection"]["rounds"]["ablation"]:
        parent = designs[name]
        variants = [(parent.names()[i], replace(parent, omit=(i,))) for i in (model.SHADOW, model.FIT)]
        for i in parent.intervals:
            subset = tuple(j for j in parent.intervals if i != j)
            variants.append((html.BENDS[i], replace(parent, intervals=subset)))
        for control, variant in variants:
            entry = {"parent": name, "control": control, "reduced": variant.key}
            for part in scores.PARTS:
                changes = {}
                for grade, target in data["targets"].items():
                    fits = target["designs"]
                    changes[grade] = scores.change(fits[name]["winner"][part]["loss"],
                                                  fits[variant.key]["winner"][part]["loss"])
                entry[part] = {"grades": changes, "mean": float(np.mean(list(changes.values())))}
            effects.append(entry)
    return effects


def _reference_check(data):
    # The fixed fit is also feasible with a free transition. The three free
    # starts can miss it, so report a second comparison without changing the
    # matched-start ranking or selecting the reference on holdout.
    references = {}
    for name, target in data["targets"].items():
        fits = target["designs"]
        references[name] = min((model.BASELINE.key, model.FIXED.key),
                               key=lambda key: fits[key]["winner"]["fit"]["loss"])
    data["reference_by_grade"] = references
    for row in data["ranking"]:
        changes = {}
        for name, target in data["targets"].items():
            fits = target["designs"]
            changes[name] = scores.change(fits[references[name]]["winner"]["holdout"]["loss"],
                                          fits[row["design"]]["winner"]["holdout"]["loss"])
        row["reference_holdout_pct"] = {"grades": changes, "mean": float(np.mean(list(changes.values())))}


def summarize(data, designs):
    report.metrics(data, designs, study="landmarks", model=model, practical=practical, count=model.Design.count,
                   factors=scores.compare_pairs(data["targets"], _pairs(designs)))
    _reference_check(data)
    data["removals"] = _removals(data, designs)
    data["tone_moves"] = _sweeps([designs[key] for key in data["selection"]["rounds"]["bends"]])
    return transition_metrics(data, designs)


def transition_metrics(data, designs, *, upper=model.UPPER_J):
    data["search"]["transition"] = {"minimum": 1., "maximum": upper, "reset": model.RESET_J,
                                    "scale": "log", "temporary": True}
    data["search"]["fixed"].update(toning="after Black Level", black_level_fade_j=model.PAIR[1])
    data["moves"] = []
    for row in data["ranking"]:
        d = designs[row["design"]]
        row["fit_variables"] = {mode: int(d.mask(mode).sum()) for mode in ("xyz", "aces")}
        transitions = {}
        for name, target in data["targets"].items():
            w = target["designs"][d.key]["winner"]
            j = w["settings"]["shadow_slope_transition"]
            frozen = next(p for p in w["transition"] if p["j"] == model.RESET_J)
            transitions[name] = {"j": j, "slope": w["settings"]["compression_slope"],
                                 "frozen_60_pct": scores.change(w["holdout"]["loss"], frozen["holdout"]),
                                 "starts": [t["settings"][model.TRANSITION] for t in target["designs"][d.key]["starts"]]}
        row["transition"] = transitions
    return data


if __name__ == "__main__":
    report.main(phases=select.PHASES, read_design=model.Design.read, read_batches=select.batches,
                describe=describe, summarize=summarize, explore=html.explore)
