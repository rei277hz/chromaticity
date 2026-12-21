"""Rank the rounded rational Warp fits against the same-budget 60 J_A reference."""
from collections import Counter
from itertools import combinations
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_curvature as curvature, control_landmark_report as landmarks, control_model
from . import control_protection as original, control_protection_report as previous, control_protection_select as placement
from . import control_refinement as study, control_refinement_html as html, control_refinement_select as select
from . import control_scores as scores, control_toning as toning, control_toning_report as report, control_toning_select as trials


def describe(d, phase):
    row = previous.describe(d, phase)
    name = "Reference" if d == study.BASELINE else "Refined"
    row["label"] = f"{name} · {d.transition:g} J_A"
    return row


def positions(d):
    levels = {"shadow_slope_transition": d.transition, "warp_curve": d.curve}
    for name, values in (("tone", d.tone), ("toning", d.toning)):
        nits = toning.nits(values)
        levels.update({name + "_j": list(values), name + "_nits": nits.tolist(),
                       name + "_ev": np.log2(nits / 203.).tolist()})
    return levels


def pairs(designs):
    for a, b in combinations(designs.values(), 2):
        if a.transition == b.transition:
            yield "Move anchors at 60 J_A", [(a, b)]
        elif a.tone == b.tone and a.toning == b.toning:
            yield f"Transition from {a.transition:g} to {b.transition:g} J_A", [(a, b)]


def choose(ranking):
    valid = [r for r in ranking if not r["folds"] and not r["warp_failures"]]
    if not valid:
        raise ValueError("No layout passed the Warp and Toning screens")
    best = min(valid, key=lambda r: r["mean_change_pct"]["holdout"])
    limit = 1.01 * (100. + best["mean_change_pct"]["holdout"])
    for r in ranking:
        r["in_band"] = r in valid and 100. + r["mean_change_pct"]["holdout"] <= limit
    return {"best": ranking[0]["design"], "recommended": best["design"]}


def fit_summary(targets, designs, experiment, selector, *, transitions=None):
    starts, winners = [], []
    for target in targets.values():
        for key, d in designs.items():
            result = target["designs"][key]
            winner = result["winner"]
            if (winner["settings"]["shadow_slope_transition"] != d.transition or
                    (transitions is not None and tuple(t["j"] for t in winner["transition"]) != transitions)):
                raise ValueError(f"Unexpected transition for {key}")
            winners.append(winner)
            for record in result["starts"]:
                trials.check_fit(record, experiment.FULL_FIT)
                starts.append(record)
    return dict(
        **experiment.FULL_FIT, curvature_samples=curvature.SAMPLES, refresh=curvature.REFRESH,
        previous_rows=list(range(original.STARTS)),
        local_rows=np.flatnonzero(control_model.local_rows(experiment.STARTS)).tolist(),
        placement_seeds=selector.SEEDS, placement_steps=selector.PLACEMENT_STEPS,
        termination=dict(Counter(s["termination"] for s in starts)),
        winner_termination=dict(Counter(w["termination"] for w in winners)),
        nonfinite_trials=sum(s["nonfinite_trials"] for s in starts),
    )


def diagnostics(targets, ranking, count):
    for row in ranking:
        key = row["design"]
        row["warp_failures"] = [name for name, target in targets.items()
                                if not target["designs"][key]["winner"]["warp_screen"]["passed"]]
        row["start_comparison"] = previous.sensitivity(
            targets, key, count=count, subset=range(original.STARTS), prefix="previous")


def summarize(data, designs):
    selection = data["selection"]
    records = [seed for row in selection["studies"] for seed in row["seeds"]]
    if selection != select.select(selection["training"], records):
        raise ValueError("Placement winners or snapped levels disagree with training")
    expected = [study.BASELINE, *(d for batch in placement.batches(selection) for d in batch)]
    if designs != {d.key: d for d in expected}:
        raise ValueError("Incomplete or unexpected refinement replay")
    targets = data["targets"]
    summary = fit_summary(targets, designs, study, select, transitions=study.TRANSITIONS)

    def pick(ranking):
        diagnostics(targets, ranking, study.STARTS)
        return choose(ranking)

    report.metrics(data, designs, study="anchor-refinement", model=study, practical=lambda d: True,
                   factors=scores.compare_pairs(targets, pairs(designs)), selection=pick)
    landmarks.transition_metrics(data, designs, upper=max(study.TRANSITIONS))
    data["search"].update(summary, transition={"fixed_values": list(study.TRANSITIONS),
                                               "reference": study.BASELINE.transition})
    data["placements"] = []
    for row in selection["studies"]:
        seed = row["seeds"][row["winner"]]
        continuous = study.Design.read(seed["design"])
        rounded = designs[row["rounded"]]
        data["placements"].append({"seed": seed["seed"], "ratio": seed["ratio"], "design": rounded.key,
                                   "continuous": positions(continuous), "rounded": positions(rounded)})
    chosen = designs[data["recommended"]]
    data["constants"] = positions(chosen)
    data["tone_moves"] = landmarks._sweeps([chosen.landmarks], include_bends=False)
    return data


if __name__ == "__main__":
    report.main(phases=placement.PHASES, read_design=study.Design.read, read_batches=placement.batches,
                describe=describe, summarize=summarize, explore=html.explore)
