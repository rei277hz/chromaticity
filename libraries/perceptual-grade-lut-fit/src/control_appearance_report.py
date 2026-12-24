"""Rank the matched Appearance and Color Follows Contrast fits and audit the shortlist."""
from collections import Counter
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_appearance as study, control_appearance_html as html, control_appearance_replay as replay
from . import control_appearance_select as select, control_curvature as curvature, control_model
from . import control_protection_report as previous, control_scores as scores, control_slope as slope
from . import control_toning_report as report, control_toning_select as trials


def describe(design, phase):
    row = previous.describe(study.FIXED, phase)
    row.update(design.fields(), label=html.label(design), controls=list(design.names()),
               reset=design.reset.tolist(), active_count=int(design.mask("aces").sum()),
               appearance_count=design.appearance_count, follow_count=1 + int(design.follow == "split"))
    return row


def pairs(designs):
    for d in designs.values():
        if d.appearance != "current":
            before = study.Design(follow=d.follow)
            yield f"{html.label(before)} → {html.label(d)}", [(before, d)]
        if d.follow != "current":
            before = study.Design(d.appearance)
            yield f"{html.label(before)} → {html.label(d)}", [(before, d)]


def eligibility(ranking):
    for row in ranking:
        row["eligible"] = row["practical"] and not any(row[k] for k in (
            "regressions", "folds", "warp_failures", "inverse_failures"))
    eligible = [r for r in ranking if r["eligible"]]
    if not eligible:
        raise ValueError("No response passed all eligibility checks")
    best = eligible[0]
    limit = 1.01 * (100. + best["mean_change_pct"]["holdout"])
    for row in ranking:
        row["in_band"] = row["eligible"] and 100. + row["mean_change_pct"]["holdout"] <= limit
    return eligible


def choose(ranking):
    eligible = eligibility(ranking)
    chosen = min((r for r in eligible if r["in_band"]),
                 key=lambda r: (r["controls"]["xyz"], r["mean_change_pct"]["holdout"], r["design"]))
    return {"best": ranking[0]["design"], "best_eligible": eligible[0]["design"], "recommended": chosen["design"]}


def audit(targets, designs, selection, *, experiment=study, selector=select):
    groups = (*experiment.INITIAL, *selector.batches(selection))
    if designs != {d.key: d for group in groups for d in group}:
        raise ValueError("Incomplete response study")
    starts, winners = [], []
    for key, d in designs.items():
        training = selection["training"].get(key)
        if training and training["grades"].keys() != targets.keys():
            raise ValueError(f"Incomplete training grade set for {key}")
        for name, target in targets.items():
            entry = target["designs"][key]
            winner = entry["winner"]
            if training and training["grades"][name]["start"] != winner["start"]:
                raise ValueError(f"Training winner drifted for {key} / {name}")
            if winner["settings"]["shadow_slope_transition"] != study.FIXED.transition:
                raise ValueError(f"Incorrect shadow transition for {key}")
            if [r["start"] for r in entry["starts"]] != list(range(experiment.STARTS)):
                raise ValueError(f"Unmatched starts for {key} / {name}")
            for record in entry["starts"]:
                trials.check_fit(record, experiment.FULL_FIT)
            starts.extend(entry["starts"])
            winners.append(winner)
    return dict(
        **experiment.FULL_FIT, curvature_samples=curvature.SAMPLES, refresh=curvature.REFRESH,
        local_rows=np.flatnonzero(control_model.local_rows(experiment.STARTS)).tolist(),
        termination=dict(Counter(s["termination"] for s in starts)),
        winner_termination=dict(Counter(w["termination"] for w in winners)),
        nonfinite_trials=sum(s["nonfinite_trials"] for s in starts),
    )


def metrics(data, designs, *, experiment, selector, name, comparisons, practical, decision):
    targets = data["targets"]
    summary = audit(targets, designs, data["selection"], experiment=experiment, selector=selector)

    def pick(ranking):
        for row in ranking:
            key = row["design"]
            winners = {name: t["designs"][key]["winner"] for name, t in targets.items()}
            row["winner_termination"] = dict(Counter(w["termination"] for w in winners.values()))
            row["mean_p95_delta_e"] = float(np.mean([w["holdout"]["p95_delta_e"] for w in winners.values()]))
            for kind in ("warp", "inverse"):
                row[kind + "_failures"] = [name for name, w in winners.items() if not w[kind + "_screen"]["passed"]]
            row["max_inverse_error"] = {kind: max((v for w in winners.values() if
                (v := w["inverse_screen"][kind]["max_error"]) is not None), default=None)
                for kind in replay.REFERENCES}
        return decision(ranking)

    report.metrics(data, designs, study=name, model=experiment, practical=practical,
                   factors=scores.compare_pairs(targets, comparisons), selection=pick)
    data["search"].update(summary)
    data["search"]["fixed"].pop("saturation_gain")
    data["search"]["fixed"].update(toning="after Black Level", warp_protection_exponent=2.,
                                    tone_ev=slope.TONE_EV, toning_ev=slope.TONING_EV,
                                    shadow_slope_transition=study.FIXED.transition, slope_shape=study.FIXED.slope_shape)
    data["omit_start_best"] = [
        min(data["ranking"], key=lambda r: (r["omit_start_pct"][i], r["controls"]["xyz"], r["design"]))["design"]
        for i in range(experiment.STARTS)]


def summarize(data, designs):
    metrics(data, designs, experiment=study, selector=select, name="appearance-follow", comparisons=pairs(designs),
            practical=lambda d: d.follow != "split", decision=choose)
    data["samples"] = {"heights": replay.HEIGHTS, "radii": replay.RADII.tolist(),
                       "contrast_stops": replay.STOPS.tolist()}
    return data


if __name__ == "__main__":
    report.main(phases=select.PHASES, read_design=study.Design.read, read_batches=select.batches,
                describe=describe, summarize=summarize, explore=html.explore)
