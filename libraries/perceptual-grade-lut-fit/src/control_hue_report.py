"""Rank shared Warp layouts against the matched original and the best uniform comparison."""
from functools import partial
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_appearance_report as previous, control_hue as study, control_hue_html as html
from . import control_hue_replay as replay, control_hue_select as select, control_scores as scores
from . import control_toning_report as report


def describe(d, phase):
    row = previous.describe(study.RESPONSE, phase)
    row.update(d.fields(), label=html.label(d), controls=list(d.names()), sector_widths=d.sector_widths.tolist(),
               midpoints=d.midpoints.tolist(), uniform=d.uniform)
    return row


def choose(ranking, designs):
    eligible = previous.eligibility(ranking)
    original = study.BASELINE.key

    def uniform(r):
        return designs[r["design"]].uniform

    def priority(r):
        return (r["design"] != original, not uniform(r), r["mean_change_pct"]["holdout"], r["design"])

    chosen = min((r for r in eligible if r["in_band"]), key=priority)
    return {"best": ranking[0]["design"], "best_eligible": eligible[0]["design"],
            "best_uniform": next((r["design"] for r in eligible if uniform(r)), None),
            "best_rotation": next((r["design"] for r in eligible if uniform(r) and r["design"] != original), None),
            "best_uneven": next((r["design"] for r in eligible if not uniform(r)), None),
            "recommended": chosen["design"]}


def bins(data, key):
    """Per-grade fractions of the same original-layout error, at fixed source hues."""
    totals = []
    for name in replay.HUE_BINS:
        mass = data["coverage"]["holdout"]["groups"][name]
        if not mass["supported"]:
            totals.append(None)
            continue
        errors, delta_e = [], []
        for t in data["targets"].values():
            entries = t["designs"]
            base = entries[study.BASELINE.key]["winner"]["holdout"]["loss_mass"]
            stats = entries[key]["winner"]["holdout"]["groups"][name]
            errors.append(100. * stats["loss_mass"] / base)
            delta_e.append(stats["mean_delta_e"])
        totals.append({"contribution": float(np.mean(errors)), "mean_delta_e": float(np.mean(delta_e))})
    return totals


def summarize(data, designs):
    labels = data["designs"]
    for i, group in enumerate(select.batches(data["selection"])):
        for d in group:
            labels[d.key]["label"] = f"Learned {i + 1}"
    pairs = [(labels[d.key]["label"], [(study.BASELINE, d)]) for d in designs.values() if d != study.BASELINE]
    previous.metrics(data, designs, experiment=study, selector=select, name="hue-anchor", comparisons=pairs,
                     practical=lambda d: True, decision=partial(choose, designs=designs))
    data["search"]["fixed"].update(follow="squared", compression_strength_max=8.)
    data["search"].update(placement_seeds=select.SEEDS, placement_steps=select.STEPS,
                          input_min_gap=study.MIN_SPAN, max_departure=study.LIMIT)
    data["primaries"] = study.NAMES
    data["hue_bands"] = replay.HUE_BINS
    for r in data["ranking"]:
        key = r["design"]
        r["hue_errors"] = bins(data, key)
        screens = [t["designs"][key]["winner"]["warp_screen"]["hue"] for t in data["targets"].values()]
        r["min_rate"] = min(s["min_rate"] for s in screens)
        r["max_rate"] = max(s["max_rate"] for s in screens)
        r["normalized_vs_uniform_pct"] = None
    if data["best_uniform"] is not None:
        reference = next(r for r in data["ranking"] if r["design"] == data["best_uniform"])
        for r in data["ranking"]:
            r["normalized_vs_uniform_pct"] = scores.change(100. + reference["mean_change_pct"]["holdout"],
                                                            100. + r["mean_change_pct"]["holdout"])
    return data


if __name__ == "__main__":
    report.main(phases=select.PHASES, read_design=study.Design.read, read_batches=select.batches,
                describe=describe, summarize=summarize, explore=html.explore)
