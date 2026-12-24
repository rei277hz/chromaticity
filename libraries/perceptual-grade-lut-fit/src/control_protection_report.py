"""Choose a single fixed shadow join and a single Warp curve across both stocks."""
from collections import Counter
from dataclasses import replace
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_curvature as curvature, control_landmark_report as landmarks, control_landmarks as model, control_model
from . import control_protection as study, control_protection_html as html, control_protection_select as select
from . import control_report, control_scores as scores, control_three_report as three, control_toning_report as report
from . import control_toning_select as trials


def describe(d, phase):
    row = three.describe(d.landmarks, phase)
    row.update(d.fields(), label=html.label(d), free=d.free, controls=list(d.names()),
               reset=d.reset.tolist(), active_count=int(d.mask("aces").sum()))
    return row


def pairs(designs):
    for d in designs.values():
        if d.curve != "current":
            other = replace(d, curve="current")
            # Different curves can produce different levels on the same named grid.
            if designs.get(other.key) == other:
                yield "Change curve · " + html.label(d), [(other, d)]
        if d.grid != "baseline":
            other = study.Design(d.curve, d.transition)
            if designs.get(other.key) == other:
                yield "Move anchors · " + html.label(d), [(other, d)]
        if d.curve != "variable" and not d.free:
            yield "Fix transition · " + html.label(d), [(replace(d, transition=None), d)]


def sensitivity(targets, key, *, count=study.STARTS, subset=study.PREVIOUS_ROWS, prefix="eight"):
    """Reselect a matched subset of starts at the same iteration budget."""
    grades, wins = {}, Counter()
    for name, t in targets.items():
        entry = t["designs"][key]
        starts = entry["starts"]
        if [r["start"] for r in starts] != list(range(count)):
            raise ValueError(f"Expected {count} matched starts for {name} / {key}")
        previous = control_report.select(t["reset"], [starts[i] for i in subset])
        winner = entry["winner"]
        wins[winner["start"]] += 1
        grades[name] = {prefix + "_start": previous["start"], "winner": winner["start"],
                        prefix + "_mean_delta_e": previous["holdout"]["mean_delta_e"],
                        **{part: scores.change(previous[part]["loss"], winner[part]["loss"]) for part in scores.PARTS}}
    counts = [wins[i] for i in range(count)]
    local = sum(wins[i] for i in np.flatnonzero(control_model.local_rows(count)))
    return {"grades": grades, "wins": counts, "local": local, "wide": sum(counts) - local,
            "reset": wins[None], "improved": sum(r["holdout"] < 0. for r in grades.values()),
            **{part: float(np.mean([r[part] for r in grades.values()])) for part in scores.PARTS}}


def choose(ranking):
    """Prefer simple values within 1%, subject to a matched 5% per-grade limit."""
    fixed = [r for r in ranking if r["practical"] and not r["folds"] and not r["warp_failures"]]
    if not fixed:
        raise ValueError("No fixed candidate passed both screens")
    eligible = [r for r in fixed if r["cost_vs_free"]["worst"] <= scores.REGRESSION_PCT]
    fallback = not eligible
    if fallback:
        limit = min(r["cost_vs_free"]["worst"] for r in fixed)
        eligible = [r for r in fixed if r["cost_vs_free"]["worst"] == limit]

    def order(row):
        return 100. + row["mean_change_pct"]["holdout"], row["design"]

    best = min(eligible, key=order)
    threshold = order(best)[0] * 1.01
    for r in ranking:
        r["in_band"] = r in eligible and order(r)[0] <= threshold
    chosen = min((r for r in eligible if r["in_band"]), key=lambda r: (not r["rounded"], order(r)))
    return {"best": ranking[0]["design"], "best_practical": best["design"], "recommended": chosen["design"],
            "used_minimax": fallback}


def summarize(data, designs):
    targets = data["targets"]
    starts = [s for t in targets.values() for e in t["designs"].values() for s in e["starts"]]
    for record in starts:
        trials.check_fit(record, study.FULL_FIT)

    def selection(ranking):
        for row in ranking:
            key = row["design"]
            d = designs[key]
            row["rounded"] = d.grid != "continuous"
            row["warp_failures"] = [name for name, t in targets.items()
                                    if not t["designs"][key]["winner"]["warp_screen"]["passed"]]
            row["start_comparison"] = sensitivity(targets, key)
            row["cost_vs_free"] = None
            if row["practical"]:
                free = replace(d, transition=None)
                if designs.get(free.key) != free:
                    raise ValueError(f"Missing free transition on the same locations for {key}")
                cost = three._reference(targets, key, free.key)
                row["cost_vs_free"] = dict(cost, reference=free.key, worst=max(cost["grades"].values()))
        return choose(ranking)

    report.metrics(data, designs, study="anchor-protection", model=study, count=study.Design.count,
                   practical=lambda d: not d.free and d.curve in study.CURVES,
                   factors=scores.compare_pairs(targets, pairs(designs)), selection=selection)
    landmarks.transition_metrics(data, designs, upper=study.UPPER_J)
    winners = [e["winner"] for t in targets.values() for e in t["designs"].values()]
    data["search"].update(
        **study.FULL_FIT, screening=True, curvature_samples=curvature.SAMPLES, refresh=curvature.REFRESH,
        previous_rows=list(study.PREVIOUS_ROWS), local_starts=study.STARTS // 2, placement_seeds=select.SEEDS,
        placement_steps=select.PLACEMENT_STEPS, polish_steps=select.POLISH_STEPS,
        termination=dict(Counter(s["termination"] for s in starts)),
        winner_termination=dict(Counter(w["termination"] for w in winners)),
    )
    for row in data["ranking"]:
        transition = row["transition"]
        for name, sample in transition.items():
            if not all(1. <= j <= study.UPPER_J for j in [sample["j"], *sample["starts"]]):
                raise ValueError(f"Transition outside [1, 100] for {name}")
        row["upper_hits"] = sum(t["j"] >= study.UPPER_J - 1.e-6 for t in transition.values())
        row["protection"] = {}
        for name, t in targets.items():
            winner = t["designs"][row["design"]]["winner"]
            h = winner["settings"]["warp_neutral_protection"]
            row["protection"][name] = {"half": h, "exponent": winner["settings"].get("warp_protection_exponent")}
    chosen = designs[data["recommended"]]
    data["tone_moves"] = landmarks._sweeps([chosen.landmarks], include_bends=False)
    data["constants"] = {"tone_nits": model.parent.nits(chosen.tone).tolist(),
                         "toning_nits": model.parent.nits(chosen.toning).tolist(),
                         "tone_j": list(chosen.tone), "toning_j": list(chosen.toning),
                         "shadow_slope_transition": chosen.transition, "warp_curve": chosen.curve}
    return data


if __name__ == "__main__":
    report.main(phases=select.PHASES, read_design=study.Design.read, read_batches=select.batches,
                describe=describe, summarize=summarize, explore=html.explore)
