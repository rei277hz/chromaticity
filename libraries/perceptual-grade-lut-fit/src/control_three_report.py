"""Compare the two- and three-anchor models from the same eight training starts."""
from collections import Counter
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import control_landmark_report as previous, control_landmark_select as select
from . import control_landmarks as model, control_report, control_scores as scores, control_three_anchor as study
from . import control_three_html as html, control_toning_report as report


def describe(d, phase):
    result = previous.describe(d, phase)
    result["tone_j"] = d.knots[0][1:].tolist()
    result["contrast_j"] = float(d.knots[0][2 if d.middle_contrast else 1])
    for key, field in (("tone_ev", "nominal_tone_nits"), ("toning_ev", "level_nits")):
        result[key] = np.log2(np.asarray(result[field]) / 203.).tolist()
    return result


def _pairs(designs):
    # Reoptimized locations can differ across layouts. Only compare tangent
    # positions directly when every nominal level is the same.
    for d in designs.values():
        if d.middle_contrast:
            low = designs[d.key.removesuffix("-middle") + "-low"]
            if not all(np.array_equal(a, b) for a, b in zip(low.knots, d.knots, strict=True)):
                raise ValueError(f"Tangent comparison has different landmarks for {d.key}")
            label = "Shared" if d.layout == "shared3" else "Tone only"
            grid = "half stops" if d.rounded else "continuous"
            yield f"Lowest to middle tangent · {label} · {grid}", [(low, d)]
    pairs = [(designs[d.key.replace("-half", "")], d) for d in designs.values()
             if d.layout in model.THREE and d.rounded]
    if pairs:
        yield "Round to half stops", pairs


def _subset(target, key):
    draws = target["designs"][key]["starts"]
    if [r["start"] for r in draws] != list(range(study.STARTS)):
        raise ValueError("Expected eight matched starts")
    return control_report.select(target["reset"], [draws[i] for i in study.PREVIOUS_ROWS])


def sensitivity(targets, key):
    """Reselect on training for the original subset, holding every layout fixed."""
    grades = {}
    counts = Counter()
    for name, target in targets.items():
        small = _subset(target, key)
        baseline = _subset(target, study.BASELINE.key)
        best = target["designs"][key]["winner"]
        counts[best["start"]] += 1
        g = {"three_start": small["start"], "eight_start": best["start"],
             "three_mean_delta_e": small["holdout"]["mean_delta_e"]}
        for part in scores.PARTS:
            g[part] = {"three_loss": small[part]["loss"], "eight_loss": best[part]["loss"],
                       "eight_vs_three_pct": scores.change(small[part]["loss"], best[part]["loss"]),
                       "three_vs_baseline_pct": scores.change(baseline[part]["loss"], small[part]["loss"])}
        grades[name] = g
    return {"grades": grades, "wins": [counts[i] for i in range(study.STARTS)], "reset_wins": counts[None],
            "three_mean_delta_e": float(np.mean([r["three_mean_delta_e"] for r in grades.values()])),
            **{part: {field: float(np.mean([r[part][field] for r in grades.values()]))
                      for field in ("eight_vs_three_pct", "three_vs_baseline_pct")} for part in scores.PARTS}}


def _reference(targets, key, reference):
    grades = {}
    for name, t in targets.items():
        fits = t["designs"]
        grades[name] = scores.change(fits[reference]["winner"]["holdout"]["loss"],
                                     fits[key]["winner"]["holdout"]["loss"])
    return {"grades": grades, "mean": float(np.mean(list(grades.values())))}


def summarize(data, designs):
    targets = data["targets"]
    report.metrics(data, designs, study="three-anchor", model=study, count=model.Design.count,
                   practical=lambda d: d.count("xyz") <= 63 and d.count("aces") <= 70,
                   factors=scores.compare_pairs(targets, _pairs(designs)))
    data["search"].update(previous_rows=list(study.PREVIOUS_ROWS), local_starts=4, placement_seeds=8)
    data["tone_moves"] = previous._sweeps([d for d in designs.values() if not d.intervals], include_bends=False)
    previous.transition_metrics(data, designs)
    for row in data["ranking"]:
        key = row["design"]
        row["start_comparison"] = sensitivity(targets, key)
        row["reference_holdout_pct"] = {r.key: _reference(targets, key, r.key)
                                        for r in (study.BASELINE, study.REVISED, study.BENDS)}
        row["by_stock"] = {}
        for stock in row["stock_change_pct"]:
            results = [t["designs"][key]["winner"]["holdout"] for t in targets.values() if t["stock"] == stock]
            row["by_stock"][stock] = {field: float(np.mean([r[field] for r in results]))
                                      for field in ("mean_delta_e", "loss")}
    return data


if __name__ == "__main__":
    report.main(phases=study.PHASES, read_design=model.Design.read, read_batches=select.batches,
                describe=describe, summarize=summarize, explore=html.explore)
