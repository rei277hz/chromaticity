"""Compare each rounded shoulder against the fixed 65 J_A reference."""
from collections import Counter
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import control_landmark_report as landmarks, control_protection_report as previous
from . import control_protection_select as placement, control_refinement_report as refinement
from . import control_scores as scores, control_slope as study, control_slope_html as html
from . import control_slope_select as select, control_toning_report as report


def describe(d, phase):
    row = previous.describe(d, phase)
    shape = next(name for name, b in study.SHAPES.items() if b == d.slope_shape)
    label = "Reference" if d == study.BASELINE else shape.title()
    row.update(label=f"{label} · {d.transition:g} J_A", slope_shape=d.slope_shape,
               slope_curve=shape, square_roots=1 if d.slope_shape == 1. else 2)
    return row


def choose(ranking):
    """Choose the cheapest eligible law within 1% of the best normalized loss."""
    def loss(row):
        return 1. + row["mean_change_pct"]["holdout"] / 100.

    valid = [r for r in ranking if not (r["folds"] or r["warp_failures"] or r["inverse_failures"])]
    if not valid:
        raise ValueError("No law passed the Warp, Toning and shoulder screens")
    best = min(valid, key=loss)
    for r in ranking:
        r["in_band"] = r in valid and loss(r) <= 1.01 * loss(best)
    current = [r for r in valid if r["slope_shape"] == 1. and r["in_band"]]
    chosen = min(current, key=loss) if current else best
    return {"best": ranking[0]["design"], "best_eligible": best["design"], "recommended": chosen["design"]}


def summarize(data, designs):
    selection = data["selection"]
    records = [seed for row in selection["studies"] for seed in row["seeds"]]
    if selection != select.select(selection["training"], records):
        raise ValueError("Placement winners or snapped joins disagree with training")
    expected = [study.BASELINE, *(d for batch in placement.batches(selection) for d in batch)]
    if designs != {d.key: d for d in expected}:
        raise ValueError("Incomplete or unexpected slope replay")
    targets = data["targets"]
    summary = refinement.fit_summary(targets, designs, study, select)

    def pick(ranking):
        refinement.diagnostics(targets, ranking, study.STARTS)
        for row in ranking:
            key = row["design"]
            row["slope_shape"] = designs[key].slope_shape
            winners = {name: t["designs"][key]["winner"] for name, t in targets.items()}
            row["winner_termination"] = dict(Counter(w["termination"] for w in winners.values()))
            row["inverse_failures"] = [name for name, w in winners.items() if not w["inverse_screen"]["passed"]]
        return choose(ranking)

    pairs = [(data["designs"][key]["label"], [(study.BASELINE, d)])
             for key, d in designs.items() if d != study.BASELINE]
    report.metrics(data, designs, study="anchor-slope", model=study, practical=lambda d: True,
                   factors=scores.compare_pairs(targets, pairs), selection=pick)
    data["search"].update(summary, transition={"range": [1., select.model.UPPER_J], "scale": "log", "step": 5.,
                                               "reference": study.BASELINE.transition, "shared": True},
                          placement_termination=dict(Counter(s["stop"] for s in records)))
    data["placements"] = []
    for row in selection["studies"]:
        seed = row["seeds"][row["winner"]]
        rounded = designs[row["rounded"]]
        data["placements"].append({
            "shape": row["shape"], "seed": seed["seed"], "ratio": seed["ratio"], "design": rounded.key,
            "continuous": seed["transition"], "rounded": rounded.transition, "iterations": seed["iterations"],
            "matching_seeds": sum(select.nearest(s["transition"]) == rounded.transition for s in row["seeds"]),
        })
    chosen = designs[data["recommended"]]
    data["search"]["fixed"].update(toning="after Black Level", warp_protection_exponent=2.,
                                    tone_ev=study.TONE_EV, toning_ev=study.TONING_EV)
    data["constants"] = dict(refinement.positions(chosen), slope_shape=chosen.slope_shape)
    data["moves"] = []
    data["tone_moves"] = landmarks._sweeps([chosen.landmarks], include_bends=False)
    return data


if __name__ == "__main__":
    report.main(phases=placement.PHASES, read_design=study.Design.read, read_batches=placement.batches,
                describe=describe, summarize=summarize, explore=html.explore)
