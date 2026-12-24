"""Choose twelve alternatives per family from full-training replay and static costs."""
import argparse
from pathlib import Path

import numpy as np

from . import alt_order_run as run, warp_model as model


def select(rows, costs):
    cells = {(row["family"], row["grade"]): row for row in rows}
    names = sorted({r["grade"] for r in rows})
    modes = {name: {r["mode"] for r in rows if r["grade"] == name} for name in names}
    if (len(names) != 9 or len(rows) != 45 or len(cells) != len(rows)
            or list(modes.values()).count({"aces"}) != 7 or list(modes.values()).count({"xyz"}) != 2
            or len({row["chart"] for row in rows}) != 1):
        raise ValueError("Expected each of the five families on nine matching grades")
    picks = [model.Design(name).fields() for name in model.CONTROLS]
    details = {}
    for family in model.FAMILIES:
        designs = [model.Design(family, i) for i in range(len(model.kernels.CHOICES))]
        scores = [cells[family, name]["scores"] for name in names]
        if any(set(row) != {d.key for d in designs} for row in scores):
            raise ValueError("Incomplete screening grid")
        starts = np.array([[[g[d.key][k] for k in run.OBJECTIVES] for g in scores] for d in designs])
        if starts.shape != (192, 9, 2, 2) or not np.all(np.isfinite(starts) & (starts > 0)):
            raise ValueError("Expected two positive training losses per objective")
        loss = starts.min(axis=-1)
        ratios = loss / loss[0]
        joint = ratios.mean(axis=(1, 2))
        choices = {}

        def take(role, score, condition=lambda d: True):
            i = min((i for i in range(1, len(designs)) if i not in choices and condition(designs[i])),
                    key=lambda i: (score(i), joint[i], i))
            choices[i] = role
            picks.append(designs[i].fields())

        take("joint", lambda i: joint[i])
        take("worst grade", lambda i: ratios[i].max())
        for j, k in enumerate(run.OBJECTIVES):
            take(k, lambda i: ratios[i, :, j].mean())
        for j, law in enumerate(model.kernels.EXPOSURE):
            take(law + " exposure", lambda i: joint[i], lambda d: d.choice[0] == j)
        take("twelve knots", lambda i: joint[i], lambda d: model.kernels.DENSITY[d.choice[2]][1] == "knots")
        take("multiplicative trim", lambda i: joint[i], lambda d: model.kernels.DENSITY[d.choice[2]][2] == "multiply")
        for processor in ("cpu", "gpu"):
            # All three paths have the same families of isolated Warp steps.
            # Include a single forward display and a complete open round trip.
            take(processor, lambda i: sum(costs[designs[i].key][p][processor]
                                           for p in ("display", "open", "inverse")))
        details[family] = {d.key: {"training": loss[i].tolist(), "joint_ratio": float(joint[i]),
                                   "warp": model.kernels.describe(d.choice), "reason": choices.get(i)}
                           for i, d in enumerate(designs)}
    return {"grades": names, "objectives": list(run.OBJECTIVES), "screen": details, "next": picks}


def comparisons(data, costs):
    """Pair refits that differ in one interpolation choice or the EV bound."""
    lines = [
        "# Matched Warp comparisons across the 960 short fits", "",
        "Each row changes just the indicated choice and refits both models. The defaults are "
        "linear EV, ±0.5 EV, and smoothstep in log gain with quartic exponential trim. "
        "Compare a Density recipe against that entire default recipe. Match all other choices "
        "within each family.", "",
        "The score is the average of 18 training loss ratios relative to the unchanged family "
        "parent. Each family column shows the mean paired difference in percentage points. "
        "A win means a lower score after two starts and 40 steps. The last columns show the "
        "mean change in operations and weighted work per display pixel. Negative is better. "
        "Use the separate holdout report for model selection.", "",
        "| Change | " + " | ".join(model.FAMILIES) + " | Wins / pairs | Operations | CPU | GPU |",
        "|---|" + "---:|" * (len(model.FAMILIES) + 4),
    ]
    labels = (model.kernels.EXPOSURE, ("±0.5", "±1"), tuple(map(" / ".join, model.kernels.DENSITY)))
    choices = {choice: i for i, choice in enumerate(model.kernels.CHOICES)}
    for axis, title in enumerate(("Exposure", "EV bound", "Density")):
        default = model.kernels.CHOICES[0][axis]
        for value, label in enumerate(labels[axis][1:], start=default + 1):
            changes, work = [], []
            for family in model.FAMILIES:
                scores = data["screen"][family]
                differences = []
                for choice, i in choices.items():
                    if choice[axis] != value:
                        continue
                    baseline = list(choice)
                    baseline[axis] = default
                    a = model.Design(family, choices[tuple(baseline)]).key
                    b = model.Design(family, i).key
                    differences.append(100. * (scores[b]["joint_ratio"] - scores[a]["joint_ratio"]))
                    work.append([costs[b]["display"][k] - costs[a]["display"][k]
                                 for k in ("operations", "cpu", "gpu")])
                changes.append(differences)
            values = np.asarray(changes)
            families = " | ".join(f"{x:+.2f}" for x in values.mean(axis=1))
            deltas = " | ".join(f"{x:+g}" for x in np.mean(work, axis=0))
            lines.append(f"| {title} {label} | {families} | {np.sum(values < 0)} / {values.size} | {deltas} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("screens", "costs", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    costs = run.read(args.costs)
    data = select([run.read(p) for p in sorted(args.screens.glob("*.json"))], costs)
    run.save(args.output_dir, data, "report.json")
    run.save(args.output_dir, {"next": data["next"]}, "selection.json")
    (args.output_dir / "summary.md").write_text(comparisons(data, costs))


if __name__ == "__main__":
    main()
