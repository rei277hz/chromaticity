"""Render a reviewable, reproducible F9 comparison. No model is adopted here."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from . import alt_order_run as run, f9_collect, f9_fit, f9_layout, f9_selection, warp_cost


def _worst(part):
    objective = max(run.OBJECTIVES, key=lambda w: part[w][w]["worst_change_pct"])
    name = part[objective][objective]["worst_grade"]
    return f'{part["worst_diagonal_grade_pct"]:+.3f}% {name} / {objective}'


def _numbers(values):
    return ", ".join(f"{v:.6g}" for v in values)


def convergence(data, code):
    fits = [t["orders"][code][w] for t in data["targets"].values() for w in run.OBJECTIVES]
    starts = [s for fit in fits for s in fit["starts"]]
    return dict(termination=dict(Counter(s["stop"] for s in starts)),
                at_limit=sum(s["iterations"] == f9_fit.BUDGET["final"][1] for s in starts),
                starts=len(starts), iterations=fmean(s["iterations"] for s in starts),
                hits=dict(Counter(h for fit in fits for h in fit["hits"])),
                extra_wins=sum(f["start"] is not None and f["start"] >= 32 for f in fits),
                mean_gain_pct=100. * fmean(1. - f["loss"] / f["prefix_loss"] for f in fits))


def retained(data, code=None):
    """Full precision fit-model fields for the next study, with decision evidence."""
    if code is None:
        code = data["recommendations"]["retained"]
    if code is None:
        return None
    row = next(r for r in data["ranking"] if r["code"] == code)
    design = data["designs"][code]
    grid = dict(zip(f9_layout.NAMES[:11], row["grid"], strict=True))
    for i in f9_layout.EV:
        grid[f9_layout.NAMES[i]] = round(row["grid"][i], 10)
    if design["black"] != "current":
        del grid["black_fraction"]
    return dict(code=code, design=design, grid=grid, grid_parent=row["grid_parent"],
                eligible=row["eligible"], failures=row["failures"],
                mean_delta_e_squared={p: row[p]["mean_delta_e_squared"] for p in ("holdout", "validation")},
                holdout=row["holdout"]["joint_change_pct"], validation=row["validation"]["joint_change_pct"],
                worst_validation=row["validation"]["worst_diagonal_grade_pct"])


def markdown(data):
    rec = data["recommendations"]
    review = (f'**Review {rec["balanced"]}.** Lowest eligible loss belongs to {rec["best"]}. '
              f'The simplest eligible design is {rec["simplest"]}.' if rec["balanced"] else
              "**Keep the current landmarks.** No numerically sound alternative has a supported rounded placement.")
    choice = retained(data)
    if choice and not choice["eligible"]:
        review = (f'**Retain {choice["code"]} for research.** No candidate passed every check. '
                  'This design had the lowest matched 256 holdout loss among numerically sound rounded candidates '
                  'with interior landmarks. Its grid and native values are in `retained.json`. '
                  f'Holdout changed {choice["holdout"]:+.3f}% and validation changed {choice["validation"]:+.3f}%. '
                  f'The worst validation regression was {choice["worst_validation"]:+.3f}%.')
    for name, grade in data["targets"].items():
        for k, fit in grade["orders"][data["reference"]].items():
            for stage, check in fit.get("screens", {}).items():
                if not check["passed"]:
                    review += (f'\n\n**Reference warning.** The fresh {name} / {k} fit failed {stage}. '
                               f'{check["failures"]} of {check["tested"]} rows failed. Maximum error '
                               f'{check["max_error"]} at a tolerance of {check["tolerance"]}.')
    lines = [
        "# F9-044 landmark study", "", review, "",
        "All comparisons use the exact H–K Tone spline and XTBNSCE between Linear and Output. "
        "The model has 62 open and 66 display sliders. This study proposes changes for review only.", "",
        "## Numerically sound rounded alternatives", "",
        "Both minima require rounded interior landmarks and passing numerical screens. Matched reversions "
        "share their parent’s tested grid and have independent grade fits. The 512 leader is descriptive. "
        "Only the 256 holdout determines retention when no design "
        "passes every check.", "",
        "| Lowest relative mean | Fit | 256 mean | 256 worst | 512 mean | 512 worst |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for part, name in (("holdout", "256 holdout"), ("validation", "512 validation")):
        code = data["leaders"][part]
        if code:
            r = next(r for r in data["ranking"] if r["code"] == code)
            h, v = r["holdout"], r["validation"]
            lines.append(f'| {name} | {code} | {h["joint_change_pct"]:+.3f}% | {_worst(h)} '
                         f'| {v["joint_change_pct"]:+.3f}% | {_worst(v)} |')
    lines.extend([
        "", "### Absolute errors", "",
        "Each column averages the raw modCAM16 UCS ΔE² across the nine grades. The combined columns "
        "weight all 18 matched fits equally. Grades with larger reference errors have more influence "
        "on these values. Selection uses the relative scores above.", "",
        "| Fit | 256 photo | 256 uniform | 256 combined | 512 photo | 512 uniform | 512 combined |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    selected = {data["reference"], *data["leaders"].values(), *data["raw_leaders"].values()}
    for r in data["ranking"]:
        if r["code"] not in selected:
            continue
        values = []
        for part in ("holdout", "validation"):
            values.extend(f'{r[part][w][w]["loss"]:.4f}' for w in run.OBJECTIVES)
            value = f'{r[part]["mean_delta_e_squared"]:.4f}'
            values.append(f'**{value}**' if data["raw_leaders"][part] == r["code"] else value)
        lines.append(f'| {r["code"]} | ' + ' | '.join(values) + ' |')
    lines.extend([
        "", "Bold values mark the lowest raw mean among numerically sound rounded alternatives.",
        "", "## Matched errors", "",
        "Percentages are relative changes in mean squared modCAM16 UCS ΔE. Each of nine grades contributes "
        "one photo and one uniform ratio. The 256 holdout orders the finalists. The 512 chart checks the "
        "same settings. Each chart permits +1% on average and +5% in the worst matched cell. "
        "Crossed weights are diagnostic only.", "",
        "| Model | Role | Black | Floor | Constants / segments | 256 mean | 256 worst | 512 mean | 512 worst | Decision |",
        "|---|---|---|---:|---:|---:|---|---:|---|---|",
    ])
    for r in data["ranking"]:
        code = r["code"]
        d = data["designs"][code]
        h, v = r["holdout"], r["validation"]
        decision = "Eligible" if r["eligible"] else "<br>".join(r["failures"])
        lines.append(f'| {code} | {r["role"]} | {d["black"]} | {d["floor"]:g} | {r["constants"]} / {r["branches"]} '
                     f'| {h["joint_change_pct"]:+.3f}% | {_worst(h)} | {v["joint_change_pct"]:+.3f}% | {_worst(v)} | {decision} |')
    lines.extend([
        "", "## Shared values", "",
        "Read Tone Shadows, Tone Midtones, the three below-white Toning levels and the two peaks as EV "
        "relative to 203 nits. Shadow Transition and Black fade use Jₐ. A tied fade inherits its midtone’s grid. "
        "A zero Black fraction in a join-free law indicates that the parameter is absent. "
        "The three shapes control Toning, the Tone tangent and the Compression transition respectively.", "",
        "| Model | " + " | ".join(f9_layout.NAMES[:11]) + " | Shapes | Ties | Wider ranges |",
        "|---|" + "---:|" * 11 + "---|---|---|",
    ])
    for r in data["ranking"]:
        d = data["designs"][r["code"]]
        values = " | ".join(f"{v:.6g}" for v in r["grid"])
        lines.append(f'| {r["code"]} | {values} | {_numbers(d["shapes"])} | {", ".join(d["ties"]) or "—"} '
                     f'| {", ".join(d["ranges"]) or "—"} |')
    lines.extend([
        "", "## Per-pixel work", "",
        "The four weighted operation estimates must each stay within 105% of the reference. "
        "Open work sums forward and inverse. Device scores estimate work without predicting runtime. "
        "Within 1% of the lowest eligible normalized holdout loss, prefer fewer independent constants, "
        "then fewer signed Black segments, lower mean relative cost, then lower loss.", "",
        "| Model | CPU display | GPU display | CPU open | GPU open | Mean savings |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in data["ranking"]:
        costs = " | ".join(f'{v["cost"]:g} ({-v["savings_pct"]:+.2f}%)' for v in r["views"].values())
        lines.append(f'| {r["code"]} | {costs} | {r["mean_savings_pct"]:+.2f}% |')
    lines.extend(["", "## One-change comparisons", "",
                  "Changing one slider range or lowering the 0.1 floor requires a 0.5% gain on both charts "
                  "against a full-budget refit reverting only that change.", ""])
    for r in data["ranking"]:
        for name, check in r["ablations"].items():
            lines.append(f'- {r["code"]} with {name} versus {check["code"]} gives {check["holdout"]:+.3f}% '
                         f'on 256 and {check["validation"]:+.3f}% on 512.')
    if not any(r["ablations"] for r in data["ranking"]):
        lines.append("No finalist needed a range or floor reversion.")
    lines.extend([
        "", "## Optimizer sensitivity", "",
        "Compare the best of the first 32 starts to all 64 at the same 1,500-step cap. The prefix "
        "includes reset. Slider hits count individual settings across the 18 cells and are diagnostic.", "",
        "| Model | Extra-start wins | Training gain | At limit | Mean steps | Slider hits | Stop counts |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for r in data["ranking"]:
        a = r["convergence"]
        stops = ", ".join(f"{name} × {count}" for name, count in a["termination"].items())
        lines.append(f'| {r["code"]} | {a["extra_wins"]} / 18 | {a["mean_gain_pct"]:+.3f}% '
                     f'| {a["at_limit"]} / {a["starts"]} | {a["iterations"]:.1f} | {sum(a["hits"].values())} | {stops} |')
    lines.extend([
        "", "## Search audit", "",
        f'The 8 × 250 screen covered {len(data["screen"])} designs. Of {data["families"]} placement jobs, '
        f'{data["interior"]} arithmetic designs had interior fits. {len(data["rounds"])} underwent rounding. '
        f'The 32 × 750 comparison covered {len(data["short"])} designs.', "",
        "Boundary checks include both individual and coupled constraints at a normalized tolerance of 10⁻⁶. "
        "Rounding is required. Each independent constant needs a measured grid point on either side. "
        "The fixed control and all continuous fits are diagnostic only.", "",
    ])
    for item in data["rejected"]:
        names = ", ".join(item.get("boundaries", []))
        lines.append(f'- {item["name"]} — {item["reason"]}' + (f" ({names})" if names else ""))
    lines.extend(["", "| Isolated comparison | Training mean | Worst matched |", "|---|---:|---:|"])
    for r in data["screen"]:
        lines.append(f'| {r["name"]} | {r["change"]:+.3f}% | {r["worst"]:+.3f}% |')
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("selection", "shortlist", "scores", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    selection = run.read(args.selection)
    search = run.read(args.shortlist)
    targets, costs, chart, validation = f9_collect.collect(selection, args.scores, "final")
    if selection["chart"] != chart:
        raise ValueError("Unexpected chart change after shortlisting")
    data = f9_selection.summarize(selection["next"], targets, costs)
    data.update(chart=chart, validation_chart=validation, weights=warp_cost.WEIGHTS, budgets=f9_fit.BUDGET,
                short=selection["ranking"], candidates=search.pop("next"), **search)
    for row in data["ranking"]:
        row["convergence"] = convergence(data, row["code"])
    run.save(args.output_dir, data, "report.json")
    run.save(args.output_dir, retained(data), "retained.json")
    run.save(args.output_dir, {k: retained(data, code) if code else None for k, code in data["leaders"].items()},
             "leaders.json")
    (args.output_dir / "summary.md").write_text(markdown(data))


if __name__ == "__main__":
    main()
