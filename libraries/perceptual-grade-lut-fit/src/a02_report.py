"""Conclude the A02 study on frozen settings, retaining both 512 diagnostics."""
import argparse
from dataclasses import replace
from math import isclose
from pathlib import Path
from statistics import fmean

from . import a02_model as family, alt_order_run as run, f9_collect, f9_fit, f9_model as model
from . import f9_report, f9_selection as gates, warp_cost


PRIMARY = ("incumbent", "variant")
CHARTS = ("holdout", "validation")


def recommend(candidates):
    """Only A02 finalists can win. A one-percent tie is relative to the loss ratio."""
    def loss(row):
        return 1. + row["holdout"]["joint_change_pct"] / 100.

    def simplicity(row):
        return row["constants"], row["tangent"], -row["mean_savings_pct"], loss(row), row["code"]

    passed = [r for r in candidates if r["eligible"]]
    if not passed:
        return dict(best=None, balanced=None, simplest=None, retained=gates.leaders(candidates)["holdout"])
    best = min(passed, key=lambda r: (loss(r), r["code"]))
    close = [r for r in passed if loss(r) <= 1.01 * loss(best) + gates.EPS]
    chosen = min(close, key=simplicity)["code"]
    return dict(best=best["code"], simplest=min(passed, key=simplicity)["code"], balanced=chosen, retained=chosen)


def _grid_entries(entries, designs, aliases):
    """Check the frozen portfolio, including controls that narrow ±4 to ±3."""
    frozen = {gates.REFERENCE: model.BASELINE, "R01": family.R01, "A02": family.A02}
    for code, design in frozen.items():
        if designs.get(code) != design or entries[code]["kind"] != ("incumbent" if code == "A02" else "benchmark"):
            raise ValueError(f"Missing or changed {code} comparison")
    for label, code in aliases.items():
        if (code not in designs or entries[code]["kind"] not in PRIMARY
                or replace(designs[code], locations=family.A02.locations) != family.family(label)):
            raise ValueError(f"Mismatched A02 family {label}")
    for code, item in entries.items():
        design = designs[code]
        if item["kind"] == "control":
            parent = item["grid_parent"]
            limit = family.tangent_limit(design)
            if (parent not in designs or entries[parent]["kind"] not in PRIMARY
                    or limit >= family.tangent_limit(designs[parent])
                    or family.with_limit(designs[parent], limit) != design):
                raise ValueError(f"Unmatched same-grid control {code}")
            # Use the original two-sided measurements, but validate the
            # narrower design and its own fit numerics independently.
            source = entries[parent]
            yield dict(item, role=source["role"], neighbors=source["neighbors"], placement=source["placement"])
        else:
            if code not in frozen and (item["kind"] != "variant" or code not in aliases.values()):
                raise ValueError(f"Unexpected A02 finalist {code}")
            if code != gates.REFERENCE and item["role"] not in ("Grouped", "Nearest"):
                raise ValueError(f"Expected rounded landmarks for {code}")
            yield item


def _comparisons(targets, entries, designs, aliases):
    def compare(kind, code, other):
        return dict(kind=kind, code=code, other=other,
                    **{p: gates._paired(targets, code, other, p) for p in CHARTS})

    codes = {d: c for c, d in designs.items()}
    for code, item in entries.items():
        if item["kind"] in PRIMARY:
            for other in (gates.REFERENCE, "R01", "A02"):
                if code != other:
                    yield compare("benchmark", code, other)
        design = designs[code]
        for limit in range(2, family.tangent_limit(design)):
            other = codes.get(family.with_limit(design, limit))
            if other is None:
                raise ValueError(f"Missing ±{limit} control for {code}")
            yield compare("tangent", code, other)
    for limit in (2, 3, 4):
        shared, independent = (aliases.get(f"A02-{layout}{limit}") for layout in ("S", "I"))
        if shared and independent:
            yield compare("highlights", independent, shared)


def _regions(targets, code, weight):
    """Separate additive percentage points from a re-normalized diagnostic."""
    def split(orders, key):
        fit = orders[key][weight]
        parts = fit["validation_regions"]
        signed = parts["signed_ap1"]["contribution"]
        other = sum(r["contribution"] for name, r in parts.items() if name != "signed_ap1")
        if not isclose(signed + other, fit["validation"][weight]["loss"]):
            raise ValueError(f"Inconsistent validation contributions for {key}")
        return signed, other

    signed, other, signed_pp, other_pp, changes = [], [], [], [], []
    for grade in targets.values():
        a, b = split(grade["orders"], gates.REFERENCE)
        x, y = split(grade["orders"], code)
        signed.append(x)
        other.append(y)
        signed_pp.append(100. * (x - a) / (a + b))
        other_pp.append(100. * (y - b) / (a + b))
        if b > 0.:
            changes.append(100. * (y / b - 1.))
    return dict(signed=fmean(signed), other=fmean(other), signed_pp=fmean(signed_pp), other_pp=fmean(other_pp),
                other_change_pct=fmean(changes) if len(changes) == len(targets) else None)


def summarize(selection, targets, costs, chart, validation):
    if selection["chart"] != chart:
        raise ValueError("A02 chart changed after shortlisting")
    entries = {e["code"]: e for e in selection["next"]}
    designs = {code: model.Design.read(e["design"]) for code, e in entries.items()}
    aliases = selection["aliases"]
    checked = list(_grid_entries(entries, designs, aliases))
    comparisons = list(_comparisons(targets, entries, designs, aliases))
    data = gates.summarize(checked, targets, costs)
    data.update(chart=chart, validation_chart=validation, weights=warp_cost.WEIGHTS,
                budgets={phase: f9_fit.BUDGET[phase] for phase in ("short", "final")}, comparisons=comparisons,
                **{k: selection[k] for k in ("short", "placements", "rejected", "rounds", "aliases")})
    for row in data["ranking"]:
        code = row["code"]
        item = entries[code]
        row.update(kind=item["kind"], role=item["role"], grid_parent=item.get("grid_parent"),
                   tangent=family.tangent_limit(designs[code]), convergence=f9_report.convergence(data, code),
                   regions={w: _regions(targets, code, w) for w in run.OBJECTIVES})
        if row["kind"] not in PRIMARY:
            row["eligible"] = False
            if code != gates.REFERENCE:
                row["failures"].append(f'{item["kind"].capitalize()} comparison only')
    candidates = [r for r in data["ranking"] if r["kind"] in PRIMARY]
    data.update(recommendations=recommend(candidates), leaders=gates.leaders(candidates),
                raw_leaders=gates.leaders(candidates, metric="mean_delta_e_squared"))
    return data


def selected(data):
    """Store active slider values and exact optimizer coordinates for independent replay."""
    choice = f9_report.retained(data)
    if choice is None:
        return None

    def settings(key):
        return {g: {w: t["orders"][choice["code"]][w][key] for w in run.OBJECTIVES}
                for g, t in data["targets"].items()}

    return dict(choice, chart=data["chart"], validation_chart=data["validation_chart"],
                grade_settings=settings("settings"), units=settings("unit"))


def leaders(data):
    def records(key):
        return {part: f9_report.retained(data, code) if code else None for part, code in data[key].items()}
    return {**records("leaders"), "raw": records("raw_leaders")}


def _numerical(data, code):
    checks = [fit["screens"]["open_roundtrip"] for grade in data["targets"].values()
              for fit in grade["orders"][code].values()]
    maxima = [r["max_error"] for r in checks]
    return (code, "Yes" if all(r["analytic_inverse"] for r in checks) else "No",
            sum(r["tested"] for r in checks), sum(r["failures"] for r in checks),
            "Nonfinite" if None in maxima else f"{max(maxima):.4g}")


def markdown(data):
    ranking = data["ranking"]
    choice = f9_report.retained(data)
    if choice is None:
        decision = "**No research fit was selected.** No A02 candidate met the numerical and rounding requirements."
    else:
        reason = ("It passed all gates and won the simplicity comparison." if choice["eligible"] else
                  "No A02 candidate passed every gate. This fit has the lowest relative 256 holdout error "
                  "among numerically sound rounded A02 candidates.")
        decision = (f'**The study retained {choice["code"]}.** {reason} Its 256 holdout changed '
                    f'{choice["holdout"]:+.3f}% and its independent 512 validation changed '
                    f'{choice["validation"]:+.3f}%. See `selected.json` for the grid and all 18 fits.')
    lines = [
        "# Historical A02 optimization", "",
        "In this study, A02 used a shared Tone peak and Toning Highlights anchor at +2.5 EV (1,148.34 nits).",
        "", decision, "",
        "Nine grades have separate photo and uniform fits. Percentages average the 18 matched changes in "
        "modCAM16 UCS ΔE² relative to F9-044 unless another comparison is named. Lower is better. "
        "The independent 512 chart evaluates frozen settings. All scores include signed AP1 unless specified.", "",
        "## Selection", "",
        "Only the incumbent and optimized A02 variants can win. Each requires rounded interior landmarks, "
        "measured neighbors on both sides and passing numerical checks. The quality limits are +1% mean and "
        "+5% per matched fit on both charts, with +5% allowed on each work estimate. Within 1% of the best "
        "qualifying 256 loss ratio, prefer fewer independent constants, narrower tangent range, lower relative "
        "work and then lower loss.", "",
        "| A02 minimum | 256 holdout | 512 validation |", "|---|---|---|",
    ]
    for title, key in (("Relative ΔE²", "leaders"), ("Raw ΔE²", "raw_leaders")):
        lines.append(f'| {title} | {data[key]["holdout"] or "—"} | {data[key]["validation"] or "—"} |')
    lines.append("")
    for name, grade in data["targets"].items():
        for w, fit in grade["orders"][gates.REFERENCE].items():
            for stage, check in fit["screens"].items():
                if not check["passed"]:
                    maximum = check["max_error"]
                    error = "nonfinite" if maximum is None else f"{maximum:.5g}"
                    lines.extend([f'**Reference warning.** {name} / {w} failed {stage}. '
                                  f'{check["failures"]} of {check["tested"]} rows failed, with maximum error '
                                  f'{error} at tolerance {check["tolerance"]:.5g}.', ""])

    def table(title, labels, rows, note=None):
        lines.extend([f"## {title}", ""])
        if note:
            lines.extend([note, ""])
        lines.extend(["| " + " | ".join(labels) + " |", "|" + "---|" * len(labels)])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")

    table("Quality and numerical gates",
          ("Fit", "Kind", "Sound", "256 mean", "256 worst", "512 mean", "512 worst", "Checks"),
          ((r["code"], r["kind"], "Yes" if r["safe"] else "No",
            f'{r["holdout"]["joint_change_pct"]:+.3f}%', f9_report._worst(r["holdout"]),
            f'{r["validation"]["joint_change_pct"]:+.3f}%', f9_report._worst(r["validation"]),
            "<br>".join(r["failures"]) or "Pass") for r in ranking))

    table("Landmarks and tangent limits",
          ("Fit", "Independent", "Tangent", "Tone shadows", "Tone mids", "Tone peak", "Toning shadows",
           "Toning low mids", "Toning mids", "Toning peak", "Transition", "Black fade", "Saturation pivot"),
          ((r["code"], r["constants"], f'±{r["tangent"]}',
            *(f'{r["grid"][i]:.6g}' for i in (0, 1, 7, 2, 3, 4, 8, 5, 6, 10))) for r in ranking),
          "Tone and Toning values are EV relative to 203 nits. Shadow Slope Transition and Black fade use Jₐ. "
          "S variants share the two peaks. I variants place them independently.")
    for part, label in (("holdout", "256 holdout"), ("validation", "512 validation")):
        table(f"{label} by training and scoring weights",
              ("Fit", "Photo", "Uniform", "Photo → uniform", "Uniform → photo", "Open", "Display"),
              ((r["code"], *(f'{r[part][a][b]["mean_change_pct"]:+.3f}%'
                             for a, b in (("photo", "photo"), ("uniform", "uniform"),
                                          ("photo", "uniform"), ("uniform", "photo"))),
                *(f'{r[part]["mode_change_pct"][m]:+.3f}%' for m in ("xyz", "aces"))) for r in ranking))
        table(f"{label} raw errors averaged over grades",
              ("Fit", "Combined ΔE²", "Photo ΔE²", "Mean ΔE", "P95 ΔE", "Uniform ΔE²", "Mean ΔE", "P95 ΔE"),
              ((r["code"], f'{r[part]["mean_delta_e_squared"]:.5f}',
                *(f'{r[part][w][w][k]:.5f}' for w in run.OBJECTIVES for k in ("loss", "mean_delta_e", "p95_delta_e")))
               for r in ranking))

    table("512 signed AP1 contributions",
          ("Fit", "Weight", "Signed", "Other", "Signed pp", "Other pp", "Excluding signed AP1"),
          ((r["code"], w, f'{v["signed"]:.5f}', f'{v["other"]:.5f}', f'{v["signed_pp"]:+.3f}',
            f'{v["other_pp"]:+.3f}', "—" if v["other_change_pct"] is None else f'{v["other_change_pct"]:+.3f}%')
           for r in ranking for w, v in r["regions"].items()),
          "Signed AP1 and other contributions sum to raw 512 ΔE². Percentage points sum to the relative change. "
          "The last column recomputes the relative change over all remaining regions as a diagnostic only.")

    table("Paired changes", ("Comparison", "Fit", "Compared with", "256 holdout", "512 validation"),
          ((c["kind"], c["code"], c["other"], f'{c["holdout"]:+.3f}%', f'{c["validation"]:+.3f}%')
           for c in data["comparisons"]),
          "Each change compares the first fit against the second. Tangent comparisons keep the same grid. "
          "A wider range needs at least a 0.5% reduction against ±2 on both charts. The ±4 versus ±3 comparison "
          "is diagnostic. Highlight comparisons use independently optimized layouts at the same tangent range.")

    table("Estimated work per pixel",
          ("Fit", "CPU display", "GPU display", "CPU open round trip", "GPU open round trip", "Mean savings"),
          ((r["code"], *(f'{v["cost"]:g}' for v in r["views"].values()), f'{r["mean_savings_pct"]:+.2f}%')
           for r in ranking))
    table("Open round trips on the 256 chart",
          ("Fit", "Analytic inverse", "Rows tested", "Failures", "Maximum error"),
          (_numerical(data, r["code"]) for r in ranking))
    table("Convergence at 64 starts and 1,500 iterations per fit",
          ("Fit", "Wins after 32 starts", "Training gain", "At cap", "Mean steps", "Slider hits", "Tangent hits"),
          ((r["code"], c["extra_wins"], f'{c["mean_gain_pct"]:+.3f}%', f'{c["at_limit"]} / {c["starts"]}',
            f'{c["iterations"]:.1f}', sum(c["hits"].values()), c["hits"].get("tone_tangent_stops", 0))
           for r in ranking for c in (r["convergence"],)))

    lines.extend(["## Search record", "",
                  "For each layout, eight 350-step seeds supplied two refinements of up to 2,400 steps. "
                  "The 32-start comparison used 750 steps and the 256 chart only. Repeated designs share a refit.", ""])
    for name, code in data["aliases"].items():
        lines.append(f"- {name} used {code}.")
    for r in data["rejected"]:
        limits = ", ".join(r["boundaries"])
        lines.append(f'- {r["name"]} excluded for {r["reason"]}' + (f" ({limits})." if limits else "."))
    if data["short"]:
        lines.append("")
        table("Shortlist at 32 starts", ("Fit", "256 holdout", "256 worst", "Minimum work savings"),
              ((r["code"], f'{r["change"]:+.3f}%', f'{r["worst"]:+.3f}%', f'{r["savings"]:+.2f}%')
               for r in data["short"]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selection", "scores", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    selection = run.read(args.selection)
    data = summarize(selection, *f9_collect.collect(selection, args.scores, "final"))
    run.save(args.output_dir, data, "report.json")
    run.save(args.output_dir, selected(data), "selected.json")
    run.save(args.output_dir, leaders(data), "leaders.json")
    (args.output_dir / "summary.md").write_text(markdown(data))


if __name__ == "__main__":
    main()
