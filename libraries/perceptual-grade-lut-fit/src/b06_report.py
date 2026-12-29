"""Compare B06 controls on held-out colors, including the cost of keeping editable headroom."""
import argparse
from collections import Counter
import os
from pathlib import Path
from statistics import fmean, median

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import a02_validation, alt_order_run as run, b01_report, b02_report, b03_report, b05_diagnostics
from . import b05_model, b06_audit, b06_model as model, b06_screen, b06_search, b06_view
from .a02_highlights import CODE as A02

B04 = b05_diagnostics.ORIGINAL
SPLITS = ("fit", "holdout", "validation")
ALLOWANCE = 5.


def ranking(models):
    """Compare loss ratios on the same 18 pairs. No validation values enter the selection."""
    def loss(code):
        return models[code]["scores"]["holdout"]["joint_change_pct"]

    def ergonomics(code):
        item = models[code]
        a = item["audit"]
        return a["pressure"], a["problematic"], -a["predictability"], item["count"], loss(code), code

    passing = [c for c, m in models.items() if m["passed_fits"] == 18 and m["reset"]["passed"]]
    eligible = [c for c in passing if loss(c) <= ALLOWANCE]
    for code, item in models.items():
        item["eligible"] = code in eligible
    return dict(best=min(passing, key=loss, default=None),
                ergonomic=min(eligible, key=ergonomics, default=None),
                simpler=min(eligible, key=lambda c: (models[c]["count"], ergonomics(c)), default=None),
                ranking=sorted(models, key=lambda c: (c not in passing, loss(c), c)))


def merge(selection, rows, archive, history):
    reference = archive["best"]
    chart = archive["chart"]
    validation = archive["validation_chart"]
    prior = b05_model.Design.read(archive["models"][reference]["effective_design"])
    if (not chart or not validation or chart == validation or chart != selection["chart"]
            or history["chart"] != chart or tuple(archive["budget"]) != model.BUDGET
            or len(rows) != model.LANES or prior.response != 2 or prior.geometry != 0 or prior.spacing != 5):
        raise ValueError("Mismatched B06 archive")
    design = model.Design(locations=prior.locations, saturation=prior.saturation)
    return collect(selection, rows, archive, history, design, model)


def collect(selection, rows, archive, history, prior, model):
    """Match a frozen portfolio to the archived chart, grades and audit."""
    reference = archive["best"]
    chart = archive["chart"]
    validation = archive["validation_chart"]
    labels = ("mode", "validation_retained", "validation_sha256")
    targets = {}
    for grade, row in archive["targets"].items():
        orders = {code: row["orders"][code] for code in (A02, B04, reference)}
        for w, fit in orders[reference].items():
            fit["audit"] = history["grade_audits"][grade][w]
        targets[grade] = dict({k: row[k] for k in labels}, orders=orders)
    if sorted(t["mode"] for t in targets.values()) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected all nine grades")
    entries = {}
    for i, row in enumerate(rows):
        code, design, _ = model.entry(selection, i)
        if (row["code"] != code or row["design"] != design.fields() or code in entries
                or (row["chart"], row["validation_chart"]) != (chart, validation)
                or tuple(row["budget"]) != model.BUDGET or row["targets"].keys() != targets.keys()):
            raise ValueError(f"Incorrect replay for {code}")
        entries[code] = design, row["reset"]
        for grade, t in targets.items():
            result = row["targets"][grade]
            if any(result[k] != t[k] for k in labels):
                raise ValueError("Validation grade mismatch")
            t["orders"][code] = result["values"]
    entries[reference] = (prior, archive["models"][reference]["reset"])
    return entries, targets


def operating_points(fits, controls):
    """Aggregate actual one-control edits. Do not let an inactive endpoint dilute sensitivity."""
    results = {}
    for name in controls:
        cells = [fit["audit"]["controls"][name] for fit in fits]
        repeated = 0
        for fit in fits:
            starts = [trial["controls"][name] for trial in fit["audit"]["starts"]]
            ends = Counter(r["unit"] < .5 for r in starts if r["exact"])
            repeated += max(ends.values(), default=0) >= 2
        hits = [r for r in cells if r["exact"]]
        costs = [r["inward"] for r in hits if r.get("inward")]
        shifts = [p["holdout_pct"] for p in costs]
        overlaps = [r["fitted"]["overlap"] for r in cells]
        partner, n = Counter(r["control"] for r in overlaps).most_common(1)[0]
        results[name] = dict(
            negative=sum(r["value"] < 0. for r in cells), low=sum(r["unit"] < .5 for r in hits),
            high=sum(r["unit"] >= .5 for r in hits), repeated=repeated, n_inward=len(costs),
            inward_train=median(r["train_pct"] for r in costs) if costs else None,
            inward_holdout=median(shifts) if shifts else None, improved=sum(x < 0. for x in shifts),
            overlap=partner, frequency=n, mean_overlap=fmean(r["amount"] for r in overlaps),
            rms={k: median(r[k]["rms"] for r in cells) for k in ("reset", "fitted")})
    return results


def metrics(code, design, reset, targets, reference, *, model=model, domain=b06_screen.Domain,
            audit_summary=b06_audit.summary, budget=None):
    starts, steps = model.BUDGET if budget is None else budget
    fits, rows = [], []
    for grade, t in targets.items():
        expected = {*a02_validation.STAGES, "color"}
        if t["mode"] == "aces":
            expected.add("output")
        for w in run.OBJECTIVES:
            f = t["orders"][code][w]
            if (set(f["screens"]) != expected or sorted(s["start"] for s in f["starts"]) != list(range(starts))
                    or any(s["iterations"] > steps for s in f["starts"])
                    or not f["screens"]["open_roundtrip"]["analytic_outside_tone"]
                    or f["passed"] != (all(s["passed"] for s in f["screens"].values())
                                       and f["profile"]["passed"] and f["diagnostics"]["passed"])):
                raise ValueError(f"Inconsistent checks for {code} / {grade} / {w}")
            fits.append(f)
            rows.append((grade, w, f["profile"]))
    audit = audit_summary(f["audit"] for f in fits)
    names = [design.names()[i] for i in model.controls(design)]
    actual = b05_diagnostics.envelope(rows) if all(r["passed"] for _, _, r in rows) else None
    def single(t, key, w, index):
        scores = t["orders"][key][w]["sensitivity"]
        record = scores["omit"][1 - index] if starts == 2 else scores["single"][index]
        return record["holdout"]

    singles = [100. * fmean(single(t, code, w, i) / single(t, reference, w, i) - 1.
                            for t in targets.values() for w in run.OBJECTIVES) for i in range(starts)]
    return dict(effective_design=design.fields(), landmarks=b03_report.landmarks(design),
                constants=len(domain(design).unit()), count=len(names),
                controls={m: int(design.mask(m).sum()) for m in ("xyz", "aces")},
                audit=audit, impact=operating_points(fits, names), reset=reset,
                scores={k: b01_report._scores(targets, code, reference, k) for k in SPLITS},
                comparisons={key: {k: b01_report._scores(targets, code, key, k)["joint_change_pct"]
                                   for k in SPLITS} for key in (A02, B04)},
                single_start_pct=singles, passed_fits=sum(f["passed"] for f in fits),
                at_cap=sum(s["iterations"] == steps for f in fits for s in f["starts"]),
                feasibility=b03_report._feasibility(fits), stages=b02_report._stages(fits),
                shape=b03_report._shape(fits, design), fitted=actual)


def summarize(selection, rows, archive, history):
    reference = archive["best"]
    singles = [r for r in selection["screen"] if tuple(r["spec"]) in b06_screen.SINGLES]
    cross = [r for r in selection["screen"] if tuple(r["spec"]) not in b06_screen.SINGLES]
    finalists = b06_search.shortlist(singles, cross)
    if selection != b06_search.selection(dict(chart=selection["chart"], **finalists), selection["placements"]):
        raise ValueError("B06 shortlist diverges from training screen")
    entries, targets = merge(selection, rows, archive, history)
    models = {key: metrics(key, d, reset, targets, reference) for key, (d, reset) in entries.items()}
    return dict(chart=selection["chart"], validation_chart=archive["validation_chart"],
                selection=selection, budget=model.BUDGET, baseline=model.Design().key, reference=reference,
                targets=targets, models=models, **ranking(models))


def percent(x):
    return "—" if x is None else f"{x:+.3f}%"


def summary(data):
    models = data["models"]
    codes = data["ranking"]
    lines = ["# B06 · Tone and Appearance", "",
             "Provisional results from two local starts of up to 60 steps per grade and weighting. "
             "A negative percentage means lower modCAM16 UCS ΔE². Each of the 18 pairs contributes equally. "
             "The reference is the archived B05 winner. All fitted landmarks remain continuous.", ""]
    for key, heading in (("best", "Accuracy"), ("ergonomic", "Ergonomics"), ("simpler", "Simplicity")):
        lines.append(f"- **{heading}** · {data[key] or 'No passing design'}")
    lines.extend(["", "Ergonomics and simplicity require all checks and at most 5% higher paired holdout loss. "
                  "Ergonomics minimizes flagged limits across all panels, then in Tone and Appearance, "
                  "then favors predictable edits, fewer controls and lower error. Simplicity puts the control "
                  "count first. Validation never selects. The archive can retain its title.", "",
                  "## Matched results", "",
                  "| Design | Scope | Open / display | Constants | Passed | Holdout | 512 | Wins | vs A02 | vs B04 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for code in codes:
        m = models[code]
        h = m["scores"]["holdout"]
        c = m["controls"]
        lines.append(f'| {code} | {m["count"]} | {c["xyz"]} / {c["aces"]} | {m["constants"]} | '
                     f'{m["passed_fits"]}/18 | {percent(h["joint_change_pct"])} | '
                     f'{percent(m["scores"]["validation"]["joint_change_pct"])} | {h["improved"]} | '
                     f'{percent(m["comparisons"][A02]["holdout"])} | {percent(m["comparisons"][B04]["holdout"])} |')
    lines.extend(["", "The last two columns use A02-1000 and B04-T12-G2-R0 directly as holdout denominators.",
                  "", "## Control travel", "",
                  "Exact covers the outer millionth of normalized travel. Near excludes exact and covers the outer 5%. "
                  "Flags exclude neutral and inactive stops and include reaching a previous physical limit after widening. "
                  "Other covers active limits in Linear, Warp, Toning and Output. Predictability measures local "
                  "direction, locality and agreement between short edits. It is a proxy for operator experience.", "",
                  "| Design | Exact | Near | Old limit | Scoped flags | Other | Total | Predictability | Exact across 36 starts |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for code in codes:
        a = models[code]["audit"]
        lines.append(f'| {code} | {a["exact"]} | {a["near"]-a["exact"]} | {a["old_limit"]} | {a["problematic"]} | '
                     f'{a["transferred"]} | {a["pressure"]} | {a["predictability"]:.3%} | {a["starts"]["exact"]} |')
    lines.extend(["", "## Stability and shape", "",
                  "Single-start comparisons use the same start and feasible reset on each side. Peak curvature "
                  "uses the three plotted saturation guides. Inflections count bends strictly inside each Tone "
                  "interval. Each independently fitted saturation half has its own one-bow test.", "",
                  "| Design | Only start 0 | Only start 1 | At step cap | Rejected | Worst open error | Peak curvature | Tone inflections |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"])
    for code in codes:
        m = models[code]
        curvature = f'{m["fitted"]["max_curvature"]:.2f}' if m["fitted"] else "—"
        lines.append(f'| {code} | {percent(m["single_start_pct"][0])} | {percent(m["single_start_pct"][1])} | '
                     f'{m["at_cap"]}/36 | {m["feasibility"]["rejected"]} | {m["stages"]["open_roundtrip"]["max_error"]} | '
                     f'{curvature} | {m["shape"]["tone_inflections"]} |')
    lines.extend(["", "## Editing the chosen fits", "",
                  "Move a control up to 5% inward at an exact stop and leave every other physical control fixed. "
                  "Positive median costs mean the stopped value helped. Repeat counts fits where both starts "
                  "reached the same stop, including rejected starts. Overlap gives the most frequent closest "
                  "control and the mean strongest local cosine across all 18 fits.", ""])
    for code in dict.fromkeys(data[k] for k in ("reference", "best", "ergonomic", "simpler") if data[k]):
        m = models[code]
        lines.extend([f"### {code}", "",
                      "| Control | Low | High | Repeat | Train cost | Holdout cost | Improved | Closest | Overlap |",
                      "|---|---:|---:|---:|---:|---:|---:|---|---:|"])
        for name, row in m["impact"].items():
            lines.append(f'| {name} | {row["low"]} | {row["high"]} | {row["repeated"]} | {percent(row["inward_train"])} | '
                         f'{percent(row["inward_holdout"])} | {row["improved"]}/{row["n_inward"]} | '
                         f'{row["overlap"] or "—"} | {row["mean_overlap"]:.3f} |')
        lines.extend(["", "Continuous landmarks are in neutral Jₐ or normalized plot units. "
                      "The pivot is a reset value when adjustable. The Black cap is derived.", "",
                      "| Landmark | Value | Nits |", "|---|---:|---:|"])
        for name, r in m["landmarks"].items():
            lines.append(f'| {name} | {r["value"]} | {r.get("nits", "—")} |')
        lines.append("")
    lines.extend(["## Other panels at the stops", "",
                  "The counts below include inactive and neutral endpoints. The flags column excludes both.",
                  "", "| Design | Control | Exact | Flags | Median holdout cost |",
                  "|---|---|---:|---:|---:|"])
    for code in dict.fromkeys(data[k] for k in ("reference", "best", "ergonomic", "simpler") if data[k]):
        grouped = {}
        for target in data["targets"].values():
            for fit in target["orders"][code].values():
                for name, cell in fit["audit"]["controls"].items():
                    if cell["scope"] not in b06_audit.SCOPES and cell["exact"]:
                        grouped.setdefault(name, []).append(cell)
        for name, cells in sorted(grouped.items()):
            costs = [c["inward"]["holdout_pct"] for c in cells if c["inward"]]
            flags = sum(c["problematic"] for c in cells)
            lines.append(f'| {code} | {name} | {len(cells)} | {flags} | {percent(median(costs) if costs else None)} |')
    lines.extend(["", "## All screens", "", "Full training ratios after 30 sampled steps use the archived full-budget "
                  "A02-1000 training denominators. These fits initialize landmark refinement only. "
                  "Flag counts include widened limits. Curvature uses the same .225 midpoint displacement "
                  "to isolate spacing. The 27 crossed designs reuse seven measured screens.", "",
                  "| Design | Ratio | Scoped | Other | Standard curvature | Refined |", "|---|---:|---:|---:|---:|---|"])
    for row in data["selection"]["screen"]:
        a = row["limits"]
        lines.append(f'| {row["code"]} | {row["ratio"]:.6f} | {a["problematic"]} | {a["transferred"]} | '
                     f'{row["curvature"]:.2f} | {"Yes" if row["code"] in models else ""} |')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "selection", "archive", "rows", "history", "photos"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run.pin(0, 4)
    rows = [run.read(args.rows / f"{i}.json") for i in range(model.LANES)]
    data = summarize(run.read(args.selection), rows, run.read(args.archive), run.read(args.history))
    run.save(args.output_dir, data, "report.json")
    (args.output_dir / "summary.md").write_text(summary(data), encoding="utf-8")
    (args.output_dir / "index.html").write_text(b06_view.render(data, args.photos), encoding="utf-8")


if __name__ == "__main__":
    main()
