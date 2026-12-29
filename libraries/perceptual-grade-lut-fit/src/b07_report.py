"""Apply B07's joint control budget to frozen results and publish an offline comparison."""
import argparse
from functools import partial
import math
import os
from pathlib import Path
from statistics import median

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b06_report, b07_adaptive, b07_audit, b07_model as model
from . import b07_screen, b07_search, b07_view
from .b06_report import percent


def _loss(item):
    return item["scores"]["holdout"]["joint_change_pct"]


def reasons(item, strength):
    """Return every failed gate. Apply stop budgets once to the union of both sliders."""
    a = item["audit"]
    s = a["shadow"]
    failed = []
    if item["effective_design"]["shadow_id"] in ("off", "current"):
        failed.append("comparison only")
    if not item["reset"]["passed"]:
        failed.append("reset failed")
    if item["passed_fits"] != 18:
        failed.append(f'{18 - item["passed_fits"]} failed checks')
    if not _loss(item) <= 10.:
        failed.append("holdout exceeds +10%")
    for field, label, cap in (("exact", "exact", 2), ("near", "near", 4),
                              ("starts_exact", "exact across starts", 4), ("repeats", "repeated", 1),
                              ("other_flags", "other flags", 34)):
        if s[field] > cap:
            failed.append(f'{s[field]} {label} > {cap}')
    if a["pressure"] >= 44:
        failed.append(f'{a["pressure"]} total flags ≥ 44')
    for field, label in (("overlap", "Input Shadows overlap"), ("mutual", "mutual overlap")):
        if not s[field] <= .9:
            failed.append(f'{label} {s[field]:.4f} > 0.90')
    if s["per_control"] and not s["strength"] >= strength:
        failed.append(f'weakest response {s["strength"]:.4f} < {strength:.4f}')
    return failed


def ranking(models, reference):
    strength = .25 * models[reference]["audit"]["shadow"]["strength"]
    if not math.isfinite(strength) or strength <= 0.:
        raise ValueError("Invalid B06 reference strength")
    for m in models.values():
        m["reasons"] = reasons(m, strength)
        m["eligible"] = not m["reasons"]
    eligible = [k for k, m in models.items() if m["eligible"]]
    singles = [k for k in eligible if len(models[k]["audit"]["shadow"]["per_control"]) == 1]

    def ergonomics(code):
        item = models[code]
        a = item["audit"]
        s = a["shadow"]
        return (a["pressure"], max(s["overlap"], s["mutual"]), -a["predictability"],
                len(s["per_control"]), _loss(item), code)

    def accuracy(code):
        return _loss(models[code]), code

    return dict(minimum_strength=strength, best=min(eligible, key=accuracy, default=None),
                ergonomic=min(eligible, key=ergonomics, default=None),
                simpler=min(singles, key=ergonomics, default=None),
                ranking=sorted(models, key=lambda k: (not models[k]["eligible"], accuracy(k))))


def summarize(rounds, archive, history):
    chart = archive["chart"]
    if (not chart or not archive["validation_chart"] or chart == archive["validation_chart"]
            or history["chart"] != chart or len(rounds) not in (1, 2)):
        raise ValueError("Unexpected B07 archive")
    prior = b07_screen.reference(archive, chart)
    selection = dict(chart=chart, screen=[], placements=[], next=[])
    rows = []
    for i, (batch, replays) in enumerate(rounds):
        proposals = b07_adaptive.proposals(rounds[0][0]) if i else None
        finalists = b07_search.shortlist(batch["screen"], proposals)
        if (batch != b07_search.selection(finalists, batch["placements"]) or batch["chart"] != chart
                or len(replays) != len(batch["next"])):
            raise ValueError("B07 finalists differ from training selection")
        for k in ("screen", "placements", "next"):
            selection[k].extend(batch[k])
        rows.extend(replays)
    reference = archive["best"]
    entries, targets = b06_report.collect(selection, rows, archive, history, prior, model)
    models = {code: b06_report.metrics(code, design, reset, targets, reference, model=model, domain=model.Domain,
                                       audit_summary=partial(b07_audit.summary, design=design))
              for code, (design, reset) in entries.items()}
    verdict = ranking(models, reference)
    if len(rounds) > 1 and any(models[r["code"]]["eligible"] for r in rounds[0][0]["next"]):
        raise ValueError("A second B07 round was unnecessary")
    return dict(chart=chart, validation_chart=archive["validation_chart"], rounds=len(rounds),
                budget=model.BUDGET, selection=selection, targets=targets, models=models,
                reference=reference, baseline=model.Design().key, **verdict)


def _details(data, code):
    item = data["models"][code]
    s = item["audit"]["shadow"]
    controls = {}
    for target in data["targets"].values():
        for fit in target["orders"][code].values():
            for name, cell in fit["audit"]["controls"].items():
                controls.setdefault(name, []).append(cell)
    lines = ["", f"### {code}", "",
             "| Control | Low / high | Near | Blocked | Flags | Median holdout cost at flagged stops |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, cells in sorted(controls.items()):
        flags = [r for r in cells if r["problematic"]]
        if not flags and name not in s["per_control"]:
            continue
        costs = [r["inward"]["holdout_pct"] for r in flags if r["inward"]]
        low, high = (sum(r["exact"] and (r["unit"] < .5) == lo for r in cells) for lo in (True, False))
        lines.append(f'| {name} | {low} / {high} | {sum(r["near"] for r in cells)} | '
                     f'{sum(r["constrained"] for r in cells)} | {len(flags)} | '
                     f'{percent(median(costs) if costs else None)} |')
    lines.extend(["", "| Shadow slider | Min / median / max setting | Median remaining response ↓ / ↑ | "
                  "Reset / fitted RMS | Input Shadows overlap |", "|---|---:|---:|---:|---:|"])
    for name, row in s["per_control"].items():
        cells = controls[name]
        values = [r["value"] for r in cells]
        down, up = (median(r["effective_travel"][i] for r in cells) for i in (0, 1))
        lines.append(f'| {name} | {min(values):.4f} / {median(values):.4f} / {max(values):.4f} | '
                     f'{down:.2%} / {up:.2%} | {row["strength_reset"]:.4f} / {row["strength"]:.4f} | '
                     f'{row["overlap"]:.4f} |')
    lines.extend(["", "| Landmark | Value | Neutral nits |", "|---|---:|---:|"])
    for name, row in item["landmarks"].items():
        lines.append(f'| {name} | {row["value"]} | {row.get("nits", "—")} |')
    return lines


def summary(data):
    models = data["models"]
    codes = data["ranking"]
    lines = ["# B07 · Shadow Contrast", "",
             f'{data["rounds"]} search round(s), {len(data["selection"]["screen"])} training screens, '
             f'{len(codes) - 3} redesigns tested against {data["reference"]}. '
             "Each model has 18 independent grade and weighting fits, with two starts of at most 60 steps. "
             "These results are provisional. All fitted landmarks remain continuous.", ""]
    for label, key in (("Ergonomic choice", "ergonomic"), ("Lowest error", "best"), ("Single slider", "simpler")):
        lines.append(f'- **{label}** · {data[key] or "No eligible redesign"}')
    lines.extend(["", "## Matched results", "",
                  "Changes average 18 individual modCAM16 UCS ΔE² ratios against the archived B06 winner. "
                  "Negative values mean less error. Holdout may rise at most 10%. The independent 512 chart "
                  "has no vote. All checks and reset must pass. Fresh S0 and the off switch are diagnostics.",
                  "", "| Code | Holdout | 512 | Holdout wins | vs A02-1000 | Open / display | Fitted constants | Checks | Decision |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for code in codes:
        m = models[code]
        decision = ", ".join(m["reasons"]) or "Eligible"
        c = m["controls"]
        lines.append(f'| {code} | {percent(_loss(m))} | {percent(m["scores"]["validation"]["joint_change_pct"])} | '
                     f'{m["scores"]["holdout"]["improved"]} | {percent(m["comparisons"][b06_report.A02]["holdout"])} | '
                     f'{c["xyz"]} / {c["aces"]} | {m["constants"]} | {m["passed_fits"]}/18 | {decision} |')
    lines.extend(["", "## Shared shadow budget", "",
                  "Both sliders combined may have two exact stops and four near stops, inclusive. Near means "
                  "within the outer 5% by slider position or remaining response. Response integrates RMS changes "
                  "over 65 positions on 257 neutral rays from −16 to 0 EV relative to 203 nits, before Black Level. "
                  "All 36 starts together may have four exact stops, with at most one same-end repeat. "
                  "Exact means within one millionth of a slider endpoint.", "",
                  "| Code | Exact | Nominal near | Effective near | Either near | Starts exact / near | Repeats | Other flags | Total flags |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for code in codes:
        a = models[code]["audit"]
        s = a["shadow"]
        lines.append(f'| {code} | {s["exact"]} | {s["nominal_near"]} | {s["effective_near"]} | {s["near"]} | '
                     f'{s["starts_exact"]} / {s["starts_near"]} | {s["repeats"]} | {s["other_flags"]} | {a["pressure"]} |')
    lines.extend(["", "Total flags must fall below 44 and all controls other than the shadow sliders must "
                  "have at most 34. Flags include blocked independent travel and exclude neutral and inactive stops. "
                  "Eligible designs rank by fewer flags, lower overlap, higher predictability, fewer sliders "
                  "and finally lower error. The single-slider pick uses the same order.", "",
                  "## Independence and response", "",
                  "Mean absolute cosine with Input Shadows and between paired sliders must stay at or below 0.90. "
                  "The table shows the largest mean for a pair. The weakest slider’s median full-range endpoint "
                  f'separation must reach {data["minimum_strength"]:.5f} H–K RMS, a quarter of B06. '
                  "Predictability combines direction, localization and consistency on small edits. "
                  "It approximates how a control feels.", "",
                  "| Code | Input Shadows | Mutual | Weakest RMS | Predictability | Fitted geometry fractions | Placement bounds |",
                  "|---|---:|---:|---:|---:|---|---|"])
    bounds = {p["code"]: p["boundaries"] for p in data["selection"]["placements"]}
    for code in codes:
        m = models[code]
        a = m["audit"]
        s = a["shadow"]
        geometry = m["effective_design"]["geometry_values"]
        lines.append(f'| {code} | {s["overlap"]:.4f} | {s["mutual"]:.4f} | {s["strength"]:.4f} | '
                     f'{a["predictability"]:.2%} | {geometry or "—"} | {", ".join(bounds.get(code, [])) or "—"} |')
    lines.extend(["", "## Stability", "",
                  "Each start is compared to the same start on B06, with feasible reset available. "
                  "Inflections are counted inside the four Tone intervals. The separate single-bow "
                  "checks use the independently fitted saturation intervals.", "",
                  "| Code | Start 0 only | Start 1 only | Step cap | Rejected starts | Worst open error | Inflections |",
                  "|---|---:|---:|---:|---:|---:|---|"])
    for code in codes:
        m = models[code]
        start = m["single_start_pct"]
        lines.append(f'| {code} | {percent(start[0])} | {percent(start[1])} | {m["at_cap"]}/36 | '
                     f'{m["feasibility"]["rejected"]} | {m["stages"]["open_roundtrip"]["max_error"]} | '
                     f'{m["shape"]["tone_inflections"]} |')
    lines.extend(["", "## Where the controls stop", "",
                  "Low and high count exact stops. Blocked counts interior limits imposed by neighboring settings. "
                  "Inward cost measures the effect of moving up to 5% inward with other settings fixed. "
                  "Positive values mean the limit helped the fit."])
    focus = [data[k] for k in ("ergonomic", "best", "simpler") if data[k]]
    if not focus:
        misses = [k for k in codes if models[k]["effective_design"]["shadow_id"] not in ("current", "off")]
        focus = sorted(misses, key=lambda k: (len(models[k]["reasons"]), _loss(models[k])))[:3]
    for code in dict.fromkeys([data["reference"], *focus]):
        lines.extend(_details(data, code))
    lines.extend(["", "## Training screens", "",
                  "Training ratios use A02-1000 as denominator. Refinement uses the complete training set. "
                  "These isolated Tone probes only guide selection. Final overlap uses the full Grade.", "",
                  "| Code | Ratio | Flags | Exact | Near | RMS | Overlap | Refined ratio |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    refined = {p["code"]: p["ratio"] for p in data["selection"]["placements"]}
    for row in data["selection"]["screen"]:
        s = row["limits"]["shadow"]
        code = row["code"]
        last = f"{refined[code]:.6f}" if code in refined else "—"
        lines.append(f'| {code} | {row["ratio"]:.6f} | {row["limits"]["pressure"]} | {s["exact"]} | '
                     f'{s["near"]} | {s["strength"]:.4f} | {s["overlap"]:.4f} | {last} |')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "archive", "history", "report", "photos"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    for key in ("selection", "rows", "preview"):
        parser.add_argument("--" + key, type=Path, action="append")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=4)
    args = parser.parse_args()
    run.pin(args.index, args.lanes)
    if args.report:
        data = run.read(args.report)
        if args.photos:
            run.save(args.output_dir, b07_view.previews(data, args.photos, args.index, args.lanes))
        elif args.preview:
            run.save(args.output_dir, data, "report.json")
            (args.output_dir / "summary.md").write_text(summary(data), encoding="utf-8")
            html = b07_view.render(data, [run.read(p) for p in args.preview])
            (args.output_dir / "index.html").write_text(html, encoding="utf-8")
        else:
            run.save(args.output_dir, data["best"] is None)
    else:
        rounds = []
        for path, folder in zip(args.selection, args.rows, strict=True):
            batch = run.read(path)
            rounds.append((batch, [run.read(folder / f"{i}.json") for i in range(len(batch["next"]))]))
        run.save(args.output_dir, summarize(rounds, run.read(args.archive), run.read(args.history)))


if __name__ == "__main__":
    main()
