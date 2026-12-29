"""Compare short and matched confirmation fits before committing to any rounding."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b06_report, b08_decision as decision, b08_metrics
from . import b08_model as model, b08_screen, b08_search, b08_shadow, b08_view
from .a02_highlights import A02_1000, CODE as A02
from .b06_report import percent


_LABELS = ("mode", "validation_retained", "validation_sha256")


def _add_replay(targets, row, code, design, archive, budget):
    if (row["code"] != code or row["design"] != design.fields()
            or row["chart"] != archive["chart"] or row["validation_chart"] != archive["validation_chart"]
            or tuple(row["budget"]) != budget or row["targets"].keys() != targets.keys()):
        raise ValueError(f"Mismatched B08 replay for {code}")
    for grade, t in targets.items():
        value = row["targets"][grade]
        if (code in t["orders"] or any(t[k] != value[k] for k in _LABELS)
                or set(value["values"]) != set(run.OBJECTIVES)):
            raise ValueError(f"Duplicate or mismatched B08 grade or profile for {code}")
        t["orders"][code] = value["values"]


def _references(archive, budget, a02):
    """The B07 archive only contains the two-start A02 and B04 refits."""
    if (budget == model.budget(2)) != (a02 is None):
        raise ValueError("Expected a separate A02 replay only for B08 confirmation")
    codes = (A02, b06_report.B04) if a02 is None else (b06_report.B04,)
    targets = {}
    for name, old in archive["targets"].items():
        orders = {code: old["orders"][code] for code in codes}
        targets[name] = dict({k: old[k] for k in _LABELS}, orders=orders)
    if a02 is not None:
        _add_replay(targets, a02, A02, A02_1000, archive, budget)
    starts, limit = budget
    for row in targets.values():
        pair = row["orders"][A02]
        if (set(pair) != set(run.OBJECTIVES)
                or any(sorted(s["start"] for s in f["starts"]) != list(range(starts))
                       or any(not 0 <= s["iterations"] <= limit for s in f["starts"]) for f in pair.values())):
            raise ValueError("Mismatched A02 starts or step limit")
    return targets


def collect(selection, rows, archive, budget, a02=None):
    """Require the complete frozen grade set and check provenance before comparing errors."""
    chart, validation = archive["chart"], archive["validation_chart"]
    if (not chart or not validation or chart == validation or selection["chart"] != chart
            or len(rows) != len(selection["next"])):
        raise ValueError("Incomplete B08 replay")
    prior = b08_screen.reference(archive, chart)
    if selection["next"][0] != dict(code=prior.key, design=prior.fields()):
        raise ValueError("The matched reference must use the original S3 geometry")
    targets = _references(archive, budget, a02)
    models = {}
    for i, row in enumerate(rows):
        code, design, _ = model.entry(selection, i)
        _add_replay(targets, row, code, design, archive, budget)
        item = b08_metrics.metrics(code, design, row["reset"], targets, prior.key, budget)
        item["geometry"] = decision.geometry(design)
        models[code] = item
    return dict(chart=chart, validation_chart=validation, models=models, targets=targets,
                comparison_budgets={A02: budget, b06_report.B04: model.budget(2)},
                a02_passed=sum(f["passed"] for t in targets.values() for f in t["orders"][A02].values()),
                reference=prior.key, budget=budget, **decision.ranking(models, prior.key, budget[0]))


def summarize(archive, selection, rows, constants, confirmation=None, long_rows=None, a02=None):
    prior = b08_screen.reference(archive, selection["chart"])
    finalists = b08_search.shortlist(selection["screen"], prior)
    if (selection != b08_search.selection(finalists, selection["placements"])
            or constants["chart"] != selection["chart"] or constants["reference"] != b08_screen.PARENT
            or len(constants["constants"]) != 17):
        raise ValueError("B08 selection or constants no longer match the audited model")
    short = collect(selection, rows, archive, model.budget(2))
    if confirmation is None:
        data = short
    else:
        if confirmation != decision.confirmation(short):
            raise ValueError("Confirmation changed the short selection")
        data = collect(confirmation, long_rows, archive, model.budget(4), a02)
        data["short"] = {k: short[k] for k in ("budget", "models", "picks", "ranking", "comparison_budgets", "a02_passed")}
        data["confirmation"] = confirmation
    return dict(selection=selection, constants=constants, **data)


def shadow_probe(probes, results):
    """Reject stale probes, including a change in the independently selected constants."""
    models = results["short"]["models"]
    ref = model.Design.read(models[results["reference"]]["effective_design"])
    alt = model.Design.read(models[b08_shadow.CHALLENGER]["effective_design"])
    if len(probes) != 4:
        raise ValueError("Expected the complete two-by-two shadow comparison")
    for i, p in enumerate(probes):
        layout = b08_shadow.variant(ref, alt, i)
        if (p["grade"] != b08_shadow.GRADE or p["chart"] != results["chart"]
                or p["design"] != layout.fields() or p["base"] != layout.key
                or set(p["rows"]) != {"local_0", "local_1", "one_nit", "transfer"}):
            raise ValueError("Incorrect post-selection shadow diagnostic")
    return probes


def _shadow(lines, probes):
    lines.extend(["", "## Sensitivity to the starting point", "",
                  f'Photographic {b08_shadow.GRADE} had a large error increase in the short comparison. '
                  "Each row uses 60 steps. The two columns of the experiment are the original and new Shadows "
                  "destinations. All other constants come from the named layout. The first two starts repeat "
                  "the short fit. The third sets only the initial Input Shadows value to 1 nit. The fourth "
                  "starts from the archived S3 fit for this pair. These follow-up runs have no vote in selection.",
                  "", "| Other constants | EV below reset | Start | Initial nits | Final nits | Training ΔE² | "
                  "Holdout ΔE² | Feasible |", "|---|---:|---|---:|---:|---:|---:|---|"])
    for p in probes:
        for key, r in p["rows"].items():
            lines.append(f'| {p["base"]} | {p["headroom"]:.3f} | {key} | {r["initial_nits"]:.5f} | '
                         f'{r["nits"]:.5f} | {r["loss"]:.4f} | {r["holdout"]:.4f} | {r["feasible"]} |')


def _screens(lines, selection):
    placements = {r["code"]: r for r in selection["placements"]}
    lines.extend(["", "## Training screens", "",
                  "The first six rows repeat the original fitted geometry from three starts, with both "
                  "orders of choosing an endpoint and bend. R means the endpoint came first. "
                  "Training ratios divide by A02-1000 on the same rows and exclude geometry penalties. "
                  "Stops here count nominal positions only.", "",
                  "| Design | Training | Refined | High | Final width | Shadow EV | Regional stops | Peak |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in selection["screen"]:
        code = r["code"]
        p = r["proxy"]
        v = r["design"]["saturation"]
        refined = f'{placements[code]["ratio"]:.6f}' if code in placements else "—"
        lines.append(f'| {code} | {r["ratio"]:.6f} | {refined} | {v[-1]:.6f} | {v[-1]-v[-2]:.6f} | '
                     f'{p["headroom"]:.3f} | {p["exact"]} | {p["curvature"]:.2f} |')


def _audit(lines, audit):
    lines.extend(["", "## All 17 continuous S3 constants", "",
                  "Values and feasible limits hold neighboring constants fixed. Probe costs average 18 changes "
                  "in training error at the original normalized slider settings. Exposure probes move ¼ EV. "
                  "The transition and Black endpoint move 2.5 brightness units, the remaining fractions 0.025 "
                  "and the shadow pivot and width 0.05. An asterisk means the feasible limit shortened the step. "
                  "Near counts use the outer 5% of each feasible interval across the original ten B07 placements "
                  "or three comparable S3 placements. A collapsed interval counts at both ends.", "",
                  "| Constant | Value | Neutral nits | Feasible interval | Near low / high / total | Lower cost | Higher cost |",
                  "|---|---:|---:|---:|---:|---:|---:|"])

    def effect(row):
        return "—" if row is None else percent(row["change_pct"]) + ("*" if row["clipped"] else "")

    for name, r in audit["constants"].items():
        p = r["placements"]
        nits = f'{r["nits"]:.6g}' if "nits" in r else "—"
        lines.append(f'| {name} | {r["value"]:.9g} | {nits} | {r["lower"]:.7g}–{r["upper"]:.7g} | '
                     f'{p["near_low"]} / {p["near_high"]} / {p["count"]} | {effect(r["minus"])} | {effect(r["plus"])} |')
    lines.extend(["", "### Joint edits at fixed settings", "",
                  "| Probe | Changed values | Training change | Standard peak curvature |", "|---|---|---:|---:|",
                  f'| Original | — | 0% | {audit["curvature"]:.3f} |'])
    for key, p in audit["joint"].items():
        edits = ", ".join(f"{k} = {v:.6g}" for k, v in p["changes"].items())
        lines.append(f'| {key} | {edits} | {percent(p["change_pct"])} | {p["curvature"]:.3f} |')


def _results(lines, data, reference):
    starts, steps = data["budget"]
    lines.extend(["", f"## {starts} starts × {steps} steps", "",
                  f'Eligible picks · {", ".join(k + " · " + (v or "none") for k, v in data["picks"].items())}', "",
                  f'A02_1000 used the same {starts} starts and {steps}-step limit. '
                  f'{data["a02_passed"]}/18 A02 fits passed numerical checks. Wins count holdout improvements over S3.', "",
                  "| Code | Holdout vs S3 | 512 vs S3 | Wins | Holdout vs A02 | 512 vs A02 | Checks | Flags | Decision |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for k in data["ranking"]:
        m = data["models"][k]
        decision_text = ", ".join(m["reasons"]) or "Eligible"
        lines.append(f'| {k} | {percent(decision.loss(m))} | {percent(m["scores"]["validation"]["joint_change_pct"])} | '
                     f'{m["scores"]["holdout"]["improved"]}/18 | {percent(m["comparisons"][A02]["holdout"])} | '
                     f'{percent(m["comparisons"][A02]["validation"])} | '
                     f'{m["passed_fits"]}/18 | {m["audit"]["pressure"]} | {decision_text} |')
    lines.extend(["", "| Code | Regional exact / near | By position / response | Starts exact / near | Repeats | Other flags | "
                  "Shadow exact / near | Input Shadows overlap | Step cap |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for k in data["ranking"]:
        m = data["models"][k]
        r, s = m["audit"]["regional"], m["audit"]["shadow"]
        lines.append(f'| {k} | {r["exact"]} / {r["near"]} | {r["nominal_near"]} / {r["effective_near"]} | '
                     f'{r["starts_exact"]} / {r["starts_near"]} | {r["repeats"]} | {r["other_flags"]} | '
                     f'{s["exact"]} / {s["near"]} | {s["overlap"]:.3f} | {m["at_cap"]}/{18 * starts} |')
    lines.extend(["", "| Design | Free | Open / display | Input Shadows EV ↓ | Saturation levels | Last width | "
                  "Fitted / standard / full travel peak | Tone inflections |", "|---|---:|---:|---:|---|---:|---:|---|"])
    for k in data["ranking"]:
        m = data["models"][k]
        levels = m["effective_design"]["saturation"]
        points = ", ".join(f"{v:.5f}" for v in levels)
        actual = f'{m["fitted"]["max_curvature"]:.2f}' if m["fitted"] else "—"
        lines.append(f'| {k} | {m["constants"]} | {m["controls"]["xyz"]} / {m["controls"]["aces"]} | '
                     f'{m["headroom"]:.3f} | {points} | {levels[4]-levels[3]:.4f} | {actual} / '
                     f'{m["standardized"]["max_curvature"]:.2f} / {m["geometry"]["peak"]:.2f} | '
                     f'{m["shape"]["tone_inflections"]} |')
    lines.extend(["", "| Design | Holdout by single start | Holdout omitting one start | Failed starts | Worst open error |",
                  "|---|---|---|---:|---:|"])
    for k in data["ranking"]:
        m = data["models"][k]
        single = ", ".join(map(percent, m["single_start_pct"]))
        omitted = ", ".join(map(percent, m["omission_pct"]))
        lines.append(f'| {k} | {single} | {omitted} | {m["feasibility"]["rejected"]} | '
                     f'{m["stages"]["open_roundtrip"]["max_error"]} |')
    lines.extend(["", "The worst pair and the remaining 17 show how much one grade can move the mean. "
                  "All decisions use all 18 pairs.", "",
                  "| Design | Worst holdout pair | Pair change | Other 17 |", "|---|---|---:|---:|"])
    for k in data["ranking"]:
        if k == reference:
            continue
        holdout = data["models"][k]["scores"]["holdout"]
        changes = [(v, g, w) for w in run.OBJECTIVES for g, v in holdout[w][w]["changes_pct"].items()]
        worst, grade, weight = max(changes)
        rest = (sum(v for v, _, _ in changes) - worst) / (len(changes) - 1)
        lines.append(f'| {k} | {grade} · {weight} | {percent(worst)} | {percent(rest)} |')
    lines.extend(["", "| Design | Control | Low / high | Near | Same-end repeats | Median holdout cost of inward edit |",
                  "|---|---|---:|---:|---:|---:|"])
    for k in [reference, *(k for k in data["ranking"] if k != reference)]:
        m = data["models"][k]
        for group in ("regional", "shadow"):
            for control, item in m["audit"][group]["per_control"].items():
                p = m["impact"][control]
                lines.append(f'| {k} | {control} | {p["low"]} / {p["high"]} | {item["near"]} | {item["repeats"]} | '
                             f'{percent(p["inward_holdout"])} |')


def summary(data):
    lines = ["# B08 · Pre-rounding audit", "",
             "Each comparison uses the continuous S3 reference and the same optimization budget for every "
             "grade. Lower error is better. Changes average 18 paired modCAM16 UCS ΔE² ratios across nine grades "
             "under photographic and uniform weights. The independent 512 chart is descriptive only.",
             "", "The code A means an independently fitted highlight bend. C centers it. F uses the entire shadow interval and V "
             "fits its width. Q and O choose a quadratic or odds response for shadows and highlights in order. "
             "X adds a movable crossover. b selects the shadow compensation and r is the soft reset travel target.",
             "", "A passing redesign needs all 18 checks and identity reset, holdout within +5%, at least 2 EV "
             "below Input Shadows, no free constant on its limit, a peak endpoint or at least 5% plateau, a last "
             "fade of at least 8% and peak curvature at most 20. The standard test uses 0.225 displacement at "
             "mid-saturation for all four halves. Fitted guides include the global saturation settings.",
             "", "Allow four exact and eight near regional settings combined, four exact per start on average "
             "and at most two repeated stops. Shadow Contrast allows two exact, four near, two per start and "
             "one repeat. A repeat means two or more starts reached the same end in one fit. "
             "Near includes exact and uses the last 5% of slider position or remaining response. "
             "Total flags cannot rise and other controls may add at most two flags. The shadow response must "
             "retain a quarter of S3 strength with mean overlap at most 0.90 against Input Shadows. A crossover "
             "needs nine active fits, median guide RMS at least 0.01 and mean strongest overlap at most 0.90."]
    _results(lines, data, data["reference"])
    if "shadow_probe" in data:
        _shadow(lines, data["shadow_probe"])
    if "short" in data:
        lines.extend(["", "### Earlier screening results", "",
                      "The confirmation round froze all landmarks and restarted the grades. It retained a peak model, "
                      "a plateau model and one more challenger. A diagnostic finalist can still fail the gates."])
        _results(lines, data["short"], data["reference"])
    _audit(lines, data["constants"])
    _screens(lines, data["selection"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "archive", "constants", "selection", "rows", "confirmation", "long-rows", "report", "photos"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    parser.add_argument("--shadow", type=Path)
    parser.add_argument("--a02", type=Path)
    parser.add_argument("--preview", type=Path, action="append")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    run.pin(args.index, args.lanes)
    if args.report:
        data = run.read(args.report)
        if args.photos:
            run.save(args.output_dir, b08_view.previews(data, args.photos, args.index, args.lanes))
        else:
            run.save(args.output_dir, data, "report.json")
            (args.output_dir / "summary.md").write_text(summary(data), encoding="utf-8")
            html = b08_view.render(data, [run.read(p) for p in args.preview])
            (args.output_dir / "index.html").write_text(html, encoding="utf-8")
    else:
        def batch(folder, selection):
            return [run.read(folder / f"{i}.json") for i in range(len(selection["next"]))]

        selection = run.read(args.selection)
        confirmed = run.read(args.confirmation) if args.confirmation else None
        results = summarize(run.read(args.archive), selection, batch(args.rows, selection), run.read(args.constants),
                            confirmed, batch(args.long_rows, confirmed) if confirmed else None,
                            run.read(args.a02) if args.a02 else None)
        if args.shadow:
            probes = [run.read(args.shadow / f"{i}.json") for i in range(4)]
            results["shadow_probe"] = shadow_probe(probes, results)
        run.save(args.output_dir, decision.confirmation(results) if args.confirm else results)


if __name__ == "__main__":
    main()
