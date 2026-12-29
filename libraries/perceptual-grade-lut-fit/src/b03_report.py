"""Rank frozen independent saturation layouts by matched holdout loss."""
import argparse
from collections import Counter
from math import isfinite, log2
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import a02_validation, alt_order_run as run, b01_report, b02_color, b02_replay, b02_report
from . import b03_html, b03_model, b03_replay, control_toning, f9_report
from .a02_highlights import CODE as REFERENCE
from .b02_report import _pct
from .b03_model import REFERENCES, SATURATION_NAMES


def landmarks(design):
    """Include the exact height on the plot and its equivalent neutral brightness."""
    result = b01_report.landmarks(design)
    if isinstance(design, b03_model.Design):
        peak = design.locations[7]
        h = b02_color.height(np.asarray(design.saturation), peak)
        names = SATURATION_NAMES
        if len(design.saturation) == 6:
            names = (*names[:2], "saturation_shadow_end", "saturation_highlight_start", *names[-2:])
        for name, v, value in zip(names, design.saturation, h, strict=True):
            brightness = v * peak if v in (0., 1.) else float(value)
            nits = float(control_toning.nits(brightness))
            level = dict(value=v, brightness=brightness, nits=nits)
            if nits > 0.:
                level["ev"] = log2(nits / 203.)
            result[name] = level
    return result


def _stability(targets, code):
    """Omit the same starts for a model and the fresh A02 baseline."""
    pairs = [(row["orders"][code][w], row["orders"][REFERENCE][w])
             for row in targets.values() for w in run.OBJECTIVES]
    starts, limit = b03_replay.BUDGET
    stops = [s for fit, _ in pairs for s in fit["starts"]]

    def change(get):
        return 100. * fmean(get(f["sensitivity"])["holdout"] / get(r["sensitivity"])["holdout"] - 1.
                            for f, r in pairs)

    return dict(half=change(lambda s: s["half"]),
                omit=[change(lambda s: s["omit"][i]) for i in range(starts)],
                gain=100. * fmean(1. - f["loss"] / f["sensitivity"]["half"]["loss"] for f, _ in pairs),
                extra_wins=sum(f["start"] is not None and f["start"] not in b03_replay.HALF for f, _ in pairs),
                iterations=fmean(s["iterations"] for s in stops),
                limit=sum(s["iterations"] == limit for s in stops),
                stops=dict(Counter(s["stop"] for s in stops)))


def _feasibility(fits):
    """Count rejected trials separately from failures discovered after freezing."""
    failures = Counter()
    rejected = resets = 0
    costs = []
    for fit in fits:
        screens = {r["start"]: r["feasibility"] for r in fit["starts"]}
        screens[None] = fit["reset_feasibility"]
        if not screens[fit["start"]]["passed"]:
            raise ValueError("Selected a start rejected on training")
        for index, screen in screens.items():
            if not screen["passed"]:
                failures.update(screen["failures"].keys())
                rejected += int(index is not None)
                resets += int(index is None)
        if fit["start"] != fit["unconstrained_start"]:
            costs.append(fit["loss_cost"])
    return dict(rejected=rejected, rejected_resets=resets, reasons=dict(failures),
                changed=len(costs), total_loss_cost=sum(costs), max_loss_cost=max(costs, default=0.))


def _shape(fits, design):
    """Count curvature changes strictly inside each Tone interval, once per profile."""
    rows = [f["profile"] for f in fits]
    counts = [r["tone_inflections"] for r in rows]
    if any(len(c) != 4 for c in counts):
        raise ValueError("Expected four Tone intervals")

    def maximum(key):
        values = [r.get(key) for r in rows]
        return None if None in values else max(values)

    return dict(smooth=rows[0]["smooth"], spacing=np.diff(design.saturation).tolist(),
                tone_inflections=[sum(c) for c in zip(*counts, strict=True)],
                fits_with_inflections=sum(any(c) for c in counts),
                max_curvature_jump=maximum("max_curvature_jump"), max_pixel_error=maximum("pixel_error"))


def _usage(fits):
    """Evaluate saturation edits against just the two global controls."""
    records = [r for f in fits for r in f["diagnostics"]["controls"].values() if "global_overlap" in r]
    result = {}
    for name in ("global_overlap", "saturation_overlap", "contrast_overlap", "rms"):
        values = [r[name] for r in records if r[name] is not None]
        result[name] = fmean(values) if values else None
    rows = [f["settings"] for f in fits if "shadow_color" in f["settings"] and "highlight_color" in f["settings"]]
    if rows:
        result.update(both_up=sum(min(s["shadow_color"], s["highlight_color"]) > 0. for s in rows),
                      both_down=sum(max(s["shadow_color"], s["highlight_color"]) < 0. for s in rows))
    return result


def _model(code, design, targets, reset):
    candidate = code not in REFERENCES
    colored = code != REFERENCE
    fits, failures = [], []
    for grade, row in targets.items():
        expected = set(a02_validation.STAGES)
        if colored:
            expected.add("color")
        if row["mode"] == "aces":
            expected.add("output")
        pair = row["orders"][code]
        if pair.keys() != set(run.OBJECTIVES):
            raise ValueError(f"Missing training weights for {code} / {grade}")
        for w, fit in pair.items():
            if (set(fit["screens"]) != expected
                    or sorted(s["start"] for s in fit["starts"]) != list(range(b03_replay.BUDGET[0]))):
                raise ValueError(f"Incomplete checks or starts for {code} / {grade} / {w}")
            failed = [stage for stage, check in fit["screens"].items() if not check["passed"]]
            if colored:
                failed += [k for k in ("diagnostics", "profile") if not fit[k]["passed"]]
            if bool(failed) == fit["passed"]:
                raise ValueError(f"Disagreement in final screens for {code} / {grade} / {w}")
            if failed:
                failures.append(dict(grade=grade, training=w, stages=failed))
            fits.append(fit)
    metrics, quality = b02_report._diagnostics(reset, fits)
    return dict(
        design=design.fields(), tone=f"T{design.family}" if colored else "A02",
        color=f"C{design.color}" if colored else "Follow", order="early",
        scores={part: b01_report._scores(targets, code, REFERENCE, part) for part in ("fit", "holdout")},
        control_count=len(b03_replay.controls(design)[0]), controls=b01_report._distribution(fits),
        landmarks=landmarks(design), reset=reset, diagnostics=metrics, quality=quality, usage=_usage(fits),
        stages=b02_report._stages(fits), failures=failures, passed_fits=len(fits) - len(failures),
        shape=_shape(fits, design) if candidate else None, profile_passes=sum(f["profile"]["passed"] for f in fits),
        eligible=candidate and reset["passed"] and not failures, stability=_stability(targets, code),
        feasibility=_feasibility(fits))


def rank(models):
    """Holdout first, then fewer controls, then higher predictability."""
    def key(code):
        m = models[code]
        return m["scores"]["holdout"]["joint_change_pct"], m["control_count"], -m["quality"], code

    ranking = sorted(models, key=key)
    passed = [c for c in ranking if models[c]["eligible"]]
    best = next(iter(passed), None)
    simpler = next((c for c in passed if models[c]["control_count"] <= 8), None)
    return dict(ranking=ranking, best=best, simpler=simpler, recommendation=best)


def _placements(selection):
    rows = selection["placements"]
    fields = {r["code"]: r["design"] for r in rows}
    if (len(rows) != len(fields) or set(fields) != {d.key for d in b03_model.candidates()}
            or any(not isfinite(r["ratio"]) or r["ratio"] <= 0. for r in rows)
            or {r["code"]: r["design"] for r in selection["next"] if r["code"] not in REFERENCES} != fields):
        raise ValueError("Expected every B03 placement exactly once, frozen for refitting")
    return sorted(rows, key=lambda r: (r["ratio"], r["code"]))


def summarize(selection, rows, archive):
    placements = _placements(selection)
    if len(rows) != len(selection["next"]) or len(rows) != len(REFERENCES) + len(placements):
        raise ValueError("Incomplete B03 replay")
    chart, validation = rows[0]["chart"], rows[0]["validation_chart"]
    if (not chart or not validation or chart == validation or chart != selection["chart"]
            or (archive["chart"], archive["validation_chart"]) != (chart, validation)
            or tuple(archive["budget"]) != b02_replay.BUDGET):
        raise ValueError("Expected matching B02 archive and two distinct charts")
    targets, entries = {}, {}
    for i, row in enumerate(rows):
        code, design, _ = b03_model.entry(selection, i)
        if (row["chart"] != chart or row["validation_chart"] != validation or row["code"] != code
                or row["design"] != design.fields() or code in entries or tuple(row["budget"]) != b03_replay.BUDGET
                or row["targets"].keys() != archive["targets"].keys()
                or sorted(t["mode"] for t in row["targets"].values()) != ["aces"] * 7 + ["xyz"] * 2):
            raise ValueError("Mismatched B03 replay or budget")
        if code in REFERENCES and archive["models"][code]["design"] != design.fields():
            raise ValueError("Reference layout drifted from B02 archive")
        entries[code] = design, row["reset"]
        for grade, result in row["targets"].items():
            metadata = {k: result[k] for k in ("mode", "validation_sha256", "validation_retained")}
            if any(archive["targets"][grade][k] != v for k, v in metadata.items()):
                raise ValueError(f"Grade changed since B02 replay for {grade}")
            targets.setdefault(grade, dict(metadata, orders={}))["orders"][code] = result["values"]

    if not all(code in entries for code in REFERENCES):
        raise ValueError("All four matched references are required")
    models = {code: _model(code, design, targets, reset) for code, (design, reset) in entries.items()}
    selection_result = rank(models)
    # Validation measures the frozen choices. No scores from either older study enter the ranking.
    for code, item in models.items():
        item["scores"]["validation"] = b01_report._scores(targets, code, REFERENCE, "validation")
    return dict(chart=chart, validation_chart=validation, reference=REFERENCE, models=models, targets=targets,
                selection=selection, budget=b03_replay.BUDGET, comparisons=list(_pairs(models, targets)),
                **selection_result)


def _placement_table(selection):
    rows = _placements(selection)
    capped = sum(r["iterations"] == 60 for r in rows)
    return "Joint placement on training data", (
        "Two searches of up to 60 steps used 2,048 samples per training distribution. The better seed on all "
        "training pixels received up to 60 more steps. Each ratio uses the archived A02 training error for "
        f"the same grade and weights. {capped} of {len(rows)} full refinements reached the cap."
    ), ("Model", "Training change", "Seed", "Steps", "Limits"), [
        (r["code"], _pct(100. * (r["ratio"] - 1.)), r["seed"], r["iterations"], ", ".join(r["boundaries"]) or "—")
        for r in rows]


def placement_markdown(selection):
    intro = ("All fifteen shared coordinates vary continuously. These preliminary training scores precede "
             "matched per-grade refits, holdout and independent validation.")
    return b01_report._tables("Independent saturation landmarks", intro, [_placement_table(selection)], study="B03")


def _pairs(models, targets):
    """Compare one design change at a time, with both layouts optimized independently."""
    families = {(m["design"]["family"], m["design"]["color"]): code
                for code, m in models.items() if code not in REFERENCES}
    for (tone, color), code in sorted(families.items()):
        pairs = []
        if color in (7, 8):
            pairs.append(("Continuous curvature", families[tone, color - 2]))
        if color in (6, 8):
            pairs.append(("Midtone Saturation", families[tone, color - 1]))
        if tone in (9, 10):
            pairs.append(("Weighted slopes", families[tone - 6, color]))
        if (tone, color) in ((4, 5), (3, 6)):
            pairs.append(("Independent knots", code.replace("B03-", "B02-")))
        for label, ref in pairs:
            scores = [b01_report._scores(targets, code, ref, s) for s in ("holdout", "validation")]
            both = all(models[c]["passed_fits"] == 18 and models[c]["reset"]["passed"] for c in (code, ref))
            yield dict(change=label, code=code, reference=ref, both_passed=both, wins=scores[0]["improved"],
                       holdout_pct=scores[0]["joint_change_pct"], validation_pct=scores[1]["joint_change_pct"])


def _value(x):
    return "—" if x is None else f"{x:.5g}"


def _sections(data):
    models = data["models"]
    ordered = [(code, models[code]) for code in data["ranking"]]
    winners = list(dict.fromkeys(c for c in (data["best"], data["simpler"]) if c))
    rows = []
    for code, m in ordered:
        status = ("Reference" if code in REFERENCES else "Failed" if not m["eligible"] else
                  "Best" if code == data["best"] else "Best ≤8" if code == data["simpler"] else "Passed")
        train, hold, valid = (m["scores"][k] for k in ("fit", "holdout", "validation"))
        rows.append((code, status, m["control_count"], _pct(train["joint_change_pct"]),
                     _pct(hold["joint_change_pct"]), _pct(valid["joint_change_pct"]),
                     f'{hold["loss"]:.6f}', f'{valid["loss"]:.6f}', f'{m["passed_fits"]} / 18',
                     f9_report._worst(hold), f9_report._worst(valid)))
    yield "Matched errors", (
        "Every model used four fresh starts capped at 150 steps plus exact reset. Changes average 18 matched "
        "modCAM16 UCS ΔE² ratios relative to the fresh A02-1000 fits. Lower is better. The 512 chart scored "
        "frozen settings only. Counts include only Tone and the lightness-dependent color controls."
    ), ("Model", "Status", "Controls", "Training", "Holdout", "Validation", "Holdout ΔE²",
        "Validation ΔE²", "Checks", "Worst holdout", "Worst validation"), rows

    if winners:
        rows = []
        for grade, row in data["targets"].items():
            for w in run.OBJECTIVES:
                cells = []
                for part in ("holdout", "validation"):
                    cells.append(f'{row["orders"][REFERENCE][w][part][w]["loss"]:.6g}')
                    cells.extend(_pct(models[c]["scores"][part][w][w]["changes_pct"][grade]) for c in winners)
                rows.append((grade, w, *cells))
        yield "Per-grade results", (
            "A02 columns show ΔE². Each other column shows the corresponding change for a provisional winner."
        ), ("Grade", "Weights", "256 A02", *winners, "512 A02", *winners), rows

    yield "Matched design changes", (
        "Each row uses the comparison model as denominator. Negative values favor the first model. Both layouts "
        "had separate optimizations, so differences include placement and short-run variability."
    ), ("Change", "First model", "Comparison", "Holdout", "Validation", "Holdout wins", "Both passed"), sorted(
        (p["change"], p["code"], p["reference"], _pct(p["holdout_pct"]), _pct(p["validation_pct"]),
         f'{p["wins"]} / 18', "Yes" if p["both_passed"] else "No") for p in data["comparisons"])
    rows = []
    for code, m in ordered:
        s = m["shape"]
        if s:
            rows.append((code, "C²" if s["smooth"] else "Quadratic", f'{m["profile_passes"]} / 18',
                         " / ".join(f"{100. * width:.2f}" for width in s["spacing"]),
                         _value(s["max_pixel_error"]), _value(s["max_curvature_jump"]),
                         f'{s["fits_with_inflections"]} / 18',
                         *s["tone_inflections"]))
    yield "Contour shape and Tone intervals", (
        "The 25%, 50% and 75% guides must stay monotone with one curvature sign per saturation span. "
        "The four widths run from the lowest to highest saturation anchor as percentages of the plot height. "
        "A 1% width means two neighboring landmarks reached the minimum spacing. "
        "Pixel error compares the guides with saturation after applying both color stages on signed rays. "
        "C² ramps additionally require continuous curvature. A fitted saturation bend can fall inside a Tone "
        "interval. The last four columns count such curvature sign changes across the 18 profiles, one count "
        "per bend regardless of the number of guides. These counts have no effect on eligibility."
    ), ("Model", "Ramp", "Contours", "Widths (%)", "Max pixel error", "Max curvature jump", "Fits with inflections",
        "Black–Shadows", "Shadows–Midtones", "Midtones–White", "White–Highlights"), rows

    rows = []
    for code, m in ordered:
        d, u = m["diagnostics"], m["usage"]
        rows.append((code, f'{m["quality"]:.4f}', *(_value(d[k]) for k in
                     ("directness", "consistency", "leakage", "overlap", "dead")), d["reversals"],
                     f'{d["bound_hits"]} / {d["measured"]}', ", ".join(d["reset_limits"]) or "—",
                     *(_value(u[k]) for k in ("rms", "saturation_overlap", "contrast_overlap", "global_overlap")),
                     u.get("both_up", "—"), u.get("both_down", "—")))
    yield "Control predictability", (
        "Direction, consistency, locality, independence and responsiveness contribute equally. Reset and fitted "
        "behavior have equal weight. Saturation probes weight each span and flat tail by plot height. "
        "RMS measures the size of a local color response. The next three columns "
        "give the mean share of a fitted regional color edit reproducible by global Saturation, Saturation "
        "Contrast or both together. The last two count fits moving both Shadows and Highlights in the same direction."
    ), ("Model", "Score ↑", "Direction ↑", "Consistency ↑", "Leakage ↓", "Overlap ↓", "Dead ↓",
        "Reversals", "Bound hits", "At limit on reset", "RMS", "Saturation", "Contrast", "Both",
        "Both up", "Both down"), rows

    rows = []
    for code, m in ordered:
        s = m["stability"]
        interval = " to ".join(_pct(f(s["omit"])) for f in (min, max))
        rows.append((code, _pct(s["half"]), _pct(m["scores"]["holdout"]["joint_change_pct"]),
                     interval, _pct(s["gain"]), f'{s["extra_wins"]} / 18', f'{s["iterations"]:.1f}', s["limit"]))
    yield "Sensitivity to starts", (
        "The two-start trial takes one local and one wide start. Each omission removes one start across all "
        "fits. Each subset selects feasible starts and reset by training loss in both model and A02. Changes "
        "use matched holdout scores. Training gain measures the reduction from two to four starts."
    ), ("Model", "Two", "Four", "Omit one", "Training gain", "Extra wins", "Mean steps", "Starts at cap / 72"), rows

    rows = []
    for code, m in ordered:
        f = m["feasibility"]
        reasons = ", ".join(f"{k} × {n}" for k, n in sorted(f["reasons"].items()))
        rows.append((code, f'{f["rejected"]} / 72', f["rejected_resets"], f["changed"],
                     _value(f["total_loss_cost"]), _value(f["max_loss_cost"]), reasons or "—"))
    yield "Training feasibility", (
        "Training samples and fixed stress probes screen every start. The lowest training loss among feasible "
        "starts and exact reset wins. Cost is the increase in absolute training ΔE² from rejecting the "
        "unconstrained winner. A rejected start can fail multiple stages."
    ), ("Model", "Rejected starts", "Rejected resets", "Changed winners", "Total cost", "Max cost", "Reasons"), rows

    rows = []
    for code, m in ordered:
        failures = [f'{r["grade"]} / {r["training"]} · {", ".join(r["stages"])}' for r in m["failures"]]
        worst = m["stages"]["open_roundtrip"]["max_error"]
        rows.append((code, "Pass" if m["reset"]["passed"] else "Fail", f'{m["passed_fits"]} / 18',
                     _value(worst), ", ".join(failures) or "—"))
    yield "Final numerical checks", (
        "Signed open AP1 and every reversible stage must pass 2 × 10⁻⁸ normalized error on the complete 256 "
        "chart and stage probes. Only Tone may use an iterative inverse. Output is forward only. Failures on "
        "frozen fits exclude a candidate without retries. References remain visible for comparison."
    ), ("Model", "Reset", "Checks", "Max AP1 error", "Failed fits"), rows

    for code in winners:
        model = models[code]
        yield f"Continuous landmarks for {code}", (
            "The five saturation constants are normalized plot heights. H–K brightness and neutral nits use "
            "the fitted Tone peak. EV is relative to 203 nits. The Black Level cap follows from the fade endpoint."
        ), ("Constant", "Native", "H–K", "Nits", "EV"), [
            (k, r["value"], r.get("brightness", "—"), r.get("nits", "—"), r.get("ev", "—"))
            for k, r in model["landmarks"].items()]

        controls = model["reset"]["diagnostics"]["controls"]
        yield f"Travel and use for {code}", (
            "Travel from reset uses EV for input levels, stops for slopes and signed coefficients for color. "
            "Fitted inputs use nits. Limits count the fitted values at a slider bound."
        ), ("Control", "Down", "Up", "Fitted min", "Median", "Fitted max", "Negative", "Positive", "Limits"), [
            (name, *map(_value, record["travel"]),
             *(_value(model["controls"][name][k]) for k in ("min", "median", "max")),
             *(model["controls"][name][k] for k in ("negative", "positive", "hits")))
            for name, record in controls.items()]

    yield _placement_table(data["selection"])


def markdown(data):
    best, simpler = data["best"], data["simpler"]
    if best:
        intro = f"Preview **{best}** first. It has the lowest passing holdout error. "
        if best == simpler:
            intro += "It also wins among models with at most eight controls."
        elif simpler:
            intro += f"The best passing design with at most eight controls is **{simpler}**."
        else:
            intro += "No model with at most eight controls passed every check."
    else:
        intro = "No B03 candidate passed every check."
    intro += (" These short fits give provisional rankings. Ties favor fewer controls, then higher predictability. "
              "The independent validation chart has no role in either decision.")
    intro += ("\n\nAll candidates retain three Tone inputs and Shadow Contrast. T1 adds global Tangent. "
              "T3 adds Midtone Contrast and T4 also adds White Contrast. T9 and T10 use the T3 and T4 "
              "controls with slopes weighted by interval width. T5 uses T3 controls with an integrated C² Tone "
              "curve. The other Tone curves use rational quadratic interpolation."
              "\n\nC5 and C7 adjust Shadow and Highlight Saturation independently, with a neutral midpoint. "
              "C6 and C8 add Midtone Saturation. C5 and C6 use quadratic ramps. C7 and C8 have continuous "
              "curvature. All four use five independent plot heights after Tone.")
    return b01_report._tables("Independent saturation landmarks", intro, _sections(data), study="B03")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selection", "rows", "archive", "output-dir"):
        parser.add_argument("--" + key, required=key in ("selection", "output-dir"), type=Path)
    args = parser.parse_args()
    selection = run.read(args.selection)
    if args.rows is None and args.archive is None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "placement.md").write_text(placement_markdown(selection), encoding="utf-8")
        return
    if args.rows is None or args.archive is None:
        parser.error("Full B03 reporting requires both --rows and --archive")
    rows = [run.read(args.rows / f"{i}.json") for i in range(len(selection["next"]))]
    data = summarize(selection, rows, run.read(args.archive))
    run.save(args.output_dir, data, "report.json")
    (args.output_dir / "summary.md").write_text(markdown(data), encoding="utf-8")
    (args.output_dir / "index.html").write_text(b03_html.html(data), encoding="utf-8")


if __name__ == "__main__":
    main()
