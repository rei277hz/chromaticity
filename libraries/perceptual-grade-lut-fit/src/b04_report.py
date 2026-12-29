"""Rank B04 finalists on matched holdout fits, then compare hue guards on the frozen winner."""
import argparse
from collections import Counter
from dataclasses import replace
from math import isfinite
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import a02_validation, alt_order_run as run, b01_report, b02_report, b03_replay, b03_report
from . import b04_html, b04_model, control_appearance as appearance, f9_report
from .b02_report import _pct
from .b03_report import _value, landmarks
from .b04_model import BUDGET, REFERENCES


REFERENCE, T9 = REFERENCES[:2]
_FINALISTS = 6
_NORMAL = len(REFERENCES) + _FINALISTS
_GAPS = (.001, .01)


def _stability(fits, baseline):
    """Omit one start at a time for both designs. Keep exact reset available in both."""
    starts = [s for fit in fits for s in fit["starts"]]

    def remaining(fit, i):
        return fit["sensitivity"]["omit"][i]["holdout"]

    omit = [100. * fmean(remaining(f, i) / remaining(r, i) - 1.
                          for f, r in zip(fits, baseline, strict=True)) for i in range(BUDGET[0])]
    return dict(omit=omit, iterations=fmean(s["iterations"] for s in starts),
                limit=sum(s["iterations"] == BUDGET[1] for s in starts),
                stops=dict(Counter(s["stop"] for s in starts)))


def _model(code, design, targets, reset, guard):
    colored = code != REFERENCE
    fits, baseline, failures = [], [], []
    for grade, row in targets.items():
        expected = set(a02_validation.STAGES)
        if colored:
            expected.add("color")
        if row["mode"] == "aces":
            expected.add("output")
        pair = row["orders"][code]
        if set(pair) != set(run.OBJECTIVES):
            raise ValueError(f"Missing weights for {code} / {grade}")
        for w, fit in pair.items():
            if (set(fit["screens"]) != expected
                    or sorted(s["start"] for s in fit["starts"]) != list(range(BUDGET[0]))
                    or any(not 0 <= s["iterations"] <= BUDGET[1] for s in fit["starts"])
                    or len(fit["sensitivity"]["omit"]) != BUDGET[0]):
                raise ValueError(f"Incomplete screens or wrong budget for {code} / {grade} / {w}")
            failed = [stage for stage, check in fit["screens"].items() if not check["passed"]]
            if colored:
                failed += [k for k in ("diagnostics", "profile") if not fit[k]["passed"]]
            if bool(failed) == fit["passed"]:
                raise ValueError(f"Inconsistent replay for {code} / {grade} / {w}")
            if failed:
                failures.append(dict(grade=grade, training=w, stages=failed))
            fits.append(fit)
            baseline.append(row["orders"][REFERENCE][w])

    def extreme(key, fn):
        values = [fit["profile"].get(key) for fit in fits]
        return None if None in values else fn(values)

    shape = b03_report._shape(fits, design) if colored else None
    if colored:
        shape.update(max_curvature=extreme("max_curvature", max),
                     max_second_derivative=extreme("max_second_derivative", max))
        if not failures and shape["max_curvature"] is None:
            raise ValueError(f"Missing contour measurements for {code}")
    diagnostics, quality = b02_report._diagnostics(reset, fits)
    count = len(b03_replay.controls(design)[0])
    active = design.mask("xyz")
    panel = count + sum(int(active[i]) for i in (appearance.PIVOT, appearance.CONTRAST))
    return dict(
        design=design.fields(), tone=f"T{design.family}" if colored else "A02",
        color=f"C{design.color}" if colored else "Follow", order="early", guard=guard,
        scores={p: b01_report._scores(targets, code, REFERENCE, p) for p in ("fit", "holdout")},
        control_count=count, panel_count=panel, controls=b01_report._distribution(fits),
        landmarks=landmarks(design), diagnostics=diagnostics, quality=quality, usage=b03_report._usage(fits),
        stages=b02_report._stages(fits), reset=reset, failures=failures, passed_fits=len(fits) - len(failures),
        shape=shape, profile_passes=sum(f["profile"]["passed"] for f in fits),
        min_hue_gap=extreme("min_hue_gap", min), feasibility=b03_report._feasibility(fits),
        eligible=code not in REFERENCES and not guard and reset["passed"] and not failures,
        stability=_stability(fits, baseline))


def rank(models):
    """Use holdout as the tiebreaker for each independent design preference."""
    def accuracy(code):
        m = models[code]
        return m["scores"]["holdout"]["joint_change_pct"], m["panel_count"], -m["quality"], code

    ranking = sorted(models, key=accuracy)
    passed = [code for code in ranking if models[code]["eligible"]]
    best = next(iter(passed), None)

    def prefer(key):
        return min(passed, key=lambda code: key(models[code]), default=None)

    return dict(ranking=ranking, best=best, recommendation=best,
                simpler=prefer(lambda m: m["panel_count"]),
                smoothest=prefer(lambda m: m["shape"]["max_curvature"]),
                robust=prefer(lambda m: (m["feasibility"]["rejected"], m["stages"]["open_roundtrip"]["max_error"])))


def _guards(models, winner):
    design = b04_model.Design.read(models[winner]["design"])
    for gap in _GAPS:
        variant = replace(design, hue_gap=gap)
        yield dict(code=variant.key, design=variant.fields())


def select_guards(data):
    """Freeze every continuous parameter of the passing holdout leader except the hue floor."""
    if data["guards"] or not data["best"]:
        raise ValueError("Hue guards require a passing leader from the unguarded comparison")
    selection = data["selection"]
    return dict(selection, guard_leader=data["best"],
                next=[*selection["next"], *_guards(data["models"], data["best"])])


def _check_selection(selection):
    choices = selection["next"]
    screen, placements = selection["screen"], selection["placements"]
    screened = {r["code"] for r in screen}
    placed = {r["code"]: r["design"] for r in placements}
    if (len(choices) not in (_NORMAL, _NORMAL + len(_GAPS))
            or tuple(r["code"] for r in choices[:len(REFERENCES)]) != REFERENCES
            or len(screened) != 84 or len(screen) != len(screened)
            or len(placements) != _FINALISTS or len(placed) != _FINALISTS or not placed.keys() <= screened
            or {r["code"]: r["design"] for r in choices[len(REFERENCES):_NORMAL]} != placed
            or any(not isfinite(r["ratio"]) or r["ratio"] <= 0. for r in screen + placements)):
        raise ValueError("Expected the full B04 training screen and six frozen finalists")


def summarize(selection, rows, archive):
    _check_selection(selection)
    if len(rows) != len(selection["next"]):
        raise ValueError("Incomplete B04 replay")
    chart, validation = rows[0]["chart"], rows[0]["validation_chart"]
    if (not chart or not validation or chart == validation or chart != selection["chart"]
            or (archive["chart"], archive["validation_chart"]) != (chart, validation)
            or tuple(archive["budget"]) != b03_replay.BUDGET):
        raise ValueError("Expected the matching B03 archive and two distinct charts")
    targets, entries = {}, {}
    for i, row in enumerate(rows):
        code, design, _ = b04_model.entry(selection, i)
        if (row["chart"] != chart or row["validation_chart"] != validation or row["code"] != code
                or row["design"] != design.fields() or code in entries or tuple(row["budget"]) != BUDGET
                or row["targets"].keys() != archive["targets"].keys()
                or sorted(t["mode"] for t in row["targets"].values()) != ["aces"] * 7 + ["xyz"] * 2):
            raise ValueError("Mismatched B04 replay or budget")
        if code in REFERENCES and archive["models"][code]["design"] != design.fields():
            raise ValueError("Reference layout drifted from the B03 archive")
        if code not in REFERENCES and i < _NORMAL and design.hue_gap != b04_model.HUE_GAP:
            raise ValueError("Main comparison requires a matched hue floor")
        entries[code] = design, row["reset"]
        for grade, result in row["targets"].items():
            metadata = {k: result[k] for k in ("mode", "validation_sha256", "validation_retained")}
            if any(archive["targets"][grade][k] != v for k, v in metadata.items()):
                raise ValueError(f"Grade changed since B03 replay for {grade}")
            targets.setdefault(grade, dict(metadata, orders={}))["orders"][code] = result["values"]

    guards = list(entries)[_NORMAL:]
    models = {c: _model(c, d, targets, reset, c in guards) for c, (d, reset) in entries.items()}
    ranking = rank(models)
    winner = ranking["best"]
    if guards and (not winner or selection.get("guard_leader") != winner
                   or selection["next"][_NORMAL:] != list(_guards(models, winner))):
        raise ValueError("Guards must change only the hue floor of the passing holdout winner")
    for code, item in models.items():
        item["scores"]["validation"] = b01_report._scores(targets, code, REFERENCE, "validation")
        item["vs_t9"] = {p: b01_report._scores(targets, code, T9, p) for p in item["scores"]}
        if code in guards:
            item["vs_leader"] = {p: b01_report._scores(targets, code, winner, p) for p in item["scores"]}
    comparisons = {}
    if winner:
        for ref in REFERENCES:
            comparisons[ref] = {p: b01_report._scores(targets, winner, ref, p) for p in ("holdout", "validation")}
    return dict(chart=chart, validation_chart=validation, reference=REFERENCE, references=list(REFERENCES),
                comparisons=comparisons,
                selection=selection, budget=BUDGET, guards=guards, targets=targets, models=models, **ranking)


def _sections(data):
    models, leader = data["models"], data["best"]
    ordered = [(c, models[c]) for c in data["ranking"]]
    rows = []
    for code, model in ordered:
        status = ("Reference" if code in REFERENCES else "Hue trial" if model["guard"] else
                  "Failed" if not model["eligible"] else "Best" if code == leader else "Passed")
        scores, t9 = model["scores"], model["vs_t9"]
        rows.append((code, status, model["control_count"], model["panel_count"], f'{model["passed_fits"]}/18',
                     *(_pct(scores[p]["joint_change_pct"]) for p in ("fit", "holdout", "validation")),
                     *(_pct(t9[p]["joint_change_pct"]) for p in ("holdout", "validation")),
                     f'{t9["holdout"]["improved"]}/18', _value(scores["holdout"]["loss"])))
    yield "Matched errors", (
        "Each change averages 18 paired modCAM16 UCS ΔE² ratios. Negative favors the row model. All four "
        "references were refitted from the same budget of two starts capped at 60 steps plus exact reset. "
        "The first count includes Tone and regional saturation. The second adds active global Saturation and "
        "Saturation Contrast. The 512 chart measures frozen settings only."
    ), ("Model", "Role", "Regional + Tone", "With globals", "Passes", "Train vs A02", "Holdout vs A02",
        "512 vs A02", "Holdout vs T9+C8", "512 vs T9+C8", "Holdout wins vs T9+C8", "Holdout ΔE²"), rows

    if leader:
        model = models[leader]
        yield f"{leader} against each matched reference", (
            "Each row divides the finalist’s errors by that reference’s own paired errors before averaging. "
            "The worst case is the largest relative error increase across the 18 matches."
        ), ("Reference", "Holdout", "Wins", "Worst holdout", "512", "Wins", "Worst 512"), [
            (code, *[v for s in scores.values() for v in
                     (_pct(s["joint_change_pct"]), f'{s["improved"]}/18', f9_report._worst(s))])
            for code, scores in data["comparisons"].items()]
        yield f"Per-grade results for {leader}", (
            "Each row compares the same grade and weighting. Absolute values are holdout ΔE²."
        ), ("Grade", "Weights", "A02", "T9+C8", "Leader", "vs A02", "vs T9+C8", "512 vs A02", "512 vs T9+C8"), [
            (grade, w, *(_value(row["orders"][c][w]["holdout"][w]["loss"]) for c in (REFERENCE, T9, leader)),
             *(_pct(model[k][part][w][w]["changes_pct"][grade])
               for part in ("holdout", "validation") for k in ("scores", "vs_t9")))
            for grade, row in data["targets"].items() for w in run.OBJECTIVES]

    rows = []
    for code, m in ordered:
        shape = m["shape"]
        if shape:
            rows.append((code, "C²" if shape["smooth"] else "Quadratic", f'{m["profile_passes"]}/18',
                         " / ".join(f"{100. * v:.2f}" for v in shape["spacing"]),
                         *(_value(shape[k]) for k in ("max_curvature", "max_second_derivative",
                                                      "max_curvature_jump", "max_pixel_error")),
                         f'{shape["fits_with_inflections"]}/18', *shape["tone_inflections"]))
    yield "Saturation contours", (
        "The 25%, 50% and 75% guides must stay monotone with one curvature sign per saturation interval. "
        "Widths are percentages of plot height. Peak geometric curvature measures how tightly the guides turn. "
        "The final four columns count inflections strictly inside Tone intervals, once per bend. These counts "
        "do not exclude a design with independent saturation anchors."
    ), ("Model", "Ramp", "Checks", "Widths (%)", "Peak curvature", "Peak abs(x″)", "Max jump in x″", "Pixel error",
        "Fits with inflections", "Black–Shadows", "Shadows–Midtones", "Midtones–White", "White–Highlights"), rows

    yield "Control response", (
        "The score averages direction, consistency, locality, independence and responsiveness, weighting reset "
        "and fitted behavior equally. Overlap with globals measures how closely global saturation controls can "
        "reproduce a regional edit."
    ), ("Model", "Score ↑", "Direction ↑", "Consistency ↑", "Leakage ↓", "Overlap ↓", "Dead ↓", "Reversals",
        "Bound hits", "Overlap with globals", "Both ends up", "Both ends down"), [
        (code, _value(m["quality"]), *(_value(d[k]) for k in ("directness", "consistency", "leakage",
                                                             "overlap", "dead")), d["reversals"],
         f'{d["bound_hits"]}/{d["measured"]}', _value(u["global_overlap"]), u.get("both_up", "—"),
         u.get("both_down", "—"))
        for code, m in ordered for d, u in [(m["diagnostics"], m["usage"])]]

    yield "Sensitivity to starts", (
        "Each omission removes the same start across all 18 fits in both the row model and A02. Exact reset "
        "stays available. These short searches can be sensitive to initialization and the step limit."
    ), ("Model", "Holdout vs A02", "Omit 0", "Omit 1", "Mean steps", "Starts at cap"), [
        (code, _pct(m["scores"]["holdout"]["joint_change_pct"]), *map(_pct, s["omit"]),
         f'{s["iterations"]:.1f}', f'{s["limit"]}/36')
        for code, m in ordered for s in [m["stability"]]]

    rows = []
    for code, m in ordered:
        f = m["feasibility"]
        reasons = ", ".join(f"{k} × {v}" for k, v in sorted(f["reasons"].items()))
        failures = [f'{r["grade"]} / {r["training"]} · {", ".join(r["stages"])}' for r in m["failures"]]
        rows.append((code, "Pass" if m["reset"]["passed"] else "Fail", f'{f["rejected"]}/36',
                     f["rejected_resets"], f["changed"], _value(f["total_loss_cost"]), reasons or "—",
                     _value(m["min_hue_gap"]), _value(m["stages"]["open_roundtrip"]["max_error"]),
                     ", ".join(failures) or "—"))
    yield "Numerical checks", (
        "Training checks can reject a start before selection. Cost totals the increase in training ΔE² from "
        "choosing the best feasible start or reset. The complete 256 chart and stage probes test each frozen "
        "fit at 2 × 10⁻⁸ normalized error. Only Tone may use an iterative inverse."
    ), ("Model", "Reset", "Rejected starts", "Rejected resets", "Winners changed", "Cost", "Reasons",
        "Min hue gap (°)", "Max AP1 error", "Failed fits"), rows

    if data["guards"]:
        yield "Hue separation on the frozen winner", (
            "Only the minimum hue separation changes. Each trial repeats the two starts and can expose a cost "
            "in fit quality or an improvement in numerical stability. These trials cannot change the winner."
        ), ("Model", "Floor (°)", "Min gap (°)", "Holdout vs leader", "512 vs leader", "Rejections",
            "Max AP1 error", "Checks"), [
            (c, m["design"]["hue_gap"], _value(m["min_hue_gap"]),
             *(_pct(m["vs_leader"][p]["joint_change_pct"]) if c != leader else "—"
               for p in ("holdout", "validation")), m["feasibility"]["rejected"],
             _value(m["stages"]["open_roundtrip"]["max_error"]), f'{m["passed_fits"]}/18')
            for c in (leader, *data["guards"]) for m in [models[c]]]

    for code in dict.fromkeys(data[k] for k in ("best", "simpler", "smoothest", "robust") if data[k]):
        m = models[code]
        yield f"Continuous landmarks for {code}", (
            "Saturation coordinates are plot heights. Neutral nits use the fitted peak. EV is relative to "
            f'203 nits. The response skew is {m["design"]["skew"]}.'
        ), ("Constant", "Native", "H–K", "Nits", "EV"), [
            (name, r["value"], r.get("brightness", "—"), r.get("nits", "—"), r.get("ev", "—"))
            for name, r in m["landmarks"].items()]

    yield "Continuous placement", (
        "The training screen evaluates 60 Tone and geometry combinations followed by 24 response variants. "
        "Each starts at T9+C8 and takes up to 30 steps on 1,024 samples per training distribution. The six "
        "finalists receive up to 40 more steps on the full training data. Ratios here use the archived A02 "
        "training calibration. The matched comparisons above use fresh two-start fits."
    ), ("Model", "Training ratio", "Steps", "Limits"), [
        (r["code"], _value(r["ratio"]), r["iterations"], ", ".join(r["boundaries"]) or "—")
        for r in data["selection"]["placements"]]


def markdown(data):
    if data["best"]:
        change = data["comparisons"][T9]["holdout"]["joint_change_pct"]
        intro = (f'**{data["best"]}** has the lowest passing holdout error among the six finalists '
                 f'({_pct(change)} vs T9+C8). '
                 f'**{data["simpler"]}** leads among designs with the fewest active controls. '
                 f'**{data["smoothest"]}** has the lowest peak contour curvature. '
                 f'**{data["robust"]}** has the fewest rejected starts, breaking ties by worst AP1 error. '
                 'Holdout breaks remaining ties.')
    else:
        intro = "No finalist passed reset and all 18 checks."
    intro += ("\n\nThese rankings are provisional. The independent validation chart, the four references "
              "and the hue trials are excluded from selection.")
    intro += ("\n\nAll finalists retain three Tone inputs plus Shadow and Midtone Contrast. T3 uses harmonic "
              "slopes. T9 weights them by interval width. T11 averages the two and T12 changes the slope at "
              "White to the geometric mean. T13 and T14 integrate smooth slopes with and without width "
              "weighting, respectively.")
    intro += ("\n\nG0–G4 enforce minimum saturation intervals of 1%, 2%, 5%, 8% and 10% of plot height. "
              "G5 fixes both endpoints. G6 centers each bend. G7 combines both constraints. G8 integrates "
              "a quintic smoothstep and G9 spreads the curvature more evenly.")
    intro += ("\n\nR0 uses the original symmetric response. R1 fixes global Saturation at neutral. R2 fixes "
              "Midtone Saturation at neutral. R3 extends the regional range to ±0.97. R4 favors muted colors "
              "and R5 favors vivid colors. R6 fits this preference continuously.")
    return b01_report._tables("Tone and regional saturation", intro, _sections(data), study="B04")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selection", "rows", "archive", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--select-guards", action="store_true")
    args = parser.parse_args()
    selection = run.read(args.selection)
    rows = [run.read(args.rows / f"{i}.json") for i in range(len(selection["next"]))]
    data = summarize(selection, rows, run.read(args.archive))
    if args.select_guards:
        run.save(args.output_dir, select_guards(data))
        return
    run.save(args.output_dir, data, "report.json")
    (args.output_dir / "summary.md").write_text(markdown(data), encoding="utf-8")
    (args.output_dir / "index.html").write_text(b04_html.html(data), encoding="utf-8")


if __name__ == "__main__":
    main()
