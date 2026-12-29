"""Compare six frozen two-control designs with matched short-budget B04 references."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b01_report, b04_model, b04_report
from . import b05_diagnostics, b05_html, b05_model, b05_replay, b05_search
from .a02_highlights import A02_1000, CODE as REFERENCE
from .b01_report import _pct
from .b05_diagnostics import ORIGINAL


REFERENCES = (REFERENCE, ORIGINAL, "B04-T12-G8-R2")


def _selection(selection, diagnostics):
    """Require the training-only shortlist even when resuming from archived trials."""
    chart = selection["chart"]
    rebuilt = b05_search.select(selection["placements"], dict(chart=chart, screen=selection["screen"]))
    if (rebuilt != selection or chart != diagnostics["chart"]
            or diagnostics["screen"].keys() != {r["code"] for r in selection["screen"]}
            or any(p["iterations"] > 40 for p in selection["placements"])):
        raise ValueError("Inconsistent B05 shortlist or iteration count")
    screen = []
    for row in selection["screen"]:
        stats = diagnostics["screen"][row["code"]]
        if row["sample"]["iterations"] > 30 or row["design"] != stats["design"]:
            raise ValueError("Mismatched B05 screen")
        screen.append(dict(row, **stats))
    return dict(selection, screen=screen)


def _merge(selection, rows, archive):
    chart, validation = archive["chart"], archive["validation_chart"]
    if (not chart or not validation or chart == validation or chart != selection["chart"]
            or tuple(archive["budget"]) != b05_model.BUDGET or len(rows) != b05_model.LANES):
        raise ValueError("Mismatched B04 charts, budget or replay count")
    entries = {}
    for code in REFERENCES:
        model = archive["models"][code]
        design = A02_1000 if code == REFERENCE else b04_model.Design.read(model["design"])
        if (design.fields() != model["design"] or code != REFERENCE and design.key != code
                or not model["reset"]["passed"] or model["passed_fits"] != 18):
            raise ValueError(f"Invalid B04 reference {code}")
        entries[code] = design, model["reset"]
    labels = ("mode", "validation_sha256", "validation_retained")
    targets = {grade: dict({k: result[k] for k in labels},
                           orders={code: result["orders"][code] for code in REFERENCES})
               for grade, result in archive["targets"].items()}
    if sorted(t["mode"] for t in targets.values()) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected the same nine grades as B04")
    for i, row in enumerate(rows):
        code, design, _ = b05_model.entry(selection, i)
        if (row["code"] != code or row["design"] != design.fields() or code in entries
                or (row["chart"], row["validation_chart"]) != (chart, validation)
                or tuple(row["budget"]) != b05_model.BUDGET or row["targets"].keys() != targets.keys()
                or row["standardized"] != b05_replay.standardized(design)):
            raise ValueError(f"Mismatched B05 replay for {code}")
        entries[code] = design, row["reset"]
        for grade, result in row["targets"].items():
            if any(targets[grade][k] != result[k] for k in labels):
                raise ValueError(f"Changed validation grade {grade}")
            targets[grade]["orders"][code] = result["values"]
    return entries, targets


def _fixed(targets, original, fixed):
    if fixed["design"] != original.fields() or fixed["targets"].keys() != targets.keys():
        raise ValueError("Expected fixed R0 landmarks on all grades")
    scores, peaks = [], []
    for name, row in targets.items():
        for w in run.OBJECTIVES:
            fit = row["orders"][ORIGINAL][w]
            result = fixed["targets"][name][w]
            if not result["profile"]["passed"] or abs(result["before"] / fit["holdout"][w]["loss"] - 1.) > 1.e-6:
                raise ValueError("Unmatched middle-control comparison")
            fit["neutral_guides"] = result["guides"]
            fit["neutral_profile"] = result["profile"]
            fit["neutral_holdout"] = result["after"]
            scores.append(100. * (result["after"] / result["before"] - 1.))
            peaks.append((name, w, result["profile"]))
    return dict(holdout_change_pct=fmean(scores), improved=sum(s < 0. for s in scores),
                fitted=b05_diagnostics.envelope(peaks))


def _measure(design, targets, code):
    rows = []
    for grade, item in targets.items():
        for w, fit in item["orders"][code].items():
            profile = fit["profile"]
            if not profile["passed"]:
                return None
            if code in REFERENCES:
                profile.update(b05_replay.peaks(design, fit["curves"]["guides"]))
            rows.append((grade, w, profile))
    return b05_diagnostics.envelope(rows)


def effective_design(design):
    """A closed R7 band has one repeated height. Removing it leaves both triplets intact."""
    v = design.saturation
    if design.response == 7 and v[2] == v[3]:
        return replace(design, saturation=v[:3] + v[4:], response=2)
    return design


def summarize(selection, rows, archive, diagnostics):
    selection = _selection(selection, diagnostics)
    entries, targets = _merge(selection, rows, archive)
    fixed = _fixed(targets, entries[ORIGINAL][0], diagnostics["fixed"])
    models = {}
    for code, (design, reset) in entries.items():
        m = b04_report._model(code, design, targets, reset, False)
        if code in REFERENCES:
            m["eligible"] = False
        else:
            m["effective_design"] = effective_design(design).fields()
        if code != REFERENCE:
            m.update(fitted=_measure(design, targets, code), standardized=b05_replay.standardized(design))
            m["shape"]["band"] = design.saturation[-3] - design.saturation[2]
            m["shape"]["inflection_spans"] = sum(
                bool(f["profile"].get("inflection_span")) for t in targets.values() for f in t["orders"][code].values())
        models[code] = m
    ranking = b04_report.rank(models)
    for code, m in models.items():
        m["scores"]["validation"] = b01_report._scores(targets, code, REFERENCE, "validation")
        m["vs_original"] = {k: b01_report._scores(targets, code, ORIGINAL, k) for k in ("holdout", "validation")}
    winner = ranking["best"]
    comparisons = {code: {k: b01_report._scores(targets, winner, code, k) for k in ("holdout", "validation")}
                   for code in models} if winner else {}
    return dict(chart=archive["chart"], validation_chart=archive["validation_chart"], reference=REFERENCE,
                references=list(REFERENCES), selection=selection, budget=b05_model.BUDGET, targets=targets,
                models=models, fixed=fixed, comparisons=comparisons, **ranking)


def _value(n):
    return "—" if n is None else f"{n:.4f}"


def _sections(data):
    ordered = [(code, data["models"][code]) for code in data["ranking"]]
    yield "Matched short fits", (
        "Changes average 18 matched modCAM16 UCS ΔE² ratios. Negative means lower error. Each grade and "
        "weighting had two starts of up to 60 steps plus exact reset. The B04 reference fits used the same "
        "budget. The independent 512 chart has no role in selection."
    ), ("Model", "Status", "Checks", "Holdout vs A02", "512 vs A02", "Holdout vs R0", "512 vs R0",
        "Wins vs R0", "Starts at cap"), [
        (code, "Reference" if code in REFERENCES else "Pass" if m["eligible"] else "Excluded",
         f'{m["passed_fits"]}/18',
         *(_pct(m[base][part]["joint_change_pct"]) for base in ("scores", "vs_original")
           for part in ("holdout", "validation")),
         f'{m["vs_original"]["holdout"]["improved"]}/18', f'{m["stability"]["limit"]}/36')
        for code, m in ordered]

    if data["best"]:
        yield "Direct comparison of " + data["best"], (
            "Each row uses the named model’s own error as denominator for each matched pair."
        ), ("Reference", "Holdout", "Wins", "512", "Wins"), [
            (code, *[value for part in ("holdout", "validation") for value in
                     (_pct(stats[part]["joint_change_pct"]), f'{stats[part]["improved"]}/18')])
            for code, stats in data["comparisons"].items() if code != data["best"]]

    yield "Sensitivity to the two starts", (
        "Each column keeps the same start ID and exact reset on both sides of the comparison with A02. "
        "If that start fails the training checks, only reset remains. Large changes can reflect this fallback."
    ), ("Model", "Start 0 only", "Start 1 only", "Rejected starts", "Winners changed", "Worst final AP1 error"), [
        (code, *map(_pct, reversed(m["stability"]["omit"])), m["feasibility"]["rejected"],
         m["feasibility"]["changed"], m["stages"]["open_roundtrip"]["max_error"])
        for code, m in ordered if code not in REFERENCES]
    rejected = [(code, grade, w, trial["start"], ", ".join(trial["feasibility"]["failures"]),
                 trial["feasibility"]["max_error"], fit["start"] if fit["start"] is not None else "Reset")
                for code, _ in ordered if code not in REFERENCES for grade, row in data["targets"].items()
                for w, fit in row["orders"][code].items() for trial in fit["starts"]
                if not trial["feasibility"]["passed"]]
    if rejected:
        yield "Rejected training starts", (
            "Only feasible training results can reach holdout. The normalized round-trip error limit is 2 × 10⁻⁸."
        ), ("Model", "Grade", "Weights", "Rejected", "Checks", "Peak error", "Selected"), rejected

    yield "Continuous contours", (
        "Widths use normalized plot lightness. The four Tone counts cover curvature reversals strictly inside "
        "successive Tone intervals. A reversal across a flat span is recorded separately. Standardized peaks "
        "use global reset, neutral middle and both ends at ±0.9."
    ), ("Model", "Shadow inner", "Band", "High outer", "Peak κ", "Standard κ", "Peak abs(x″)",
        "Pixel error", "Tone inflections", "Spans"), [
        (code, f'{s["spacing"][1]:.3%}', f'{s["band"]:.3%}', f'{s["spacing"][-1]:.3%}',
         _value(s["max_curvature"]), _value(m["standardized"]["max_curvature"]),
         _value(s["max_second_derivative"]), s["max_pixel_error"], " / ".join(map(str, s["tone_inflections"])),
         s["inflection_spans"]) for code, m in ordered if (s := m["shape"])]

    fixed = data["fixed"]
    yield "Where the guides turn most sharply", (
        "Resetting only Midtone Saturation on the B04 R0 winner changed paired holdout error by "
        f'{_pct(fixed["holdout_change_pct"])} without refitting. The last row uses those settings. '
        "Each cell is the largest absolute curvature in one ramp half across 18 fits and three guides."
    ), ("Model", *b05_model.HALVES, "Peak guide", "Height", "Grade", "Weight"), [
        (code, *(_value(h["max_curvature"]) for h in metric["halves"]), f'{peak["curvature_guide"]:.0%}',
         f'{peak["curvature_v"]:.3%}', peak["curvature_grade"], peak["curvature_weight"])
        for code, m in [*ordered, ("R0 middle zeroed", fixed)] if (metric := m.get("fitted"))
        for peak in [max(metric["halves"], key=lambda h: h["max_curvature"])]]

    yield "Spacing experiment", (
        "Each design received 30 steps on 1,024 deterministic samples per distribution. The training ratio "
        "uses all training pixels and archived A02 denominators. U sets all four minimum widths. L changes "
        "only the second shadow half, with 1% elsewhere. G0 uses integrated smoothstep, G8 integrated quintic "
        "and G9 broader curvature. These are pre-refinement values."
    ), ("Screen", "Ratio", "Shadow inner", "Band", "High outer", "Peak κ", "Standard κ", "Limits"), [
        (r["code"], f'{r["ratio"]:.7f}', f'{v[2]-v[1]:.3%}', f'{v[-3]-v[2]:.3%}', f'{v[-1]-v[-2]:.3%}',
         _value(r["fitted"]["max_curvature"]), _value(r["standardized"]["max_curvature"]),
         ", ".join(r["boundaries"]) or "—")
        for r in sorted(data["selection"]["screen"], key=lambda r: r["code"]) for v in [r["design"]["saturation"]]]

    for code, m in ordered:
        if code not in REFERENCES:
            yield "Continuous landmarks for " + code, (
                "Saturation uses normalized plot height. Nits refer to neutral colors at the fitted peak."
            ), ("Landmark", "Native", "H–K", "Nits", "EV from White"), [
                (name, r["value"], r.get("brightness", "—"), r.get("nits", "—"), r.get("ev", "—"))
                for name, r in m["landmarks"].items()]


def markdown(data):
    intro = ("T12 retains Shadow and Midtone Contrast. R2 has a fitted neutral point. R7 lets the shadow "
             "fade end before highlights begin. The neutral band can close to reproduce R2. Both retain "
             "global Saturation and Saturation Contrast. All placements are continuous and provisional.")
    if data["best"]:
        intro += (f'\n\n**{data["best"]}** leads on holdout. **{data["smoothest"]}** has the lowest '
                  "peak fitted curvature among passing finalists.")
    else:
        intro += "\n\nNo finalist passed reset and all 18 checks."
    return b01_report._tables("Two regional saturation controls", intro + "\n\n" + findings(data),
                              _sections(data), study="B05")


def findings(data):
    screen = data["selection"]["screen"]
    hits = sum("shadow_inner" in r["boundaries"] for r in screen)
    high = sum(max(r["fitted"]["halves"], key=lambda h: h["max_curvature"])["name"] == "highlight_outer"
               for r in screen)
    models = data["models"]
    trials = [m for c, m in models.items() if c not in REFERENCES]
    rejected = sum(m["feasibility"]["rejected"] for m in trials)
    changed = sum(m["feasibility"]["changed"] for m in trials)
    parts = []
    if data["best"]:
        m = models[data["best"]]
        if m["design"]["response"] != m["effective_design"]["response"]:
            parts.append("The winning R7 band closed completely. Its two fades meet at one height, so R2 "
                         "reproduces it exactly with the winner’s landmarks.")
        parts.append(f'The leader’s direct holdout change against the three-control R0 is '
                     f'{_pct(m["vs_original"]["holdout"]["joint_change_pct"])}.')
    parts.append(f'Across {len(screen)} screens the lower bend reached its spacing limit {hits} times. '
                 f'The sharpest turn fell in the final highlight interval {high} times.')
    parts.append(f'Training rejected {rejected} starts and changed {changed} selections. '
                 'Only the retained fits contribute to the comparison.')
    return " ".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selection", "rows", "archive", "diagnostics", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    rows = [run.read(args.rows / f"{i}.json") for i in range(b05_model.LANES)]
    data = summarize(run.read(args.selection), rows, run.read(args.archive), run.read(args.diagnostics))
    run.save(args.output_dir, data, "report.json")
    (args.output_dir / "summary.md").write_text(markdown(data), encoding="utf-8")
    (args.output_dir / "index.html").write_text(b05_html.render(data, findings(data)), encoding="utf-8")


if __name__ == "__main__":
    main()
