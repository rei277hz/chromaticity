"""B02 matched short fits and controls. Validation never selects a candidate."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from . import a02_validation, alt_order_run as run, b01_report, b02_html, b02_model, b02_replay, f9_report
from .b01_replay import CONTINUOUS, REFERENCE


REFERENCES = (REFERENCE, CONTINUOUS)
_SPLITS = ("fit", "holdout", "validation")


def _diagnostics(reset, fits):
    """Give neutral and fitted behavior equal weight, and equal votes to active controls."""
    controls = []
    neutral = reset["diagnostics"]["controls"]
    for fit in fits:
        controls.extend(fit["diagnostics"]["controls"].values())
    observed = [r for r in controls if not r["exempt"]]
    default = [r for r in neutral.values() if not r["exempt"]]

    def average(key):
        def value(r):
            if r[key] is None:
                return 1. if key in ("leakage", "overlap") else 0.
            return r[key]

        groups = [fmean(map(value, group)) for group in (default, observed) if group]
        return fmean(groups) if groups else 0.

    stats = {k: average(k) for k in ("directness", "consistency", "overlap", "leakage", "dead")}
    stats.update(reversals=sum(r["reversals"] for r in default + observed),
                 max_guide_shift_pp=max((r["guide_shift_pp"] for r in controls if "guide_shift_pp" in r), default=None),
                 bound_hits=sum(r["at_bound"] for r in controls), measured=len(controls),
                 reset_limits=[name for name, r in neutral.items() if r["at_bound"]])
    quality = fmean([stats["directness"], stats["consistency"], 1. - stats["overlap"],
                     1. - stats["leakage"], 1. - stats["dead"]])
    return stats, quality


def _stability(targets, code):
    """Re-select the 18 candidate and 18 reference settings for each ablation."""
    pairs = [(t["orders"][code][w], t["orders"][REFERENCE][w]) for t in targets.values() for w in run.OBJECTIVES]

    def change(get):
        return 100. * fmean(get(fit)["holdout"] / get(ref)["holdout"] - 1. for fit, ref in pairs)

    def half(fit):
        return fit["sensitivity"]["half"]

    omit = [change(lambda f: f["sensitivity"]["omit"][i]) for i in range(b02_replay.BUDGET[0])]
    stops = [s for f, _ in pairs for s in f["starts"]]
    return dict(half=change(half), omit=omit,
                gain=100. * fmean(1. - f["loss"] / half(f)["loss"] for f, _ in pairs),
                extra_wins=sum(f["start"] is not None and f["start"] not in b02_replay.HALF for f, _ in pairs),
                iterations=fmean(s["iterations"] for s in stops),
                limit=sum(s["iterations"] == b02_replay.BUDGET[1] for s in stops),
                stops=dict(Counter(s["stop"] for s in stops)))


def _stages(fits):
    result = {}
    for name in (*a02_validation.STAGES, "color", "output"):
        rows = [fit["screens"][name] for fit in fits if name in fit["screens"]]
        if not rows:
            continue
        tolerance, = {r["tolerance"] for r in rows}
        errors = [r["max_error"] for r in rows]
        result[name] = dict(passed=all(r["passed"] for r in rows), tolerance=tolerance,
                            tested=sum(r["tested"] for r in rows), failures=sum(r["failures"] for r in rows),
                            max_error=None if None in errors else max(errors))
    return result


def _model(code, design, targets, reset):
    candidate = code not in REFERENCES
    fits, failures = [], []
    for name, row in targets.items():
        pair = row["orders"][code]
        expected = set(a02_validation.STAGES)
        if row["mode"] == "aces":
            expected.add("output")
        if candidate and design.color:
            expected.add("color")
        if pair.keys() != set(run.OBJECTIVES):
            raise ValueError(f"Missing B02 weighting for {code} / {name}")
        for w, fit in pair.items():
            if (set(fit["screens"]) != expected
                    or sorted(s["start"] for s in fit["starts"]) != list(range(b02_replay.BUDGET[0]))):
                raise ValueError(f"Incomplete B02 screens or starts for {code} / {name} / {w}")
            failed = [s for s, probe in fit["screens"].items() if not probe["passed"]]
            if candidate:
                failed += [k for k in ("diagnostics", "profile") if not fit[k]["passed"]]
            if bool(failed) == fit["passed"]:
                raise ValueError(f"Disagreement in B02 checks for {code} / {name} / {w}")
            if failed:
                failures.append(dict(grade=name, training=w, stages=failed))
            fits.append(fit)
    metrics, quality = _diagnostics(reset, fits)
    return dict(
        design=design.fields(), tone=f"T{design.family}" if candidate else code[:3],
        color=f"C{design.color}" if candidate else "Follow", order=design.stage if candidate else "early",
        scores={s: b01_report._scores(targets, code, REFERENCE, s) for s in _SPLITS},
        vs_b01={s: b01_report._scores(targets, code, CONTINUOUS, s) for s in _SPLITS},
        reset=reset, diagnostics=metrics, quality=quality, control_count=len(b02_replay.controls(design)[0]),
        controls=b01_report._distribution(fits), landmarks=b01_report.landmarks(design),
        stages=_stages(fits), failures=failures, passed_fits=len(fits) - len(failures),
        profile_passes=sum(fit["profile"]["passed"] for fit in fits),
        eligible=candidate and reset["passed"] and not failures, stability=_stability(targets, code))


def rank(models):
    """Compute the efficient frontier and choose independently of validation."""
    def loss(code):
        return 1. + models[code]["scores"]["holdout"]["joint_change_pct"] / 100.

    def key(code):
        return -models[code]["quality"], models[code]["control_count"], loss(code), code

    def dominates(a, b):
        x, y = key(a)[:3], key(b)[:3]
        return x != y and all(i <= j for i, j in zip(x, y, strict=True))

    order = sorted(models, key=lambda code: (loss(code), code))
    passed = [code for code in order if models[code]["eligible"]]
    band = [code for code in passed if loss(code) <= 1.05 * loss(passed[0]) + 1.e-12]
    frontier = [c for c in passed if not any(dominates(other, c) for other in passed)]
    return dict(ranking=order, best=passed[0] if passed else None, near=band, pareto=frontier,
                recommendation=min(band, key=key, default=None))


def summarize(selection, rows, archive):
    if len(rows) != len(selection["next"]) or not rows:
        raise ValueError("Incomplete B02 replay")
    chart, validation = rows[0]["chart"], rows[0]["validation_chart"]
    if (not chart or not validation or chart == validation or chart != selection.get("chart", chart)
            or (archive["chart"], archive["validation_chart"]) != (chart, validation)
            or tuple(archive["budget"]) != b01_report.b01_replay.BUDGET):
        raise ValueError("Expected the matching B01 archive and two distinct charts")
    targets, entries = {}, {}
    for i, row in enumerate(rows):
        code, design, _ = b02_model.entry(selection, i)
        if (row["chart"] != chart or row["validation_chart"] != validation or row["code"] != code
                or row["design"] != design.fields() or code in entries or tuple(row["budget"]) != b02_replay.BUDGET
                or row["targets"].keys() != archive["targets"].keys()
                or sorted(t["mode"] for t in row["targets"].values()) != ["aces"] * 7 + ["xyz"] * 2):
            raise ValueError("Mismatched B02 replay or budget")
        if code in REFERENCES and archive["models"][code]["design"] != design.fields():
            raise ValueError("Reference layout drifted from B01 archive")
        entries[code] = design, row["reset"]
        for grade, result in row["targets"].items():
            metadata = {k: result[k] for k in ("mode", "validation_sha256", "validation_retained")}
            if any(archive["targets"][grade][k] != v for k, v in metadata.items()):
                raise ValueError(f"Grade changed since B01 replay for {grade}")
            targets.setdefault(grade, dict(metadata, orders={}))["orders"][code] = result["values"]

    if not all(code in entries for code in REFERENCES):
        raise ValueError("Both matched B02 references are required")
    models = {code: _model(code, design, targets, reset) for code, (design, reset) in entries.items()}
    historical = {code: archive["models"][code]["scores"] for code in REFERENCES}
    return dict(chart=chart, validation_chart=validation, reference=REFERENCE, models=models, targets=targets,
                selection=selection, budget=b02_replay.BUDGET, archive=dict(budget=archive["budget"], scores=historical),
                **rank(models))


def _pct(x):
    return f"{x:+.3f}%"


def _placement_table(selection):
    """Compare the entire training screen, including designs outside the shortlist."""
    screen = selection["placements"]
    ratios = {(r["design"]["family"], r["design"]["color"], r["design"]["stage"]): r["ratio"]
              for r in screen}
    if len(screen) != len(ratios) or set(ratios) != {(d.family, d.color, d.stage) for d in b02_model.candidates()}:
        raise ValueError("Expected the complete B02 design grid")
    families = ("A02 Tangent", "RQ · S", "RQ · S/M", "RQ · S/M/W", "Integrated · S/M",
                "Integrated · S/M/W", "Bézier · S/M", "Integrated · S and two bends")
    rows = []
    for i, family in enumerate(families, 1):
        def cell(c, stage):
            return _pct(100. * (ratios[i, c, stage] - 1.))

        pairs = [cell(c, "early") + " / " + cell(c, "late") if (i, c, "early") in ratios else "—"
                 for c in range(1, 7)]
        rows.append((f"T{i} {family}", cell(0, "none"), *pairs))
    early = [v < ratios[t, c, "late"] for (t, c, stage), v in ratios.items() if stage == "early"]
    count = sum(r["seed"] == REFERENCE for r in screen)
    capped = sum(r["iterations"] == 100 for r in screen)
    return "All 98 training placements", (
        "Each pair shows early / late changes from the archived full-budget A02 training errors. "
        "A dash means the combination exceeded eight controls. RQ means rational quadratic, "
        "and S, M and W mark independent Shadow, Midtone and White Contrast. "
        f"Early color won {sum(early)} of {len(early)} pairs. {count} designs started their full-data "
        f"refinement from the A02 seed and {capped} reached the 100-step cap. "
        "These scores select layouts for the matched refits. They do not measure holdout performance."
    ), ("Tone", "C0 · Off", "C1 · Contrast link", "C2 · Brightness link", "C3 · Midtone Color",
        "C4 · Balance", "C5 · Shadow and Highlight Color", "C6 · Three colors"), rows


def _order_table(data):
    rows = []
    for code, item in data["models"].items():
        if not code.endswith("-early"):
            continue
        other = code.removesuffix("-early") + "-late"
        if other in data["models"]:
            parts = [b01_report._scores(data["targets"], code, other, s) for s in _SPLITS]
            rows.append((item["tone"], item["color"], *(_pct(p["joint_change_pct"]) for p in parts),
                         f'{parts[1]["improved"]} / 18', item["passed_fits"], data["models"][other]["passed_fits"]))
    return "Early color against late color", (
        "Negative changes favor placing color after Tone. Each row compares the same controls in both "
        "orders. Each order fitted its own continuous landmarks and grade controls. The sample probe "
        "in the interactive view holds settings fixed to isolate the effect of moving the operation."
    ), ("Tone", "Color", "Training", "Holdout", "Validation", "Early holdout wins", "Early passes", "Late passes"), sorted(rows)


def placement_markdown(selection):
    selected = {r["code"] for r in selection["next"]}
    details = []
    for row in selection["placements"]:
        if row["code"] in selected:
            details.append((row["code"], _pct(100. * (row["ratio"] - 1.)), row["seed"],
                            row["iterations"], ", ".join(row["boundaries"]) or "—"))
    note = ("Selection keeps the training leader, all eight Tone families, all seven color laws and "
            "at least one pair of orders for each active color law.")
    shortlist = ("Shortlist for matched fits", note, ("Model", "Training", "Seed", "Steps", "Bounds"), details)
    intro = ("Two sampled searches per design, followed by full training refinement of the better seed. "
             "All ten positions are continuous. These are preliminary results without holdout or validation.")
    return b01_report._tables("Training placement only", intro, [shortlist, _placement_table(selection)], study="B02")


def _sections(data):
    models = data["models"]
    ordered = [(k, models[k]) for k in data["ranking"]]
    rows = []
    for code, m in ordered:
        train, hold, valid = (m["scores"][part] for part in _SPLITS)
        status = "Recommended" if code == data["recommendation"] else (
            "Reference" if code in REFERENCES else "Failed" if not m["eligible"] else
            "Near best" if code in data["near"] else "Passed")
        rows.append((code, status, m["control_count"], _pct(train["joint_change_pct"]),
                     _pct(hold["joint_change_pct"]), _pct(valid["joint_change_pct"]),
                     _pct(m["vs_b01"]["holdout"]["joint_change_pct"]), f'{hold["loss"]:.6f}',
                     f'{valid["loss"]:.6f}', f9_report._worst(hold), f9_report._worst(valid)))
    yield "Matched errors", (
        "Every model received eight fresh starts of up to 250 steps plus exact reset. Each percentage "
        "averages the 18 within-fit modCAM16 UCS ΔE² changes against A02-1000, except the separate B01 comparison "
        "and worst individual fits. Lower is better. The 512 chart scored frozen settings only."
    ), ("Model", "Status", "Controls", "Training", "Holdout", "Validation", "Holdout vs B01",
        "Holdout ΔE²", "Validation ΔE²", "Worst holdout", "Worst validation"), rows

    pairs = _order_table(data)
    if pairs[-1]:
        yield pairs

    rows = []
    for code, m in ordered:
        d = m["diagnostics"]
        rows.append((code, f'{m["quality"]:.4f}', *(f"{d[k]:.3f}" for k in
                     ("directness", "consistency", "leakage", "overlap", "dead")), d["reversals"],
                     f'{d["bound_hits"]} / {d["measured"]}', ", ".join(d["reset_limits"]) or "—",
                     f'{d["max_guide_shift_pp"]:.3f}' if d["max_guide_shift_pp"] is not None else "—"))
    yield "Control predictability", (
        "For each control, compare the local derivative with moves of ±0.25 EV or slope stops, or ±0.1 color "
        "units, clipped to legal travel. The score averages direction agreement, cosine consistency, local energy "
        "share, independent energy share and the fraction of live controls. Neutral and fitted states have equal "
        "weight. The probes sample all four nominal intervals equally. Linked color is intentionally inactive "
        "on identity Tone. Travel limits and bound hits are reported separately. "
        "Reversals count edits with a majority of intended-region energy in the wrong direction. "
        "The score compares controls within each panel. The final column separately measures the largest "
        "horizontal movement of an isolated guide at fixed plotted lightness during a fitted Tone edit, "
        "in percentage points. Individual pixels can also change lightness and pass through Black Level and Toning."
    ), ("Model", "Score ↑", "Direction ↑", "Consistency ↑", "Leakage ↓", "Overlap ↓", "Dead ↓",
        "Reversals", "Bound hits", "At limit on reset", "Tone → color (pp)"), rows

    rows = []
    for code, m in ordered:
        for part in ("holdout", "validation"):
            s = m["scores"][part]
            rows.append((code, part, *(_pct(s[w][w]["mean_change_pct"]) for w in run.OBJECTIVES),
                         *(_pct(s["mode_change_pct"][k]) for k in ("xyz", "aces")),
                         *(_pct(s[w][w]["changes_pct"]["ev0-rgc-8547"]) for w in run.OBJECTIVES),
                         f'{s["improved"]} / 18'))
    yield "Where errors changed", (
        "Fuji columns isolate the open Fuji 8547 grade. Each column uses the corresponding A02 denominator."
    ), ("Model", "Split", "Photo", "Uniform", "Open", "Display", "Fuji photo", "Fuji uniform", "Improved"), rows

    rows = []
    for code, m in ordered:
        s = m["stability"]
        interval = " to ".join(_pct(f(s["omit"])) for f in (min, max))
        rows.append((code, _pct(s["half"]), _pct(m["scores"]["holdout"]["joint_change_pct"]),
                     interval, _pct(s["gain"]), f'{s["extra_wins"]} / 18', f'{s["iterations"]:.1f}', s["limit"]))
    yield "Sensitivity to starts", (
        "The four-start subset uses matched local starts 0 and 1 and wide starts 4 and 5. Each omission removes "
        "one matched start from every fit. Winners are reselected by training error with reset eligible, "
        "then compared on holdout. Training gain measures the reduction from four to eight starts."
    ), ("Model", "Four", "Eight", "Omit one", "Training gain", "Extra wins", "Mean steps", "At cap"), rows

    rows = []
    for code, m in ordered:
        failures = [f'{r["grade"]} / {r["training"]} · {", ".join(r["stages"])}' for r in m["failures"]]
        worst = m["stages"]["open_roundtrip"]["max_error"]
        rows.append((code, "Pass" if m["reset"]["passed"] else "Fail", f'{m["passed_fits"]} / 18',
                     f'{m["profile_passes"]} / 18', f"{worst:.5g}" if worst is not None else "nonfinite",
                     ", ".join(failures) or "—"))
    yield "Numerical checks", (
        "The signed open AP1 round trip and each reversible stage must stay within 2 × 10⁻⁸ normalized error "
        "on the 256 chart and stage probes. Display Output is forward only. Inverse graphs are checked for "
        "iteration, allowed only in Tone for T5 through T8. Candidate gates include positive "
        "Tone slopes, exact anchors, joined tangents, the linear tail and monotone quadratic contours in "
        "plotted lightness. Contour checks on the two references are descriptive only."
    ), ("Model", "Reset", "Checks", "Contours", "Max AP1 error", "Failed grades and stages"), rows

    failures = []
    for code, m in ordered:
        for miss in m["failures"]:
            fit = data["targets"][miss["grade"]]["orders"][code][miss["training"]]
            probes = fit["screens"]
            def metric(stage, key="max_error"):
                value = probes.get(stage, {}).get(key)
                return "—" if value is None else f"{value:.4g}"

            failures.append((code, miss["grade"], miss["training"], metric("open_roundtrip"),
                             metric("hue_density"), metric("hue_density", "min_rate"),
                             metric("tone"), metric("color")))
    if failures:
        yield "Failed fits", (
            "The full round trip includes interactions between stages. The other error columns test each stage "
            "at its own inputs. Minimum hue rate is the smallest ratio of output to input hue intervals. "
            "A very small positive rate can amplify errors in the inverse. Both the stage checks and the "
            "complete round trip must pass."
        ), ("Model", "Grade", "Weights", "AP1", "Hue and Density", "Min hue rate", "Tone", "Color"), failures

    if data["recommendation"]:
        code = data["recommendation"]
        m = models[code]
        yield "Recommended continuous layout", (
            f"{code} retains all independent native constants. EV is relative to 203 nits. The Black Level cap "
            "is derived from the fade endpoint. The JSON contains all other layouts."
        ), ("Constant", "Native", "Nits", "EV"), [
            (k, r["value"], r.get("nits", "—"), r.get("ev", "—")) for k, r in m["landmarks"].items()]

        controls = m["reset"]["diagnostics"]["controls"]
        yield "Travel and use of the recommended controls", (
            "Travel measures how far each slider can move from identity with other controls held fixed. "
            "For input levels the distances are in EV and fitted values are in nits. "
            "Shape controls use stops, and color uses the signed coefficient. "
            "Bound hits count fitted values at a slider limit."
        ), ("Control", "Down", "Up", "Fitted min", "Median", "Fitted max", "Negative", "Positive", "Bound hits"), [
            (name, *(f"{v:.4g}" for v in record["travel"]),
             *(f'{m["controls"][name][key]:.6g}' for key in ("min", "median", "max")),
             *(m["controls"][name][k] for k in ("negative", "positive", "hits"))) for name, record in controls.items()]

    if "placements" in data["selection"]:
        yield _placement_table(data["selection"])

    archive = data["archive"]["scores"]
    yield "Historical full-budget context", (
        "These earlier 64-start, 1,500-step runs give context only. They do not supply denominators for the "
        "fresh eight-start comparison."
    ), ("Model", "Training ΔE²", "Holdout ΔE²", "Validation ΔE²"), [
        (code, *(f'{scores[k]["loss"]:.6f}' for k in _SPLITS)) for code, scores in archive.items()]


def markdown(data):
    choice = data["recommendation"]
    text = (f'The lowest passing holdout error belongs to **{data["best"]}**. '
            f'The control comparison favors **{choice}**.' if choice else "No B02 candidate passed every gate.")
    text += (" Among passing candidates within 5% of the best matched holdout ratio, priority goes to higher "
             "control predictability, then fewer controls, then lower holdout error. The Pareto frontier for "
             "these three objectives includes " + (", ".join(data["pareto"]) or "no candidate") + ".")
    return b01_report._tables("Continuous Tone and color study", text, _sections(data), study="B02")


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
        parser.error("Full B02 reporting requires both --rows and --archive")
    rows = [run.read(args.rows / f"{i}.json") for i in range(len(selection["next"]))]
    data = summarize(selection, rows, run.read(args.archive))
    run.save(args.output_dir, data, "report.json")
    (args.output_dir / "summary.md").write_text(markdown(data), encoding="utf-8")
    (args.output_dir / "index.html").write_text(b02_html.html(data), encoding="utf-8")


if __name__ == "__main__":
    main()
