"""Matched scores, diagnostic summary and self-contained browser for the PG 0.1 study."""
from collections import Counter
from html import escape
import json
from math import isfinite
from pathlib import Path
from statistics import mean


_METRICS = ("cam", "oklch", "oklch-plus", "mix")
_SPLITS = ("train", "holdout", "validation", "uniform_holdout", "uniform_validation")
_BUDGETS = (25, 100)
_IDS = tuple(space + "-" + layout for layout in ("fixed", "refit") for space in _METRICS[:3])
_REFITS = ("cam-refit", "oklch-refit", "jmh-refit")
_STEPS = 250
_TITLE = "PG 0.1 · Which working space fits better?"
_NAMES = ("Oklch is the polar form of Ottosson’s Oklab (2020). Uchida’s 2026 preprint calls its "
          "extension Oklch+ throughout. The two study codenames use the same polar notation so the "
          "relationship is clear. The Oklch+ Grade extends the chroma range for invertibility. "
          "The scoring metric retains the published bounded chroma.")
_REFIT_NAMES = ("Each working space has its own 14 continuous landmarks, shared across nine grades. "
                "Oklch uses polar Oklab. JMh uses a signed extension of the ACES 2 JMh transform, "
                "with J = 100 at 203 scene nits. Toning, the saturation pivot and Warp neutral protection "
                "use native colorfulness M without six-bar calibration or an H–K adjustment. "
                "Oklch+ contributes to scoring only.")
_REFIT_RANK = ("The 250-step rankings use balanced photographic error. The independent validation chart "
               "uses the frozen fits. Finite inverse errors are reported separately and do not change the ranking.")
_LEGACY_RANK = ("The recommendation uses the 100-step photographic holdout mix. The 512 validation chart "
                "can veto that choice.")
_SCORING = ("Each metric divides squared error by that grade’s ungraded photographic training error in "
            "the same metric. Lower is better. The mix averages modCAM16-UCS, Oklab and Oklch+ after "
            "normalization. Open XYZ and AP1 with OpenDRT v1.1.0 each contribute half, with equal grade "
            "weights inside each group. The photographic weights come from the same 100 scenes for all models.")
_LIMITS = ("Oklab and Oklch+ share a base transform, so the three metrics are correlated. "
           "A lower mixed score measures fit to these targets. The probes sample selected AP1 colors "
           "and slider settings and cannot establish visual preference or prove correctness everywhere.")
_CONE = ("The two alternatives use the first exit along each positive Oklab chroma ray. "
         "Near Rec.709 blue a thin sector leaves the gamut and then reenters it. The table "
         "deliberately excludes that second region. The losses below measure the additional "
         "margin against the exact first-exit radius.")
_REFIT_CONE = ("Oklch uses the first exit along the chroma ray, excluding a thin reentry region near "
               "Rec.709 blue. The table losses measure the conservative margin against the corresponding "
               "boundary in each model’s own coordinates.")
_CONTRIBUTIONS = ("The two AP1 sign groups keep their original photographic weights. Their contributions "
                  "sum to the float64 score. The subset below −0.00001 shows how much of the negative "
                  "contribution persists away from zero.")
_PRECISION = ("The CPU replay stores the open AP1 output before inversion. Rounding between calls can "
              "make float64 replay differ slightly from the combined chart check. Display fits include Output in "
              "the forward score only. OpenDRT and scoring use float64 in both replays. Photographic "
              "percentiles use both full charts, including training pixels. Threshold counts include "
              "zero-weight colors. Weight above each threshold is conditional on the selected source group. "
              "Product shader precision may differ.")
_SIGNS = (("nonnegative", "All channels ≥ 0"), ("signed", "Any channel < 0"))
_REPLAY_SPLITS = ("holdout", "validation")
_PRECISIONS = (("inverse64", "float64"), ("inverse", "float32"))
_CHECKS = ("The signed AP1 cube includes black and HDR. Reset and both open inverse orders use the largest "
           "absolute channel error divided by one plus the absolute source channel, with a limit of 2e−8. "
           "Chart misses count pixels above that limit after the open Grade and its inverse across both "
           "charts and all nine fits, including zero-weight colors. Photo misses have positive weight. "
           "The three positive-lightness gamut probes check full Strength for RGB channels below −1e−10 "
           "of peak magnitude and check that raising Strength never increases absolute chroma.")
_COST = ("Times are medians of seven synchronized CPU calls on 4,096 signed pixels after compilation "
         "and warm-up. XLA operation estimates per pixel include amortized setup. Output includes "
         "the Grade and AP1 compression. These figures depend on the worker and compiler. "
         "Table storage covers all three gamuts in the fitter.")


def _aggregate(rows):
    groups = {}
    for mode in ("xyz", "aces"):
        group = [r for r in rows if r["mode"] == mode]
        groups[mode] = {
            split: {k: mean(row["losses"][split][k] for row in group) for k in _METRICS}
            for split in _SPLITS
        }
    groups["both"] = {
        split: {k: .5 * (groups["xyz"][split][k] + groups["aces"][split][k]) for k in _METRICS}
        for split in _SPLITS
    }
    return groups


def _summarize(report):
    return _matched(report, _IDS, _BUDGETS)


def summarize_refits(report):
    """Require all three 250-step continuous fits, with identical grade sets."""
    return _matched(report, _REFITS, (_STEPS,))


def _matched(report, ids, budgets):
    models = {m["id"]: m for m in report["models"]}
    if (len(report["models"]) != len(ids) or set(models) != set(ids) or
            any(m["space"] != key.rsplit("-", 1)[0] for key, m in models.items())):
        raise ValueError("Expected one matched layout per model ID")
    reference = models[ids[0]]
    grades = sorted({(f["mode"], f["grade"]) for f in reference["fits"]}, reverse=True)
    if len(grades) != 9 or [m for m, _ in grades] != ["xyz"] * 2 + ["aces"] * 7:
        raise ValueError("Expected two open and seven display grades")
    expected = {(steps, mode, name) for steps in budgets for mode, name in grades}
    summary = []
    for key in ids:
        model = models[key]
        fits = model["fits"]
        if (len(fits) != len(expected) or {(r["steps"], r["mode"], r["grade"]) for r in fits} != expected):
            raise ValueError(f"Mismatched budgets or grades for {key}")
        issues = list(model["behavior"]["failures"])
        for row in fits:
            for split in _SPLITS:
                scores = row["losses"][split]
                if not all(isfinite(scores[k]) and scores[k] >= 0. for k in _METRICS):
                    raise ValueError(f"Invalid score for {key}")
            label = f'{row["grade"]} at {row["steps"]} steps'
            if (len(row["inverse"]) != 2 or not isfinite(row["inverse_error"]) or
                    row["inverse_error"] != max(q["error"] for q in row["inverse"])):
                raise ValueError(f"Missing or mismatched inverse results for {label}")
            for q in row["inverse"]:
                if (not isfinite(q["error"]) or (q["error"] > 2.e-8) != bool(q["failures"]) or
                        not 0 <= q["supported_failures"] <= q["failures"] <= q["samples"]):
                    raise ValueError(f"Invalid inverse probes for {label}")
            issues.extend(f"{label} {reason}" for reason in row.get("failures", ()))
        totals, counts, vetoes = {}, {}, []
        for steps in budgets:
            rows = [r for r in fits if r["steps"] == steps]
            totals[steps] = _aggregate(rows)
            if ids == _REFITS:
                totals[steps]["equal"] = {
                    split: {k: mean(r["losses"][split][k] for r in rows) for k in _METRICS}
                    for split in _SPLITS
                }
            counts[steps] = {k: sum(q[k] for r in rows for q in r["inverse"])
                             for k in ("failures", "samples", "supported_failures")}
            for index, (chart, problems) in enumerate(((256, issues), (512, vetoes))):
                failed = sum(r["inverse"][index]["failures"] > 0 for r in rows)
                if failed:
                    problems.append(f"{chart} inverse at {steps} steps ({failed}/{len(rows)} grades)")
        summary.append(dict(model, totals=totals, inverse_counts=counts, selection_issues=issues,
                            issues=issues + vetoes))
    return summary


def refit_result(models):
    """Rank forward scores separately on both charts. Keep inversion in diagnostics."""
    def rank(split):
        def score(m):
            return m["totals"][_STEPS]["both"][split]["mix"]

        return " → ".join(f'{m["name"]} ({score(m):.6g})' for m in sorted(models, key=score))

    return (f'Photographic holdout, lowest error first — {rank("holdout")}. '
            f'Independent validation — {rank("validation")}.')


def _result(models):
    """Select on photographic holdout. Use validation once, without re-ranking."""
    def error(row, split):
        return row["totals"][100]["both"][split]["mix"]

    refs = [m for m in models if m["space"] == "cam"]
    if any(m["issues"] for m in refs):
        return "Resolve the PG 0.1 reference check failures before comparing working spaces."
    eligible = [m for m in models if m["space"] != "cam" and not m["selection_issues"]]
    if not eligible:
        return "Keep PG 0.1. No alternative passed every pre-validation diagnostic."
    best = min(eligible, key=lambda m: error(m, "holdout"))
    if error(best, "holdout") >= min(error(r, "holdout") for r in refs):
        return "Keep PG 0.1. No passing alternative beat both PG 0.1 layouts on photographic holdout."
    if best["issues"]:
        return f'Keep PG 0.1. {best["name"]} failed the independent validation inverse check.'
    if error(best, "validation") >= min(error(r, "validation") for r in refs):
        return (f'Keep PG 0.1. {best["name"]} led on photographic holdout, but the improvement over '
                "both PG 0.1 layouts did not repeat on independent validation.")
    return (f'{best["name"]} merits further study. It led the passing alternatives on photographic '
            "holdout and beat both PG 0.1 layouts again on independent validation.")


def _delta(value, base):
    return f"{value / base - 1.:+.2%}" if base else "—"


def _leaders(models, steps=100):
    def best(group, split):
        return min(models, key=lambda m: m["totals"][steps][group][split]["mix"])["name"]

    if steps == _STEPS:
        winners = {best(group, split) for group in ("xyz", "aces") for split in _REPLAY_SPLITS}
        if len(winners) == 1:
            return f"{winners.pop()} led both Open XYZ and display grades on both photographic charts."
        return (f'Open XYZ leaders were {best("xyz", "holdout")} on holdout and {best("xyz", "validation")} '
                f'on validation. Display leaders were {best("aces", "holdout")} and '
                f'{best("aces", "validation")}, respectively.')
    return (f'At {steps} steps, {best("both", "holdout")} had the lowest photographic holdout error. '
            f'{best("both", "validation")} had the lowest balanced validation error. '
            f'On that chart, {best("xyz", "validation")} led on Open XYZ and '
            f'{best("aces", "validation")} led on display grades.')


def _constraints(models):
    for m in models:
        if m.get("boundaries"):
            yield m["name"] + " reaches " + ", ".join(m["boundaries"]) + "."


def _chart_notes(models):
    for steps in models[0]["totals"]:
        probes = [q for m in models for f in m["fits"] if f["steps"] == steps for q in f["inverse"]]
        total = sum(q["failures"] for q in probes)
        if total:
            negative = total - sum(q["nonnegative_failures"] for q in probes)
            weight = max(q["photo_fraction"] for q in probes)
            yield (f"At {steps} steps, {negative} of {total} inverse misses across all layouts had "
                   f"a negative AP1 source channel. Misses represented at most {weight:.6%} of the "
                   "photographic weight in any one grade on either chart.")


def _inverse_notes(models):
    for m in models:
        b = m["behavior"]
        row = b.get("worst", {}).get("forward")
        if row and row["above_limit"]:
            yield (f'{m["name"]} exceeded the forward → inverse limit for {row["above_limit"]} of '
                   f'{b["samples"]:,} signed probes. At the worst AP1 source {row["source"]}, '
                   f'varying each graded channel by up to one float64 ULP gave a normalized '
                   f'peak-to-peak spread of {row["ulp_spread"]:.3g} after inversion.')


def _percentage(value):
    if value is not None and 0. < value < 1.e-8:
        return f"{100. * value:.3g}%"
    return "—" if value is None else f"{value:.7%}"


def _density_note(gamuts):
    if not gamuts or not all("lowest_cell" in g for g in gamuts.values()):
        return ""
    minimum = min(g["min_log_slope"] for g in gamuts.values())
    note = (f"Across the JMh tables and the full Density range, the log slope of output M "
            f"against retained relative colorfulness is at least {minimum:.4f}. "
            "Increasing Strength cannot raise absolute M.")
    cells = [g["lowest_cell"] for g in gamuts.values()]
    if all(c["table_log_slope"] < 0. < c["direct_log_slope"] for c in cells):
        nits = mean(c["nits"] for c in cells)
        note += (f" Near {nits:,.0f} neutral-equivalent nits, the worst cell in each table has a "
                 "small local drop in capacity as J rises. The direct boundary grows there. "
                 "This difference comes from the table approximation.")
    return note


def _optimizer_notes(model, placement):
    """Count solver stops, including physical recovery. Pilot work has a different budget."""
    notes = []
    if placement:
        selected = placement["best"]
        status = "converged" if selected["converged"] else "stopped"
        notes.append(f'The selected layout {status} after {selected["iterations"]} iterations '
                     f'({selected["stop"]}).')
    records = [row["optimizer"] for row in model["fits"] if "optimizer" in row]
    if records:
        main = [trial for r in records for trial in r["fit"]["work"]]
        extra = [trial for r in records if r["linear"]["fallback"] for trial in r["linear"]["fallback"]["work"]]
        for label, work in (("Main starts", main), ("Constrained Linear starts", extra)):
            if not work:
                continue
            counts = Counter(item["termination"] for item in work)
            notes.append(f"{label} ({len(work)}) — " +
                         ", ".join(f"{n} × {reason}" for reason, n in sorted(counts.items())) + ".")
    hits = [f'{f["grade"]} ({", ".join(f["hits"])})' for f in model["fits"] if f["hits"]]
    if hits:
        notes.append("Slider limits were reached in " + ", ".join(hits) + ".")
    else:
        notes.append("No fitted sliders reached a non-default limit.")
    return model["name"] + " — " + " ".join(notes)


def _replay_markdown(models, replay):
    """Display score contributions with their original mass, never as conditional MSE."""
    names = " | ".join(m["name"] for m in models)

    def scores(record):
        return " | ".join(f'{record[m["space"]]:.7g}' for m in models)

    yield "## Per-grade photographic error"
    yield ""
    yield "Each cell gives holdout / validation. The first row weights all nine grades equally."
    yield ""
    yield f"| Grade | {names} |"
    yield "|---|---:|---:|---:|"
    for grade, row in [("Equal grades", {s: replay["totals"][s]["Equal grades"] for s in _REPLAY_SPLITS}),
                       *replay["grades"].items()]:
        pairs = [" / ".join(f'{row[s]["double"][m["space"]]:.6g}' for s in _REPLAY_SPLITS) for m in models]
        yield f'| {grade} | {" | ".join(pairs)} |'
    yield ""
    yield "## Signed AP1 contributions"
    yield ""
    yield _CONTRIBUTIONS
    yield ""
    yield f"| Split | Source AP1 | Weight | {names} |"
    yield "|---|---|---:|---:|---:|---:|"
    for split in _REPLAY_SPLITS:
        for part, label in (*_SIGNS, ("below_minus_1e_5", "Subset below −0.00001")):
            data = replay["totals"][split]["balanced"][part]
            yield f'| {split} | {label} | {data["weight"]:.5%} | {scores(data)} |'
    yield ""
    yield "## Precision replay"
    yield ""
    yield _PRECISION
    yield ""
    yield f"| Split | Forward fit | {names} |"
    yield "|---|---|---:|---:|---:|"
    for split in _REPLAY_SPLITS:
        for key, bits in (("double", 64), ("single", 32)):
            yield f'| {split} | float{bits} | {scores(replay["totals"][split]["balanced"][key])} |'
    yield ""
    yield "| Open inverse | AP1 source | Model | Samples | Photo p99 | Photo p99.9 | Worst with photo weight | Worst overall |"
    yield "|---|---|---|---:|---:|---:|---:|---:|"
    for key, precision in _PRECISIONS:
        for part, label in ((None, "All"), *_SIGNS):
            for m in models:
                row = replay[key][m["space"]]
                if part:
                    row = row[part]
                values = ["—" if row[k] is None else f"{row[k]:.6g}" for k in
                          ("photo_p99", "photo_p999", "supported_max", "maximum")]
                yield f'| {precision} | {label} | {m["name"]} | {row["samples"]:,} | {" | ".join(values)} |'
    yield ""
    yield f"| Open inverse | Above threshold (count and photo weight) | {names} |"
    yield "|---|---:|---:|---:|---:|"
    for key, precision in _PRECISIONS:
        stats = [replay[key][m["space"]]["thresholds"] for m in models]
        for threshold in stats[0]:
            cells = [f'{q[threshold]["count"]:,} ({_percentage(q[threshold]["photo_fraction"])})' for q in stats]
            yield f'| {precision} | {threshold} | {" | ".join(cells)} |'
    yield ""
    yield "## Optimizer convergence and slider limits"
    yield ""
    yield ("Counts include both main starts and any constrained Linear refits. Pilots are excluded. "
           "Reaching the iteration limit leaves convergence unconfirmed.")
    yield ""
    for m in models:
        yield m["optimizer_notes"]
        yield ""


def _markdown(models, verdict, gamuts, *, replay=None, jmh_gamuts=None):
    refits = replay is not None
    yield "# " + _TITLE
    yield ""
    yield verdict
    yield ""
    yield _leaders(models, _STEPS if refits else 100)
    yield ""
    yield _REFIT_NAMES if refits else _NAMES
    yield ""
    yield (_REFIT_RANK if refits else _LEGACY_RANK) + " " + _LIMITS
    yield ""
    yield _SCORING
    yield ""
    for steps in models[0]["totals"]:
        yield f"## {steps} steps"
        yield ""
        comparisons = "vs PG refit" if refits else "vs PG | vs PG refit"
        yield (f"| Model | Train | Holdout | {comparisons} | Validation | {comparisons} | "
               "Uniform holdout | Uniform validation |")
        yield "|---|" + "---:|" * (7 if refits else 9)
        references = [m["totals"][steps]["both"] for m in models if m["space"] == "cam"]
        for m in models:
            scores = m["totals"][steps]["both"]
            cells = [m["name"]]
            for split in _SPLITS:
                value = scores[split]["mix"]
                cells.append(f"{value:.5g}")
                if split in ("holdout", "validation"):
                    cells.extend(_delta(value, ref[split]["mix"]) for ref in references)
            yield "| " + " | ".join(cells) + " |"
        yield ""
        yield "Each pair gives photographic holdout / validation. Hits count slider endpoints across grades."
        yield ""
        yield "| Model | Open XYZ | Display | modCAM16-UCS | Oklab | Oklch+ | Hits | Worst inverse | Inverse misses / probes | Photo misses |"
        yield "|---|" + "---:|" * 9
        for m in models:
            totals = m["totals"][steps]
            rows = [f for f in m["fits"] if f["steps"] == steps]
            cells = [m["name"]]
            for mode, k in (("xyz", "mix"), ("aces", "mix"), *(("both", k) for k in _METRICS[:3])):
                cells.append(" / ".join(f"{totals[mode][s][k]:.5g}" for s in ("holdout", "validation")))
            counts = m["inverse_counts"][steps]
            cells.extend([str(sum(len(r["hits"]) for r in rows)), f'{max(r["inverse_error"] for r in rows):.2g}',
                          f'{counts["failures"]:,} / {counts["samples"]:,}', str(counts["supported_failures"])])
            yield "| " + " | ".join(cells) + " |"
        yield ""
    if refits:
        yield from _replay_markdown(models, replay)
    yield "## Landmarks"
    yield ""
    yield ("Lightness positions use neutral-equivalent nits. The saturation pivot is dimensionless. "
           "The offline viewer also shows native coordinates and stops from 203 nits.")
    yield ""
    yield "| Position | " + " | ".join(m["name"] for m in models) + " |"
    yield "|---|" + "---:|" * len(models)
    for label in models[0]["landmarks"]:
        cells = [label]
        for m in models:
            landmark = m["landmarks"][label]
            value = landmark["nits"] if landmark["nits"] is not None else landmark["native"]
            cells.append(f"{value:.6g}")
        yield "| " + " | ".join(cells) + " |"
    yield ""
    yield " ".join(_constraints(models)) or "No layout constraint was active."
    yield ""
    if gamuts or jmh_gamuts:
        yield "## Gamut boundary approximation"
        yield ""
        yield _REFIT_CONE if refits else _CONE
        yield ""
        yield "| Space | Gamut | 99th percentile loss | Maximum loss | Worst hue |"
        yield "|---|---|---:|---:|---:|"
        for space, data in (("Oklab", gamuts), ("JMh", jmh_gamuts or {})):
            for name, row in data.items():
                yield (f'| {space} | {name} | {row["p99_loss"]:.5%} | {row["max_loss"]:.5%} | '
                       f'{row["worst_hue"]:.4f}° |')
        yield ""
        if note := _density_note(jmh_gamuts):
            yield note
            yield ""
    yield "## Behavior and cost"
    yield ""
    yield _CHECKS
    yield ""
    yield "| Model | Reset | Forward → inverse | Inverse → forward | Negative RGB | Reversals | Issues |"
    yield "|---|---:|---:|---:|---:|---:|---|"
    for m in models:
        b = m["behavior"]
        counts = [sum(row[k] for row in b["gamuts"].values()) for k in ("negative", "chroma_reversals")]
        yield (f'| {m["name"]} | {b["reset_error"]:.2g} | {b["inverse_error"]:.2g} | {b["reverse_error"]:.2g} '
               f'| {counts[0]} | {counts[1]} | {", ".join(m["issues"]) or "None"} |')
    yield ""
    for note in (*_chart_notes(models), *_inverse_notes(models)):
        yield note
        yield ""
    yield _COST
    yield ""
    yield "| Model | Open ms | Inverse ms | Output ms | Open FLOPs | Open transcendental ops | Tables (KiB) |"
    yield "|---|" + "---:|" * 6
    for m in models:
        cost = m["behavior"]["cost"]
        ms = " | ".join(f'{cost[k]["median_ms"]:.3f}' for k in ("open", "inverse", "output"))
        yield (f'| {m["name"]} | {ms} | {cost["open"]["flops"]:.1f} | '
               f'{cost["open"]["transcendentals"]:.1f} | {m["behavior"]["table_bytes"] / 1024:g} |')
    yield ""
    yield ("Open index.html offline for per-grade errors, slider settings and travel, fitted landmarks, "
           "control sensitivity and overlap, Output checks and response plots.")
    yield ""


def _embedded(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")


def write(outdir, report):
    refits = report.get("format") == "pg01-jmh-v1"
    models = summarize_refits(report) if refits else _summarize(report)
    verdict = refit_result(models) if refits else _result(models)
    replay = report["replay"] if refits else None
    if refits:
        for model in models:
            placement = report.get("placements", {}).get(model["space"])
            model["optimizer_notes"] = _optimizer_notes(model, placement)
    audit = report.get("audit", {})
    gamuts = (audit["oklch"] if refits else audit).get("gamuts", {})
    jmh_gamuts = audit["jmh"]["gamuts"] if refits else {}
    margins = [f'{space} {name} loses {row["p99_loss"]:.5%} at p99 and at most {row["max_loss"]:.5%} '
               f'at {row["worst_hue"]:.4f}°.' for space, data in (("Oklab", gamuts), ("JMh", jmh_gamuts))
               for name, row in data.items()]
    # Keep full optimization traces in report.json. The offline viewer needs
    # only the scalar diagnostics and exported settings for each frozen fit.
    viewer = [dict(m, fits=[{k: v for k, v in row.items() if k != "optimizer"} for row in m["fits"]])
              for m in models]
    budgets = "".join(f"<option>{steps}</option>" for steps in sorted(models[0]["totals"], reverse=True))
    page = (_PAGE.replace("@TITLE@", _TITLE).replace("@VERDICT@", escape(verdict))
            .replace("@SCORING@", _SCORING).replace("@CHECKS@", _CHECKS).replace("@COST@", _COST)
            .replace("@LIMITS@", _LIMITS).replace("@NAMES@", _REFIT_NAMES if refits else _NAMES)
            .replace("@LEADERS@", escape(_leaders(models, _STEPS if refits else 100)))
            .replace("@RANK@", _REFIT_RANK if refits else _LEGACY_RANK)
            .replace("@BUDGETS@", budgets)
            .replace("@COMPARISON@", "The change column compares each row with the PG refit." if refits else
                     "The two change columns compare each row with the unchanged PG model and its refit.")
            .replace("@LAYOUT@", "" if refits else "Fixed layouts match PG light levels. ")
            .replace("@CONSTRAINTS@", escape(" ".join(_constraints(models))))
            .replace("@INVERSE@", escape(" ".join([*_chart_notes(models), *_inverse_notes(models)])))
            .replace("@CONE@", escape(" ".join([_REFIT_CONE if refits else _CONE, *margins,
                                                 _density_note(jmh_gamuts)]).strip()))
            .replace("@DETAILS@", _REPLAY_PANEL if refits else _TAIL_PANEL)
            .replace("@CONTRIBUTIONS@", _CONTRIBUTIONS).replace("@PRECISION@", _PRECISION)
            .replace("@REPLAY@", _embedded(replay))
            .replace("@DATA@", _embedded(viewer)))
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True, parents=True)
    (outdir / "index.html").write_text(page, encoding="utf-8")
    lines = _markdown(models, verdict, gamuts, replay=replay, jmh_gamuts=jmh_gamuts)
    (outdir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


_TAIL_PANEL = """<p>Oklch+ continuation use on the validation chart, before grading and after the open Grade.
The continuation starts at Oklab chroma 0.34. Uniform and photographic fractions use the same frozen settings.</p>
<div class="frame" id="tails"></div>"""

_REPLAY_PANEL = """<h2>Optimizer convergence and slider limits</h2>
<div id="optimizer"></div>
<h2 id="precision">Signed AP1 and precision replay</h2>
<p>@CONTRIBUTIONS@ Choose a group or a single grade to inspect its contributions.</p>
<div class="bar"><label>Photographic scores<select id="population"></select></label></div>
<div class="frame" id="contributions"></div>
<p>@PRECISION@</p>
<div class="bar"><label>Inverse sample<select id="sample"></select></label>
<label>Source AP1<select id="sign"><option value="all">All colors</option>
<option value="nonnegative">All channels ≥ 0</option><option value="signed">Any channel &lt; 0</option></select></label></div>
<div class="frame" id="roundtrip"></div><div class="frame" id="thresholds"></div>"""


_PAGE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
:root{color-scheme:dark;--ink:#ebeff5;--quiet:#acb8ca;--line:#374354;--card:#19222e}
*{box-sizing:border-box}
body{background:#0e151e;color:var(--ink);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1340px;padding:2.4rem 4vw}
h1{font-size:clamp(1.7rem,4vw,2.8rem);letter-spacing:-.03em;line-height:1.16;margin:.35rem 0 1rem}
h2{font-size:1.4rem;margin:2.4rem 0 .4rem} p{max-width:94ch;color:var(--quiet);margin:.65rem 0}
strong{color:#86dfc4}nav,.bar{display:flex;gap:.75rem 1.2rem;align-items:center;flex-wrap:wrap}
nav{margin:1.4rem 0}a{color:#afd4ff;text-underline-offset:.2em}
label{display:flex;gap:.45rem;align-items:center}
select,input,button{font:inherit;font-size:14px;color:inherit;background:var(--card);border:1px solid #495973;
border-radius:6px;padding:.42rem;max-width:100%}button,select{cursor:pointer}input[type=range]{width:100%}
.frame{overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:.7rem;margin:1rem 0}
table{width:100%;font-size:13px;white-space:nowrap;border-spacing:0;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:.65rem .8rem}th{background:#223043;color:#d3e5fc;font-weight:600}
td{border-top:1px solid var(--line)}tr:hover td{background:#202e3e}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:#1c2735}
#sliders{max-height:66vh}thead th{position:sticky;top:0;z-index:1}thead th:first-child{z-index:2}
#checks td:last-child{white-space:normal;min-width:10rem}
#graph{display:block;width:100%;touch-action:pan-y}#legend{font-size:14px;margin:.8rem 0}
small{letter-spacing:.12em;color:var(--quiet);text-transform:uppercase}
@media(max-width:650px){body{padding:1rem .8rem}td,th{padding:.5rem}td:first-child,th:first-child{position:static}
label{max-width:100%;flex-wrap:wrap}}
</style>
<header><small>Appearance study / LUT fit</small><h1>@TITLE@</h1>
<strong>@VERDICT@</strong>
<p>@LEADERS@</p>
<p>@RANK@ @LIMITS@</p>
<p>PG 0.1 uses the modCAM16 chart with its H–K correction. @NAMES@</p></header>
<nav><a href="#fit">Fit errors</a><a href="#layout">Landmarks</a><a href="#plots">Response curves</a>
<a href="#controls">Sliders</a><a href="#diagnostics">Checks and timing</a></nav>
<h2 id="fit">Fit errors</h2>
<p>@SCORING@ The photo profile was built using modCAM16-UCS distances. Uniform scores replace the sample
weights while keeping the same metric normalizers. Negative changes favor the row.</p>
<div class="bar">
<label>Steps<select id="steps">@BUDGETS@</select></label>
<label>Metric<select id="metric"><option value="mix">Mix</option><option value="cam">modCAM16-UCS</option>
<option value="oklch">Oklab</option><option value="oklch-plus">Oklch+</option></select></label>
<label>Split<select id="split"><option value="holdout">256 holdout</option><option value="validation">512 validation</option>
<option value="uniform_holdout">Uniform holdout</option><option value="uniform_validation">Uniform validation</option>
<option value="train">256 training</option></select></label>
<label>Grade group<select id="group"><option value="both">Balanced</option><option value="xyz">Open XYZ</option>
<option value="aces">Display</option></select></label></div>
<div class="frame" id="totals"></div>
<p>Per-grade normalized errors for the selected metric and split. @COMPARISON@</p>
<div class="frame" id="grades"></div>
<h2 id="layout">Landmarks</h2>
<p>@LAYOUT@Refit layouts are shared across all nine grades in a given space.
The saturation pivot is dimensionless. Only positions on the lightness axis have equivalent nits and EV.
@CONSTRAINTS@</p>
<div class="bar"><label>Units<select id="units"><option value="nits">Neutral nits</option>
<option value="ev">EV from 203 nits</option><option value="native">Native</option></select></label></div>
<div class="frame" id="landmarks"></div>
<h2 id="plots">Response curves</h2>
<p>These probes change just the named sliders at reset and use common scene-linear AP1 inputs.
Wheel and saturation sweeps hold Y at 36 nits. The wheel mixes in 25% white.
The blue highlight and compression sweeps use 98% saturation. Hue is measured around D65 in CIE u′v′.</p>
<div class="bar"><select id="curve" aria-label="Response"></select><button id="all">Show all</button></div>
<div class="bar" id="legend"></div>
<div class="frame"><svg viewBox="0 0 900 330" id="graph" role="img" aria-label="Response comparison"></svg></div>
<input id="cursor" type="range" min="0" step="1" aria-label="Sample on curve">
<div class="frame" id="values"></div>
<h2 id="controls">Slider behavior and fitted values</h2>
<p>Response measures the RMS AP1 change from 1% of slider travel around a common mixed grade with
Output active. Each sample is divided by its original peak magnitude, floored at 0.001.
Overlap is the signed cosine with the closest other response by magnitude.
Similar responses here can still differ on other grades.</p>
<div class="bar">
<label>Show<select id="field"><option value="rms">RMS response</option><option value="cosine">Closest response</option>
<option value="probe">Probe center</option><option value="controls">Fitted values</option>
<option value="travel">Travel remaining ↓ / ↑</option></select></label>
<label>Grade<select id="grade"></select></label><label>Filter<input id="filter" type="search" placeholder="e.g. warp"></label>
</div>
<p id="settings"></p><div class="frame" id="sliders"></div>
<h2 id="diagnostics">Checks and timing</h2>
<p>@CHECKS@ Hit and fitted inverse columns follow the selected step budget.
The issue column includes all budgets.</p>
<div class="frame" id="checks"></div>
<p>@INVERSE@</p>
<p>Each gamut cell shows the lowest channel as a fraction of peak magnitude, the number of negative samples,
and the number of absolute chroma reversals.</p>
<div class="frame" id="gamut"></div>
<p>@CONE@</p>
<p>@COST@</p><div class="frame" id="cost"></div>
@DETAILS@
<script id="models" type="application/json">@DATA@</script>
<script id="replay" type="application/json">@REPLAY@</script>
<script>
"use strict";
const el=id=>document.getElementById(id), models=JSON.parse(el('models').textContent);
const replay=JSON.parse(el('replay').textContent);
const names=models.map(m=>m.name), namesOf=obj=>Object.keys(obj);
const fmt=x=>x==null?'—':Number(x.toPrecision(5)).toString();
const pct=x=>x==null?'—':(100*x).toFixed(2)+'%';
const delta=(x,b)=>b?(x>b?'+':'')+pct(x/b-1):'—';
function add(tag,parent,text){
  const node=document.createElement(tag); node.textContent=text; parent.append(node); return node;
}
function table(id,headers,rows){
  const container=el(id); container.replaceChildren();
  const t=add('table',container,''), head=t.createTHead().insertRow(), body=t.createTBody();
  headers.forEach(h=>add('th',head,h));
  for(const row of rows){const tr=body.insertRow(); row.forEach(v=>add('td',tr,v));}
}
const selected=m=>m.fits.filter(f=>f.steps===Number(el('steps').value));
const row=(m,grade)=>selected(m).find(f=>f.grade===grade);
const filters=['steps','metric','split','group'];
selected(models[0]).forEach(f=>add('option',el('grade'),f.grade));
function refresh(){
  const [steps,metric,split,group]=filters.map(key=>el(key).value);
  const score=(m,mode)=>m.totals[steps][mode][split][metric];
  const refs=models.filter(m=>m.space==='cam'),changes=refs.map(m=>m.id==='cam-fixed'?'vs PG':'vs PG refit');
  table('totals',['Model','Selected',...changes,'Open XYZ','Display','Balanced'],models.map(m=>{
    const x=score(m,group);
    return [m.name,fmt(x),...refs.map(ref=>delta(x,score(ref,group))),...['xyz','aces','both'].map(s=>fmt(score(m,s)))];
  }));
  table('grades',['Grade',...names],selected(models[0]).filter(f=>group==='both'||group==='equal'||group===f.mode)
    .map(f=>[f.grade,...models.map(m=>fmt(row(m,f.grade).losses[split][metric]))]));
  table('checks',['Model','Reset','F → I','I → F','Fitted inverse','Misses / probes','Photo misses','Tone','Hits','Issues'],models.map(m=>{
    const b=m.behavior, fs=selected(m), c=m.inverse_counts[steps];
    return [m.name,...[b.reset_error,b.inverse_error,b.reverse_error,Math.max(...fs.map(f=>f.inverse_error))].map(fmt),
      c.failures+' / '+c.samples.toLocaleString('en-US'),c.supported_failures,
      b.tone_monotone?'Pass':'Fail',fs.flatMap(f=>f.hits).length,m.issues.join(', ')||'None'];
  }));
  sliders();
  if(replay)return;
  const plus=models.filter(m=>m.space==='oklch-plus');
  const weights=['uniform','photo'];
  table('tails',['Grade',...plus.flatMap(m=>weights.map(w=>m.name+' · '+w+' input / graded'))],selected(models[0]).map(f=>{
    return [f.grade,...plus.flatMap(m=>weights.map(w=>{
      const t=row(m,f.grade).tail_fraction,s=w==='photo'?'_photo':'';
      return t?pct(t['input'+s])+' / '+pct(t['graded'+s]):'—';
    }))];
  }));
}
function contributions(){
  const scope=el('population').value, grade=replay.grades[scope], rows=[];
  for(const split of ['holdout','validation']){
    const data=grade?grade[split]:replay.totals[split][scope];
    for(const [key,label] of [['double','All · float64'],['single','All · float32'],
        ['nonnegative','All channels ≥ 0'],['signed','Any channel < 0'],['below_minus_1e_5','Subset below −0.00001']]){
      const part=data[key];
      rows.push([split,label,pct(part.weight),...models.map(m=>fmt(part[m.space]))]);
    }
  }
  table('contributions',['Split','Source AP1','Weight',...names],rows);
}
function precision(){
  const sample=replay.grades[el('sample').value]||replay, sign=el('sign').value;
  const rows=[],limits=[];
  for(const [key,label] of [['inverse64','float64'],['inverse','float32']]){
    const data=models.map(m=>sample[key][m.space]).map(r=>sign==='all'?r:r[sign]);
    data.forEach((r,i)=>rows.push([label,names[i],r.samples.toLocaleString('en-US'),
      ...[r.photo_p99,r.photo_p999,r.supported_max,r.maximum].map(fmt)]));
    for(const t of Object.keys(data[0].thresholds)){
      limits.push([label,t,...data.map(r=>{
        const q=r.thresholds[t];
      const x=q.photo_fraction;
      const share=x==null?'—':(x>0&&x<1e-8?(100*x).toPrecision(3):(100*x).toFixed(7))+'%';
        return q.count.toLocaleString('en-US')+' ('+share+')';
      })]);
    }
  }
  table('roundtrip',['Precision','Model','Probes','Photo p99','Photo p99.9','Worst with weight','Worst overall'],rows);
  table('thresholds',['Precision','Above threshold',...names],limits);
}
if(replay){
  models.forEach(m=>add('p',el('optimizer'),m.optimizer_notes));
  add('option',el('group'),'Equal grades').value='equal';
  add('a',document.querySelector('nav'),'Signed AP1 and precision').href='#precision';
  for(const label of Object.keys(replay.totals.holdout))add('option',el('population'),label);
  el('population').value='balanced';
  add('option',el('sample'),'All grades').value='';
  for(const grade of Object.keys(replay.grades)){
    add('option',el('population'),grade);add('option',el('sample'),grade);
  }
  el('population').onchange=contributions;el('sample').onchange=precision;el('sign').onchange=precision;
  contributions();precision();
}
function landmarks(){
  table('landmarks',['Position',...names],namesOf(models[0].landmarks)
    .map(k=>[k,...models.map(m=>fmt(m.landmarks[k][el('units').value]))]));
}
function sliders(){
  const field=el('field').value, grade=el('grade').value, filter=el('filter').value.trim().toLowerCase().replaceAll(' ','_');
  const fitted=['controls','travel'].includes(field);
  el('grade').disabled=!fitted;
  el('settings').textContent=fitted?grade+' · '+el('steps').value+' steps. A dot (•) marks a slider endpoint.':
    models[0].behavior.response_samples+' synthetic samples. These probes are independent of the selected fit.';
  const controls=namesOf(models[0].behavior.responses).filter(k=>k.includes(filter));
  table('sliders',['Slider',...names],controls.map(k=>[k,...models.map(m=>{
    const r=m.behavior.responses[k], f=row(m,grade);
    if(field==='rms') return fmt(r.rms);
    if(field==='cosine') return r.neighbor?fmt(r.cosine)+' · '+r.neighbor:'—';
    if(field==='probe') return fmt(m.behavior.controls[k]);
    const v=f[field][k], marker=f.hits.includes(k)?' •':'';
    if(v==null) return '—';
    return (field==='travel'?v.map(pct).join(' / '):fmt(v))+marker;
  })]));
}
const colors=['#81d1ff','#f6be63','#f293b9','#69e7c9','#f38b49','#b99af6'];
const toggles=models.map((m,i)=>{
  const label=add('label',el('legend'),''), input=add('input',label,'');
  input.type='checkbox';input.checked=true;input.onchange=graph;label.style.color=colors[i];
  add('span',label,m.name);return input;
});
const curves=namesOf(models[0].behavior.curves);
curves.forEach(c=>add('option',el('curve'),c));
const svg=el('graph'), cursor=el('cursor'), left=98, width=775;
function draw(tag,attrs,text=''){
  const item=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [k,v] of Object.entries(attrs)) item.setAttribute(k,v);
  item.textContent=text;svg.append(item);
}
function graph(){
  const data=models.map(m=>m.behavior.curves[el('curve').value]), first=data[0];
  const enabled=data.map((_,i)=>i).filter(i=>toggles[i].checked);
  if(!enabled.length){toggles[0].checked=true;enabled.push(0);}
  const ys=enabled.flatMap(i=>data[i].y), lo=Math.min(...ys), hi=Math.max(...ys);
  const span=(hi-lo)||1, y=v=>274-230*(v-lo)/span, n=first.x.length-1, x=i=>left+width*i/n;
  cursor.max=n;
  svg.replaceChildren();
  function label(x,y,text,anchor='middle'){draw('text',{x,y,'text-anchor':anchor,fill:'#c6d4e8','font-size':14},text);}
  label(12,23,first.y_label,'start');label(left+width/2,321,first.x_label);
  for(let i=0;i<=4;i++){
    const v=lo+span*i/4, j=Math.round(n*i/4);
    draw('line',{x1:left,x2:left+width,y1:y(v),y2:y(v),stroke:'#38495e'});
    label(left-9,y(v)+5,Number(v.toPrecision(4)),'end'); label(x(j),297,fmt(first.x[j]));
  }
  for(const i of enabled) draw('polyline',{points:data[i].y.map((v,j)=>x(j)+','+y(v)).join(' '),
    stroke:colors[i],fill:'none','stroke-width':2.6,'stroke-dasharray':i<3?'none':'7 4'});
  const at=Number(cursor.value);
  draw('line',{x1:x(at),x2:x(at),y1:36,y2:274,stroke:'#dce4ee'});
  for(const i of enabled) draw('circle',{cx:x(at),cy:y(data[i].y[at]),r:4,fill:colors[i]});
  table('values',[first.x_label,...enabled.map(i=>names[i])],[[fmt(first.x[at]),...enabled.map(i=>fmt(data[i].y[at]))]]);
}
function point(event){
  const u=(event.clientX-svg.getBoundingClientRect().left)*900/svg.getBoundingClientRect().width;
  cursor.value=Math.round((u-left)/width*Number(cursor.max));graph();
}
svg.onpointerdown=point;
svg.onpointermove=event=>{if(event.pointerType==='mouse'||event.buttons)point(event);};
el('all').onclick=()=>{toggles.forEach(t=>t.checked=true);graph();};
el('curve').onchange=graph;cursor.oninput=graph;
el('units').onchange=landmarks;el('field').onchange=sliders;el('grade').onchange=sliders;el('filter').oninput=sliders;
filters.forEach(k=>el(k).onchange=refresh);
const gamuts=namesOf(models[0].behavior.gamuts);
table('gamut',['Model',...gamuts],models.map(m=>[m.name,...gamuts.map(k=>{
  const g=m.behavior.gamuts[k];return fmt(g.minimum)+' / '+g.negative+' / '+g.chroma_reversals;
})]));
table('cost',['Model','Path','Median ms','FLOPs / pixel','Transcendentals / pixel','Tables (KiB)'],
  models.flatMap(m=>Object.entries(m.behavior.cost).map(([k,c])=>[m.name,k,fmt(c.median_ms),fmt(c.flops),
    fmt(c.transcendentals),k==='output'?fmt(m.behavior.table_bytes/1024):'—'])));
refresh();landmarks();graph();
</script></html>'''
