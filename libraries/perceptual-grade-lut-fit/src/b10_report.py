"""Compare continuous B10 replays with the frozen B09, S3 and A02 grades."""
import argparse
from math import isfinite
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b03_report, b08_layout, b09_decision, b09_layout, b09_metrics, b09_report, b10_model
from .a02_highlights import CODE as A02
from .b09_report import S3, pct


PARENT = "B09-024"
REFERENCES = {PARENT: PARENT, S3: "B07 S3", A02: "A02_1000"}
BUDGETS = {(2, 60): "warm", (4, 200): "cold"}
PARTS = ("fit", "holdout", "validation")
TRAVEL = ("travel", "stage_travel", "chart_travel")


def _pairs(row, parent):
    """Scores always come from the selected pixels, never from the penalized objective."""
    if (not row["chart"] or not row["validation_chart"] or row["chart"] == row["validation_chart"]
            or row["chart"] != parent["chart"] or row["validation_chart"] != parent["validation_chart"]
            or row["targets"].keys() != parent["targets"].keys()
            or sorted(t["mode"] for t in row["targets"].values()) != ["aces"] * 7 + ["xyz"] * 2):
        raise ValueError("Expected two distinct charts and the same nine grades")
    result = {}
    for grade, t in row["targets"].items():
        if (any(t[k] != parent["targets"][grade][k] for k in ("mode", "validation_retained", "validation_sha256"))
                or not t["validation_sha256"] or t["validation_retained"] <= 0
                or set(t["values"]) != set(run.OBJECTIVES)):
            raise ValueError(f"Changed grade, weighting or validation file for {grade}")
        for w, fit in t["values"].items():
            if not all(0. < fit[part][w]["loss"] < float("inf") for part in PARTS):
                raise ValueError(f"Invalid raw loss for {grade} / {w}")
            result[grade, w] = fit
    return result


def _change(value, reference):
    return 100. * (value / reference - 1.)


def _compare(pairs, reference):
    changes = []
    for (grade, w), fit in pairs.items():
        ref = reference[grade, w]
        delta = {part: _change(fit[part][w]["loss"], ref[part][w]["loss"]) for part in PARTS}
        changes.append(dict(grade=grade, weight=w, **delta))
    worst = max(changes, key=lambda r: r["holdout"])
    means = {part: fmean(r[part] for r in changes) for part in PARTS}
    means.update({w: fmean(r["holdout"] for r in changes if r["weight"] == w) for w in run.OBJECTIVES})
    means["worst"] = worst["holdout"]
    limits = {"holdout": 5., "photo": 5., "worst": 20.}
    failures = [k for k, cap in limits.items() if means[k] > cap + 1.e-12]
    return dict(**means, worst_grade=worst["grade"], worst_weight=worst["weight"],
                wins=sum(r["holdout"] < 0. for r in changes), validation_wins=sum(r["validation"] < 0. for r in changes),
                accuracy_passed=not failures, reasons=failures, pairs=changes)


def _omissions(pairs, budget):
    """Rerank on training after dropping one draw. Compare with that model's own full run."""
    starts, limit = budget
    changes = [[] for _ in range(starts)]
    for (grade, w), fit in pairs.items():
        omitted = fit["sensitivity"]["omit"]
        if (len(omitted) != starts or sorted(s["start"] for s in fit["starts"]) != list(range(starts))
                or any(not 0 <= s["iterations"] <= limit for s in fit["starts"])):
            raise ValueError("Mismatched optimizer budget")
        for i, score in enumerate(omitted):
            if (score["start"] == i or score["start"] not in (None, *range(starts))
                    or not 0. < score["holdout"] < float("inf")):
                raise ValueError("Invalid omitted-start sensitivity")
            changes[i].append(dict(grade=grade, weight=w, change=_change(score["holdout"], fit["holdout"][w]["loss"])))
    return [dict(omitted=i, mean=fmean(r["change"] for r in rows),
                 worst=max(rows, key=lambda r: r["change"]), pairs=rows) for i, rows in enumerate(changes)]


def _travel(rows):
    """Retain missing chart support and minima even if the old-stop gate passes."""
    audit = b09_metrics.stops(rows)
    active = [dict(grade=g, weight=w, name=name, **c)
              for g, w, fit in rows for name, c in fit["audit"]["controls"].items() if b09_metrics.active(c)]
    distances = [min(r["travel"]) for r in active]
    missing = [dict(grade=r["grade"], weight=r["weight"], name=r["name"], value=r["value"],
                    chart_rows=r["chart_rows"]) for r in active if r["chart_missing"]]
    old = {}
    for r in active:
        if r["old_side"] is None:
            continue
        i = int(r["old_side"] == "high")
        group = old.setdefault((r["name"], r["old_side"]), [])
        group.append({k: r[k][i] for k in TRAVEL})
    minima = [dict(name=name, side=side, count=len(group), **{k: min(c[k] for c in group) for k in TRAVEL})
              for (name, side), group in sorted(old.items())]
    near = [r for r in active if r["near"] and not r["problematic"]]
    breakdown = {}
    for name in sorted({r["name"] for r in near}):
        cells = [r for r in near if r["name"] == name]
        breakdown[name] = dict(total=len(cells), **{
            key: sum(min(r[key]) <= .05 + 1.e-12 for r in cells if key != "chart_travel" or not r["chart_missing"])
            for key in TRAVEL})
    audit.update(uncovered=missing, old_minima=minima, min_position=min(distances),
                 near_breakdown=breakdown,
                 under_one_percent=sum(x < .01 for x in distances),
                 closest_positions=[{k: r[k] for k in ("grade", "weight", "name", "travel")}
                                    for r in sorted(active, key=lambda r: min(r["travel"]))[:5]])
    return audit


def _bend_windows(d, peaks, limit=15.):
    """With both endpoints fixed, peak curvature is inversely proportional to half width."""
    windows = {}
    for name, i in (("saturation_lower_bend", 0), ("saturation_upper_bend", 2)):
        a, bend, b = d.saturation[i:i + 3]
        gap = d.gaps[i] if i == 0 else max(d.fade, d.gaps[i])
        lo = a + max(gap, (bend - a) * peaks[i] / limit)
        hi = b - max(gap, (b - bend) * peaks[i + 1] / limit)
        windows[name] = dict(low=float(lo), high=float(hi), inside=bool(lo <= bend <= hi))
    return windows


def _model(row, pairs, refs, *, design_type=b10_model.Design, reference=S3):
    d = design_type.read(row["design"])
    budget = tuple(row["budget"])
    if row["code"] != d.key or budget not in BUDGETS:
        raise ValueError("Mismatched B10 design or budget")
    rows = [(g, w, fit) for (g, w), fit in pairs.items()]
    fits = list(pairs.values())
    for g, w, fit in rows:
        b09_metrics.check_fit(d, row["targets"][g]["mode"], fit, w, row["penalty"])
    audit = _travel(rows)
    against = {k: _compare(pairs, ref) for k, ref in refs.items()}
    peaks = b09_layout.peaks(d)
    fitted = max((f["profile"]["max_curvature"] for f in fits if f["profile"]["passed"]), default=0.)
    domain = b09_layout.Domain(d, expanded=True)
    coordinates = {b08_layout.NAMES[i]: float(domain.base[i]) for i in domain.active}
    errors = [f["screens"]["open_roundtrip"]["max_error"] for f in fits]
    if not domain.valid(domain.base) or not all(isfinite(x) for x in (*peaks, fitted, *coordinates.values())):
        raise ValueError("Invalid continuous placement")
    item = dict(label=row.get("label", d.key), budget=budget, kind=BUDGETS[budget], penalty=row["penalty"],
                design=d.fields(), coordinates=coordinates, landmarks=b03_report.landmarks(d),
                placement_limits=b09_layout.boundaries(d, expanded=True),
                controls={mode: int(d.mask(mode).sum()) for mode in ("xyz", "aces")},
                headroom=b09_layout.headroom(d), width=d.saturation[-1] - d.saturation[-2],
                full_curvatures=peaks.tolist(), fitted_curvature=fitted, curvature=max(float(peaks.max()), fitted),
                bend_windows=_bend_windows(d, peaks),
                shape=b03_report._shape(fits, d), reset=row["reset"]["passed"], reset_checks=row["reset"],
                passed_fits=sum(f["passed"] for f in fits), roundtrip=max(errors) if None not in errors else None,
                attempts=b09_metrics.attempts(fits, budget), omissions=_omissions(pairs, budget),
                audit=audit, pressure=audit["problematic"], near=audit["near_only"], against=against,
                **{k: against[reference][k] for k in ("holdout", "photo", "worst", "worst_grade", "worst_weight", "validation")})
    item["moderate"] = row.get("moderate", False)
    item["reasons"] = b09_decision.reasons(item)
    item["failures"] = list(item["reasons"])
    for code in refs:
        if code != reference and not against[code]["accuracy_passed"]:
            item["failures"].append(REFERENCES.get(code, code) + " accuracy")
    if budget[0] < 4:
        item["failures"].append("warm starts only")
    concerns = []
    if audit["uncovered"]:
        concerns.append(f'{len(audit["uncovered"])} active controls without chart response')
    if item["placement_limits"]:
        concerns.append("placement at " + ", ".join(item["placement_limits"]))
    if max(r["mean"] for r in item["omissions"]) > 5.:
        concerns.append("omitting a start raises mean holdout by more than 5%")
    if item["headroom"] < 3.:
        concerns.append("less than the preferred 3 EV below reset")
    if item["curvature"] > 15.:
        concerns.append("peak curvature above the preferred 15")
    if audit["under_one_percent"]:
        concerns.append("less than 1% slider travel")
    item["concerns"] = concerns
    item["ready"] = not (item["failures"] or concerns)
    return item


def _references(parent, s3, a02):
    refs = {}
    for code, ref in zip(REFERENCES, (parent, s3, a02), strict=True):
        pairs = _pairs(ref, parent)
        if (ref["code"] != code or tuple(ref["budget"]) != (4, 200) or not ref["reset"]["passed"]
                or not all(f["passed"] for f in pairs.values())):
            raise ValueError(f"Invalid B10 reference {code}")
        refs[code] = pairs
    return refs


def collect(rows, parent, s3, a02):
    refs = _references(parent, s3, a02)
    models = {}
    for row in rows:
        code = row["code"]
        if not code.startswith("B10-") or code in models:
            raise ValueError("Missing or duplicate B10 model identity")
        models[code] = _model(row, _pairs(row, parent), refs)
    if not models:
        raise ValueError("No B10 replays")
    return dict(chart=parent["chart"], validation_chart=parent["validation_chart"], models=models,
                reference_budgets={r["code"]: r["budget"] for r in (parent, s3, a02)})


def _details(code, m):
    yield f'### {code} · {m["label"]}'
    yield ""
    a, audit = m["attempts"], m["audit"]
    error = "unavailable" if m["roundtrip"] is None else f'{m["roundtrip"]:.4g}'
    verdict = ", ".join(m["reasons"]) or "pass"
    yield (f'B09 gates against B07 S3 — **{verdict}**. '
           f'Reset {"passed" if m["reset"] else "failed"}. Maximum open error {error}. '
           f'Training rejected {a["rejected"]} of {18 * m["budget"][0]} starts. {a["at_cap"]} reached the step cap '
           f'and reset won {a["reset_selected"]} fits.')
    yield ""
    yield (f'Minimum independent position travel was {audit["min_position"]:.4%}. '
           f'{audit["under_one_percent"]} active settings had under 1% travel. '
           f'{len(audit["uncovered"])} had no chart response. '
           f'{m["shape"]["fits_with_inflections"]} fits had inflections within a Tone interval. '
           'Shape checks use the independent saturation intervals.')
    yield ""
    for r in audit["uncovered"]:
        yield f'- No chart response for {r["grade"]} / {r["weight"]} / {r["name"]} at {r["value"]:.6g}.'
    for note in m["concerns"]:
        yield f"- {note}"
    for r in audit["closest_positions"]:
        yield (f'- {r["grade"]} / {r["weight"]} / {r["name"]} has '
               f'{min(r["travel"]):.4%} independent travel on the nearer side.')
    yield ""
    yield "Dropping one start at a time and selecting again on training gives the following changes from this run."
    yield ""
    yield "| Omitted start | Mean holdout | Worst holdout | Grade | Weighting |"
    yield "|---:|---:|---:|---|---|"
    for r in m["omissions"]:
        worst = r["worst"]
        yield (f'| {r["omitted"]} | {pct(r["mean"])} | {pct(worst["change"])} | '
               f'{worst["grade"]} | {worst["weight"]} |')
    if audit["old_minima"]:
        yield ""
        closest = min(audit["crossings"], key=lambda r: r["chart_travel"][int(r["old_side"] == "high")])
        remaining = closest["chart_travel"][int(closest["old_side"] == "high")]
        yield (f'The smallest chart response beyond a former limit was {remaining:.4%} for '
               f'{closest["name"]} on {closest["grade"]} / {closest["weight"]} '
               f'across {closest["chart_rows"]:,} pixels.')
        yield ""
        yield ("Minimum remaining fractions in the direction of each crossed limit. "
               "The three minima may come from different fits.")
        yield ""
        yield "| Control | Direction | Crossings | Position | Isolated response | Chart response |"
        yield "|---|---|---:|---:|---:|---:|"
        for r in audit["old_minima"]:
            values = " | ".join(f"{r[k]:.4%}" for k in TRAVEL)
            yield f'| {r["name"]} | {r["side"]} | {r["count"]} | {values} |'
    if audit["near_breakdown"]:
        yield ""
        yield ("Nearby settings with no exhaustion flag. The columns count remaining travel of 5% or less "
               "in either direction and can overlap.")
        yield ""
        yield "| Control | Near only | Position | Isolated response | Chart response |"
        yield "|---|---:|---:|---:|---:|"
        for name, n in audit["near_breakdown"].items():
            yield f'| {name} | {n["total"]} | {n["travel"]} | {n["stage_travel"]} | {n["chart_travel"]} |'
    yield ""
    bounds = ", ".join(m["placement_limits"]) or "none"
    yield (f'Continuous coordinates · {len(m["coordinates"])}. Placement limits reached · {bounds}. '
           'The native column retains full floating-point precision.')
    yield ""
    yield "| Coordinate | Native value | Neutral nits |"
    yield "|---|---:|---:|"
    for name, value in m["coordinates"].items():
        nits = m["landmarks"].get(name, {}).get("nits", "—")
        yield f"| {name} | {value} | {nits} |"
    yield ""
    yield ("The following continuous intervals keep full-strength curvature at or below 15 with the "
           "neighboring saturation landmarks fixed. Changing those neighbors changes the intervals. "
           "They describe geometry alone. Pixel losses and slider travel must be checked again after any change.")
    yield ""
    for name, window in m["bend_windows"].items():
        lo, hi = window["low"], window["high"]
        span = f'[{lo:.6f}, {hi:.6f}]' if lo <= hi else 'no feasible placement'
        yield f'- {name} · {span} · {"inside" if window["inside"] else "outside"}'
    yield ""


def sections(data):
    yield "# B10 · Continuous fit review"
    yield ""
    yield ("Each percentage averages raw modCAM16 UCS ΔE² changes within 18 grade and weighting pairs, "
           "or nine photographic pairs. Negative changes favor B10. Fitting penalties are excluded. "
           "Independent 512 scores are descriptive only.")
    yield ""
    yield ("Accuracy permits up to +5% overall and photographic holdout and +20% on any pair. "
           "The full B09 gates also require 18 valid fits, a neutral reset, open error at most 2×10⁻⁸, "
           "at least 2 EV below reset, at least 10% terminal fade, peak curvature at most 20 and zero flags.")
    for budget, kind in BUDGETS.items():
        models = {k: m for k, m in data["models"].items() if tuple(m["budget"]) == budget}
        if not models:
            continue
        yield ""
        yield f"## {kind.capitalize()} starts · {budget[0]} × {budget[1]} steps"
        yield ""
        if kind == "warm":
            yield "Warm fits use prior settings. Their comparisons with the frozen references are diagnostic."
            yield ""
        else:
            for code, m in models.items():
                draw = ("20% and 25% along Sobol row 4, local row 1 and 12.5% along row 5" if m["moderate"]
                        else "two local starts, 25% along Sobol row 4 and 50% along row 5")
                decision = ", ".join(m["failures"] + m["concerns"]) or "ready for rounding review"
                yield f'**{code}** uses {draw}. Review outcome — {decision}.'
                yield ""
        yield "| Design | Reference | Budget | Training | Holdout | Photo | Worst holdout | Worst pair | 512 | Accuracy |"
        yield "|---|---|---|---:|---:|---:|---:|---|---:|---|"
        for code, m in models.items():
            for k, r in m["against"].items():
                n, steps = data["reference_budgets"][k]
                verdict = ", ".join(r["reasons"]) or "pass"
                yield (f'| {code} | {REFERENCES[k]} | {n} × {steps} | {pct(r["fit"])} | {pct(r["holdout"])} | '
                       f'{pct(r["photo"])} | {pct(r["worst"])} | {r["worst_grade"]} / {r["worst_weight"]} | '
                       f'{pct(r["validation"])} | {verdict} |')
        yield ""
        yield "| Design | λ | Flags | Near only | Missing response | EV down | Fade | Peak curvature | Checks |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        for code, m in models.items():
            yield (f'| {code} | {m["penalty"]:g} | {m["pressure"]} | {m["near"]} | {len(m["audit"]["uncovered"])} '
                   f'| {m["headroom"]:.3f} | {m["width"]:.2%} | {m["curvature"]:.3f} | {m["passed_fits"]}/18 |')
        yield ""
        for code, m in models.items():
            yield from _details(code, m)
        flagged = {code: code for code, m in models.items() if m["pressure"]}
        yield from b09_report._stops(dict(models=models, closest=flagged))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rows", "parent", "s3", "a02", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = (run.read(path) for path in sorted(args.rows.glob("*.json")))
    data = collect(rows, run.read(args.parent), run.read(args.s3), run.read(args.a02))
    run.save(args.output_dir, data, "report.json")
    (args.output_dir / "summary.md").write_text("\n".join(sections(data)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
