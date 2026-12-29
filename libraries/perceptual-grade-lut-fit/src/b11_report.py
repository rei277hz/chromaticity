"""Select a rounded B11 grid from paired 256 holdout results and publish its full-precision settings."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import a02_validation, alt_order_run as run, b09_report, b10_model, b10_report as prior, b11_grid, b11_model
from .b09_report import pct


SOURCE = "B10-008"
REFERENCES = {SOURCE: SOURCE, **prior.REFERENCES}
EV = {b11_grid.NAMES[i] for i in b11_grid.EV}


def _grid(entry, domain):
    """Verify the grid, simplicity counts, fixed control law and two-sided training probes."""
    point = tuple(entry["grid"][k] for k in b11_grid.NAMES)
    labels = b11_grid.record(point)
    d = b11_model.Design.read(entry["design"])
    if (d.key != entry["code"] or replace(domain.model(point), seed=d.seed) != d
            or any(entry[k] != v for k, v in labels.items())):
        raise ValueError("B11 grid differs from frozen placement")
    expected = domain.neighbors(point, lambda p: 1.)
    if expected.keys() != entry["neighbors"].keys():
        raise ValueError("Incomplete B11 grid probes")
    ratios = [entry["ratio"], entry["adjusted_ratio"]]
    for name, sides in expected.items():
        for side, probe in sides.items():
            result = entry["neighbors"][name][side]
            if result["value"] != probe["value"] or result["legal"] != probe["legal"]:
                raise ValueError(f"Inconsistent {name} neighbor")
            ratios.append(result["ratio"])
    if any(not 0. < r < float("inf") for r in ratios):
        raise ValueError("Invalid B11 training ratio")


def _numerics(pairs):
    """Compare the same frozen settings at both tolerances, keeping Tone's dedicated probes separate."""
    stages = {}
    errors = []
    for name in (*a02_validation.STAGES, "color"):
        checks = [fit["screens"][name] for fit in pairs.values()]
        maxima = [c["max_error"] for c in checks]
        if name == "tone":
            maxima.extend(c["max_inverse_error"] for c in checks)
        errors.extend(maxima)
        stats = dict(max_error=max(maxima) if None not in maxima else None,
                     chart=sum(c["chart"] for c in checks), probes=sum(c["synthetic"] for c in checks),
                     inverse_probes=sum(c.get("inverse_probe_count", 0) for c in checks))
        for key, records in (("strict", [c["strict"] for c in checks]), ("relaxed", checks)):
            stats[key] = dict(tolerance=records[0]["tolerance"], passed_fits=sum(r["passed"] for r in records),
                              chart_failures=sum(r["chart_failures"] for r in records),
                              probe_failures=sum(r["probe_failures"] for r in records),
                              inverse_probe_failures=sum(r.get("inverse_probe_failures", 0) for r in records))
        stages[name] = stats
    issues = []
    for (grade, weight), fit in pairs.items():
        if fit["strict_passed"]:
            continue
        screens = fit["screens"]
        issues.append(dict(grade=grade, weight=weight, passed=fit["passed"],
                           strict_stages=[k for k, s in screens.items() if not s.get("strict", s)["passed"]],
                           relaxed_stages=[k for k, s in screens.items() if not s["passed"]],
                           profile=fit["profile"]["passed"], diagnostics=fit["diagnostics"]["passed"]))
    return dict(stages=stages, issues=issues, max_error=max(errors) if None not in errors else None)


def _rank(models):
    """Only passing designs compete. Validation scores never affect the ordering."""
    def loss(code):
        return models[code]["holdout"]

    eligible = [k for k, m in models.items() if m["eligible"]]
    best = min(eligible, key=lambda k: (loss(k), k), default=None)
    close = [k for k in eligible if loss(k) <= loss(best) + 1. + 1.e-12]

    def preference(code):
        entry = models[code]["selection"]
        return len(entry["fine"]), -len(entry["special"]), loss(code), code

    def diagnostic(code):
        m = models[code]
        return not m["reset"], 18 - m["passed_fits"], len(m["reasons"]), m["pressure"], loss(code), code

    ranking = sorted(close, key=preference) + sorted(set(eligible) - set(close), key=lambda k: (loss(k), k))
    ranking.extend(sorted(set(models) - set(eligible), key=diagnostic))
    return dict(selected=ranking[0] if eligible else None, closest=ranking[0], best_loss=best, ranking=ranking)


def collect(selection, rows, parent, s3, a02, continuous):
    refs = prior._references(parent, s3, a02)
    pairs = prior._pairs(continuous, parent)
    base = prior._model(continuous, pairs, refs)
    entries = selection["next"]
    if (selection["source"] != SOURCE or selection["chart"] != parent["chart"] or continuous["code"] != SOURCE
            or not base["ready"] or not base["moderate"] or base["penalty"] != .008 or not 1 <= len(entries) <= 6):
        raise ValueError("Expected the verified B10-008 replay and its rounded shortlist")
    refs = {SOURCE: pairs, **refs}
    domain = b11_grid.Grid(b10_model.Design.read(base["design"]))
    models = {}
    for entry, row in zip(entries, rows, strict=True):
        code = entry["code"]
        if (code in models or row["code"] != code or row["design"] != entry["design"]
                or row["penalty"] != entry["penalty"] or row["penalty"] != base["penalty"]
                or not row["moderate"] or tuple(row["budget"]) != (4, 200)):
            raise ValueError(f"Mismatched or duplicate B11 replay for {code}")
        tests = prior._pairs(row, parent)
        model = prior._model(row, tests, refs, design_type=b11_model.Design, reference=SOURCE)
        _grid(entry, domain)
        if any(t["selection"]["grid"] == entry["grid"] for t in models.values()):
            raise ValueError("Repeated rounded layout")
        strict = sum(f["strict_passed"] for f in tests.values())
        model.update(label=entry["label"], selection=entry, numerical=_numerics(tests),
                     strict_passed_fits=strict, strict_passed=bool(model["reset"] and strict == 18),
                     reasons=model["failures"] + model["concerns"], eligible=model["ready"])
        models[code] = model
    return dict(chart=parent["chart"], validation_chart=parent["validation_chart"], reference=SOURCE,
                continuous=base, models=models, history=selection["history"], anchors=selection["anchors"],
                **_rank(models))


def selected(data, rows):
    """Keep all 18 exact physical settings and their normalized optimizer coordinates for later replay."""
    code = data["selected"]
    if code is None:
        return None
    model = data["models"][code]
    row, = (r for r in rows if r["code"] == code)

    def settings(key):
        return {grade: {w: fit[key] for w, fit in t["values"].items()} for grade, t in row["targets"].items()}

    return dict(code=code, chart=data["chart"], validation_chart=data["validation_chart"], design=model["design"],
                grid=model["selection"]["grid"], coordinates=model["coordinates"], landmarks=model["landmarks"],
                penalty=model["penalty"], budget=model["budget"], moderate=model["moderate"], against=model["against"],
                numerical=model["numerical"], strict_passed=model["strict_passed"],
                grade_settings=settings("settings"), units=settings("unit"))


def _number(value):
    return "unavailable" if value is None else f"{value:.6g}"


def _change(ratio):
    return pct(100. * (ratio - 1.))


def _detail(code, item):
    entry, audit = item["selection"], item["audit"]
    yield f'### {code} · {item["label"]}'
    yield ""
    yield (f'At fixed settings the sampled training loss changed by {_change(entry["ratio"])} from B10-008. '
           f'With up to 30 adjustment steps it changed by {_change(entry["adjusted_ratio"])}.')
    yield ""
    yield "| Coordinate | Grid | Neutral nits | Lower neighbor | Change | Upper neighbor | Change |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for name, value in entry["grid"].items():
        nits = item["landmarks"].get(name, {}).get("nits")
        unit = " EV" if name in EV else " Jₐ" if name in ("shadow_transition", "black_endpoint") else ""
        row = [name, _number(value) + unit, _number(nits) if nits is not None else "—"]
        for key in ("lower", "upper"):
            p = entry["neighbors"][name][key]
            row.extend([_number(p["value"]) + ("" if p["legal"] else " †"), _change(p["ratio"] / entry["ratio"])])
        yield "| " + " | ".join(row) + " |"
    yield ""
    attempts = item["attempts"]
    shape = item["shape"]
    yield (f'Training rejected {attempts["rejected"]} of 72 starts, {attempts["at_cap"]} reached the step cap '
           f'and reset won {attempts["reset_selected"]} fits. '
           f'{shape["fits_with_inflections"]} fits had an inflection within a Tone interval. '
           f'Counts from black to peak were {", ".join(map(str, shape["tone_inflections"]))}.')
    yield ""
    yield "| Omitted start | Mean holdout | Worst holdout | Worst pair |"
    yield "|---:|---:|---:|---|"
    for r in item["omissions"]:
        worst = r["worst"]
        yield (f'| {r["omitted"]} | {pct(r["mean"])} | {pct(worst["change"])} | '
               f'{worst["grade"]} / {worst["weight"]} |')
    yield ""
    worst = audit["closest_positions"][0]
    yield (f'Least independent travel was {audit["min_position"]:.4%} for {worst["name"]} '
           f'on {worst["grade"]} / {worst["weight"]}. {audit["near_only"]} settings were nearby '
           f'without a flag and {len(audit["uncovered"])} had no measurable chart response.')
    if audit["old_minima"]:
        yield ""
        yield "Minimum remaining fractions in the direction of each crossed limit."
        yield ""
        yield "| Control | Side | Crossings | Position | Isolated response | Chart response |"
        yield "|---|---|---:|---:|---:|---:|"
        for r in audit["old_minima"]:
            amounts = " | ".join(f"{r[k]:.4%}" for k in prior.TRAVEL)
            yield f'| {r["name"]} | {r["side"]} | {r["count"]} | {amounts} |'
    yield ""
    yield ("In each failure column the counts cover chart pixels, signed probes and the separate Tone grid, "
           "in that order. The same grade settings are checked at both tolerances.")
    yield ""
    yield "| Inverse | Max error | Failures at 2×10⁻⁸ | Failures at 10⁻⁶ |"
    yield "|---|---:|---:|---:|"
    for name, r in item["numerical"]["stages"].items():
        columns = [name, _number(r["max_error"])]
        for check in ("strict", "relaxed"):
            columns.append(" / ".join(str(r[check][k]) for k in
                                      ("chart_failures", "probe_failures", "inverse_probe_failures")))
        yield "| " + " | ".join(columns) + " |"
    yield ""
    for issue in item["numerical"]["issues"]:
        stages = ", ".join(issue["strict_stages"]) or "profile or diagnostics"
        verdict = "passes at 10⁻⁶" if issue["passed"] else "fails at 10⁻⁶"
        yield f'- {issue["grade"]} / {issue["weight"]} failed at 2×10⁻⁸ ({stages}) and {verdict}.'
    yield ""


def sections(data):
    models, ranking = data["models"], data["ranking"]
    yield "# B11 · Photographic rounding"
    yield ""
    if data["selected"] is None:
        yield (f'**No grid passed.** {data["closest"]} is the closest diagnostic case. '
               'No rounded settings were selected.')
    else:
        yield (f'**Selected {data["selected"]}.** The passing design with the lowest mean holdout change '
               f'from B10-008 was {data["best_loss"]}. Within one percentage point of that score, '
               'fewer fine coordinates take priority, then more exact 18% grey and 1,000-nit anchors, '
               'then lower mean holdout change.')
    yield ""
    yield ("Each layout uses four starts with up to 200 steps per fit and the B10-008 travel cost. "
           "The columns count finer grid values and exact photographic anchors separately. "
           "Strict checks use 2×10⁻⁸. Selection allows 10⁻⁶ on inverse error only.")
    yield ""
    yield "| Design | Layout | Fine | Exact | Strict | Relaxed | Flags | EV down | Fade | Peak κ | Decision |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    for code in ranking:
        m = models[code]
        e = m["selection"]
        verdict = ", ".join(m["reasons"]) or "pass"
        yield (f'| {code} | {m["label"]} | {len(e["fine"])} | {len(e["special"])} | '
               f'{m["strict_passed_fits"]}/18 | {m["passed_fits"]}/18 | {m["pressure"]} | '
               f'{m["headroom"]:.3f} | {m["width"]:.2%} | {m["curvature"]:.3f} | {verdict} |')
    yield ""
    yield ("The review requires 18 valid fits and a neutral reset, at least 3 EV below reset, at least 10% "
           "terminal fade, curvature at most 15 and a single bow per saturation interval. It checks for zero "
           "exhausted sliders, at least 1% independent position travel and at most +5% mean holdout loss "
           "when omitting any one start.")
    yield ""
    yield "## Paired error changes"
    yield ""
    yield ("Changes average unpenalized modCAM16 UCS ΔE² ratios across all 18 grade and weighting pairs "
           "or the nine photo pairs. Lower is better. Each reference allows at most +5% mean and photo "
           "holdout and +20% on the worst pair. The independent 512 chart is descriptive only.")
    yield ""
    yield "| Design | Reference | Training | Holdout | Photo | Worst holdout | Worst pair | 512 |"
    yield "|---|---|---:|---:|---:|---:|---|---:|"
    for code in ranking:
        for ref, label in REFERENCES.items():
            r = models[code]["against"][ref]
            yield (f'| {code} | {label} | {pct(r["fit"])} | {pct(r["holdout"])} | {pct(r["photo"])} | '
                   f'{pct(r["worst"])} | {r["worst_grade"]} / {r["worst_weight"]} | {pct(r["validation"])} |')
    yield ""
    yield "## Independent photographic anchors"
    yield ""
    yield ("These probes change one coordinate on the nearest legal coarse grid. They compare sampled "
           "training error with B10-008, before and after adjusting grade settings. White stays at 203 nits.")
    yield ""
    yield "| Coordinate | Nits | EV | Fixed | Adjusted | Finalists using this anchor |"
    yield "|---|---:|---:|---:|---:|---|"
    for a in data["anchors"]:
        name = a["name"]
        codes = ", ".join(k for k in ranking if name in models[k]["selection"]["special"]) or "—"
        yield (f'| {name} | {b11_grid.WHITE * 2.**a["value"]:.6g} | {a["value"]:.6g} | '
               f'{_change(a["ratio"])} | {_change(a["adjusted_ratio"])} | {codes} |')
    yield ""
    yield "## Coordinates, neighboring values and checks"
    yield ""
    yield ("The seven luminance coordinates are in stops from 203 nits. Other coordinates use Jₐ or "
           "fractions. Neighbor changes are relative to the fixed-setting sampled loss of the grid "
           "in that table. A dagger (†) marks a measured neighbor outside the geometry targets.")
    yield ""
    for code in ranking:
        yield from _detail(code, models[code])
    flagged = {k: k for k in ranking if models[k]["pressure"]}
    yield from b09_report._stops(dict(models=models, closest=flagged))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "rows", "parent", "s3", "a02", "continuous", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = [run.read(path) for path in sorted(args.rows.glob("*.json"))]
    data = collect(run.read(args.selection), rows, run.read(args.parent), run.read(args.s3),
                   run.read(args.a02), run.read(args.continuous))
    run.save(args.output_dir, data, "report.json")
    run.save(args.output_dir, selected(data, rows), "selected.json")
    (args.output_dir / "summary.md").write_text("\n".join(sections(data)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
