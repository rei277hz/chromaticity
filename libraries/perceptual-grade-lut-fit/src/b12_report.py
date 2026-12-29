"""Compare short B12 fits, inverse coverage and fixed-setting changes to Output."""
import argparse
from math import isclose, isfinite
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b09_report, b10_model, b10_report as prior, b12_coverage, b12_model
from .a02_highlights import ROUNDTRIP_TOLERANCE
from .b09_report import pct


BASE = b12_coverage.BASE
ARCHIVE = BASE + "-archived"
CANDIDATES = ("B12-000", "B12-001")
LABELS = {BASE: "B10-008 short", ARCHIVE: "B10-008 archived", prior.A02: "A02_1000 archived"}
GROUPS = dict(chart=256**2, signed=11**3, synthetic=4096, cube=65**3, mixed=11**3 + 4096)
VARIANTS = {"original": "B10-008", "no_rgb": "Remove RGB limiter",
            "relocated": "Move compression to Output", "bypass": "Bypass Output"}
MODES = ("aces", "xyz")


def _matched(records, row):
    expected = {(g, w, t["mode"]) for g, t in row["targets"].items() for w in run.OBJECTIVES}
    if (len(records) != len(expected)
            or {(r["grade"], r["weight"], r["mode"]) for r in records} != expected):
        raise ValueError("Missing, duplicate or mismatched B12 measurements")


def _coverage(data, row):
    """Require every inverse-first probe to be accounted for independently of the fitted error."""
    if (any(data[k] != row[k] for k in ("code", "chart", "budget"))
            or data["tolerance"] != 1. or data["strict_tolerance"] != ROUNDTRIP_TOLERANCE
            or data["absolute"] != b12_coverage.ABSOLUTE or data["relative"] != b12_coverage.RELATIVE
            or set(data["groups"]) != set(GROUPS)):
        raise ValueError("Mismatched B12 inverse coverage")
    _matched(data["pairs"], row)
    grades = sorted(row["targets"])
    partners = dict(zip(grades, grades[1:] + grades[:1], strict=True))
    for pair in data["pairs"]:
        if pair["partner"] != partners[pair["grade"]] or set(pair["groups"]) != set(GROUPS):
            raise ValueError("Missing B12 probes or changed stack partner")
    fields = ("total", "unreachable", "nonfinite", "residual_failures", "failures", "strict_failures")
    for key, group in data["groups"].items():
        parts = [p["groups"][key] for p in data["pairs"]]
        for s in parts:
            if (s["total"] != GROUPS[key] or any(s[k] < 0 for k in fields)
                    or s["failures"] != s["unreachable"] + s["nonfinite"] + s["residual_failures"]
                    or s["passed"] != (s["failures"] == 0) or s["strict_passed"] != (s["strict_failures"] == 0)
                    or max(s["failures"], s["strict_failures"]) > s["total"]):
                raise ValueError("Invalid inverse failure counts")
        if group["max_error"] != max((s["max_error"] for s in parts if s["max_error"] is not None), default=None):
            raise ValueError("Inconsistent maximum Blender error ratio")
        if any(group[k] != sum(s[k] for s in parts) for k in fields):
            raise ValueError("Inconsistent inverse coverage totals")
    for prefix in ("", "strict_"):
        if data[prefix + "passed"] != all(g[prefix + "failures"] == 0 for g in data["groups"].values()):
            raise ValueError("Inconsistent inverse coverage verdict")
    return data


def _ablation(data, source):
    if (any(data[k] != source[k] for k in ("code", "chart", "budget"))
            or data["variants"].keys() != VARIANTS.keys()):
        raise ValueError("Expected the archived B10-008 fixed-setting comparison")
    for variant in data["variants"].values():
        _matched(variant["pairs"], source)
        for pair in variant["pairs"]:
            w = pair["weight"]
            fit = source["targets"][pair["grade"]]["values"][w]
            for part in ("fit", "holdout"):
                change = prior._change(pair[part + "_loss"], fit[part][w]["loss"])
                if not isclose(pair[part], change, rel_tol=1.e-6, abs_tol=1.e-4):
                    raise ValueError("Changed reference score for B12 ablation")
    return data


def _scores(pairs, reference, targets):
    """The short B10 run is the only ranking reference. There are no loss thresholds."""
    result = prior._compare(pairs, reference)
    del result["accuracy_passed"], result["reasons"]
    for r in result["pairs"]:
        grade, weight = r["grade"], r["weight"]
        r["mode"] = targets[grade]["mode"]
        r["loss"] = {k: pairs[grade, weight][k][weight]["loss"] for k in prior.PARTS}
        r["reference_loss"] = {k: reference[grade, weight][k][weight]["loss"] for k in prior.PARTS}
    domains = {}
    for mode in MODES:
        subset = [r for r in result["pairs"] if r["mode"] == mode]
        domains[mode] = {}
        for weight in ("all", *run.OBJECTIVES):
            group = [r for r in subset if weight == "all" or r["weight"] == weight]
            domains[mode][weight] = dict(count=len(group), worst=max(r["holdout"] for r in group),
                                         **{k: fmean(r[k] for r in group) for k in prior.PARTS})
    return dict(result, domains=domains)


def _reasons(m):
    audit = m["audit"]
    if not m["reset"]:
        yield "reset failed"
    if m["passed_fits"] != 18 or not m["shape"]["smooth"]:
        yield "numerical or shape checks failed"
    if not m["coverage_passed"]:
        yield "inverse coverage failed"
    if m["pressure"]:
        yield "1 exhausted control" if m["pressure"] == 1 else f'{m["pressure"]} exhausted controls'
    if audit["under_one_percent"]:
        yield "less than 1% slider travel"
    if audit["uncovered"]:
        yield "missing chart response"
    if m["placement_limits"]:
        yield "placement at " + ", ".join(m["placement_limits"])
    if m["headroom"] < 3. - 1.e-12:
        yield "under 3 EV below reset"
    if m["width"] < .10 - 1.e-12:
        yield "terminal fade below 10%"
    if m["curvature"] > 15. + 1.e-12:
        yield "peak curvature above 15"


def _model(row, pairs, refs, coverage):
    code = row["code"]
    design_type = b10_model.Design if code == BASE else b12_model.Design
    item = prior._model(row, pairs, {BASE: refs[BASE]}, design_type=design_type, reference=BASE)
    for fit in pairs.values():
        for name, screen in fit["screens"].items():
            if name == "output":
                continue
            errors = (screen["max_error"], screen.get("max_inverse_error", 0.))
            if (screen["tolerance"] != ROUNDTRIP_TOLERANCE or screen["passed"] and
                    any(x is None or not isfinite(x) or x > ROUNDTRIP_TOLERANCE for x in errors)):
                raise ValueError(f"Expected strict {name} replay for {code}")
    # The older report applies four-start, accuracy and omission thresholds.
    for k in ("kind", "failures", "concerns", "ready"):
        del item[k]
    item["against"] = {k: _scores(pairs, ref, row["targets"]) for k, ref in refs.items()}
    item["coverage_passed"] = coverage["passed"]
    item["reasons"] = list(_reasons(item))
    item["eligible"] = code in CANDIDATES and not item["reasons"]
    if code in CANDIDATES:
        d = design_type.read(item["design"])
        item["settings"] = {
            grade: {w: b12_model.split_settings(d, t["mode"], fit["unit"]) for w, fit in t["values"].items()}
            for grade, t in row["targets"].items()
        }
    return item


def collect(rows, continuous, a02, coverage, ablation):
    codes = (BASE, *CANDIDATES)
    if (tuple(r["code"] for r in rows) != codes or rows[0]["design"] != continuous["design"]
            or any(tuple(r["budget"]) != (2, 60) or r["penalty"] != .008 or not r["moderate"] for r in rows)):
        raise ValueError("Expected the matched short B10-008 and two B12 fits")
    refs = {BASE: prior._pairs(rows[0], continuous)}
    for key, source, code in ((ARCHIVE, continuous, BASE), (prior.A02, a02, prior.A02)):
        refs[key] = prior._pairs(source, continuous)
        if (source["code"] != code or tuple(source["budget"]) != (4, 200) or not source["reset"]["passed"]
                or not all(f["passed"] for f in refs[key].values())):
            raise ValueError(f"Unexpected archived reference for {key}")
    inverse = {k: _coverage(c, r) for k, c, r in zip((*codes, ARCHIVE), coverage, (*rows, continuous), strict=True)}
    models = {r["code"]: _model(r, prior._pairs(r, continuous), refs, inverse[r["code"]]) for r in rows}
    if (models[BASE]["coordinates"] != models[CANDIDATES[0]]["coordinates"]
            or any(len(m["coordinates"]) != 15 for m in models.values())):
        raise ValueError("Expected fixed B10-008 placement and 15 independent coordinates")
    passing = sorted((k for k in CANDIDATES if models[k]["eligible"]), key=lambda k: (models[k]["holdout"], k))
    return dict(chart=continuous["chart"], validation_chart=continuous["validation_chart"], reference=BASE,
                reference_budgets={BASE: rows[0]["budget"], ARCHIVE: continuous["budget"], prior.A02: a02["budget"]},
                models=models, coverage=inverse, ablation=_ablation(ablation, continuous), ranking=passing,
                selected=passing[0] if passing else None)


def _number(value):
    return "—" if value is None else f"{value:.5g}"


def _comparisons(data):
    yield "## Paired loss changes"
    yield ""
    yield ("Each percentage averages the change in raw modCAM16 UCS ΔE² within each grade and weighting pair. "
           "Lower is better. The travel cost is excluded. Training and holdout use separate halves of the 256 "
           "chart. Frozen settings are also scored on an independent 512 chart.")
    yield ""
    yield "| Model | Reference | Starts × steps | Training | Holdout | Photo | Uniform | Wins | Worst holdout | Worst pair | 512 |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"
    for code, m in data["models"].items():
        for ref, r in m["against"].items():
            if ref == code:
                continue
            starts, steps = data["reference_budgets"][ref]
            yield (f'| {code} | {LABELS[ref]} | {starts} × {steps} | {pct(r["fit"])} | {pct(r["holdout"])} | '
                   f'{pct(r["photo"])} | {pct(r["uniform"])} | {r["wins"]}/18 | {pct(r["worst"])} | '
                   f'{r["worst_grade"]} / {r["worst_weight"]} | {pct(r["validation"])} |')
    yield ""
    yield "### Holdout by scoring mode"
    yield ""
    yield ("The ACES results cover seven grades. The two XYZ grades use the open Grade alone in B12. "
           "B10 includes chroma compression in its open Grade for both modes.")
    yield ""
    yield "| Model | Reference | Mode | Overall | Photo | Uniform | Worst | 512 |"
    yield "|---|---|---|---:|---:|---:|---:|---:|"
    for code, m in data["models"].items():
        for ref, r in m["against"].items():
            if ref == code:
                continue
            for mode, scores in r["domains"].items():
                both = scores["all"]
                yield (f'| {code} | {LABELS[ref]} | {mode.upper()} | {pct(both["holdout"])} | '
                       f'{pct(scores["photo"]["holdout"])} | {pct(scores["uniform"]["holdout"])} | '
                       f'{pct(both["worst"])} | {pct(both["validation"])} |')
    yield ""
    yield "### Fixed settings from archived B10-008"
    yield ""
    yield ("These changes are cumulative against the original with no refit. Relocation places compression "
           "after Warp Exposure in ACES and disables it in XYZ. Negative counts use signed AP1 before the "
           "scoring transform. Each retained row is counted once per fit if any channel is below zero.")
    yield ""
    yield "| Change | Mode | Training | Holdout | Photo | Worst | Negative rows / total | Minimum channel |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for key, label in VARIANTS.items():
        for mode in MODES:
            r = data["ablation"]["variants"][key]["domains"][mode]
            yield (f'| {label} | {mode.upper()} | {pct(r["fit"])} | {pct(r["holdout"])} | {pct(r["photo"])} | '
                   f'{pct(r["worst"])} | {r["negative"]:,} / {r["total"]:,} | {_number(r["minimum"])} |')
    yield ""


def _inverse(data):
    yield "## Open inverse coverage"
    yield ""
    yield ("Each probe starts from an independent target. Output is excluded. The Blender error ratio divides "
           "the largest absolute channel error by the larger of 3×10⁻⁵ and 10⁻⁴ times the target’s largest "
           "absolute channel. A ratio above one fails. Unreachable targets, other nonfinite results and "
           "finite residual failures are counted separately. The 2×10⁻⁸ column is a separate diagnostic.")
    yield ""
    yield ("The probes cover the entire 256 chart, a signed AP1 grid, signed Sobol targets, the Blender "
           "65³ LUT grid and mixed stacks. Mixed stacks apply the inverse of A, forward B, inverse B and "
           "forward A. B is the next grade in sorted order with the same weighting, wrapping at the end.")
    yield ""
    yield "| Run | Targets | Total | Unreachable | Other nonfinite | Residual | Failed (%) | Max finite ratio | Failed at 2×10⁻⁸ |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for code, c in data["coverage"].items():
        for name in GROUPS:
            g = c["groups"][name]
            rate = g["failures"] / g["total"]
            failed = f"{rate:.6%}" if 0. < rate < .0001 else f"{rate:.2%}"
            yield (f'| {LABELS.get(code, code)} | {name} | {g["total"]:,} | '
                   f'{g["unreachable"]:,} | {g["nonfinite"]:,} | {g["residual_failures"]:,} | '
                   f'{failed} | {_number(g["max_error"])} | {g["strict_failures"]:,} |')
    yield ""


def sections(data):
    yield "# B12 · Chroma compression at node Output"
    yield ""
    if data["selected"]:
        yield (f'**Provisional selection · {data["selected"]}**. Ranking uses the lowest mean holdout change '
               "against the short B10-008 run among the passing B12 designs.")
    else:
        yield "**Neither B12 design passed.** No layout is selected."
    yield ""
    rates = []
    for code in (BASE, *CANDIDATES):
        cube = data["coverage"][code]["groups"]["cube"]
        rates.append(f'{LABELS.get(code, code)} ({cube["failures"] / cube["total"]:.2%})')
    yield "Inverse failure rates on the Blender 65³ grid were " + ", ".join(rates) + "."
    yield ""
    yield ("B12 removes the RGB limiter and takes Strength, Knee and Compression Density out of the open "
           "Grade. The node applies them once after Warp Exposure when Output is enabled. Each short run "
           "uses two matched cold starts of up to 60 steps and a travel weight of 0.008. B12-000 fixes "
           "the B10-008 landmarks. B12-001 fits all 15 independently on training pixels.")
    yield ""
    yield ("Eligibility requires a neutral reset, 18 strict replays including shape checks, inverse coverage "
           "at Blender tolerance, zero exhausted sliders, at least 1% independent position travel, measurable "
           "chart response and no placement at a bound. Input Shadows needs 3 EV below reset, terminal fade "
           "at least 10% and full-strength curvature at most 15. Accuracy and omitted-start scores have no "
           "pass threshold.")
    yield ""
    yield "| Model | Open / ACES controls | Reset | Replays | Coverage | Flags | Min travel | EV down | Fade | Peak κ | Decision |"
    yield "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|"
    for code, m in data["models"].items():
        verdict = "reference" if code == BASE else ", ".join(m["reasons"]) or "pass"
        yield (f'| {code} | {m["controls"]["xyz"]} / {m["controls"]["aces"]} | '
               f'{"pass" if m["reset"] else "fail"} | {m["passed_fits"]}/18 | '
               f'{"pass" if m["coverage_passed"] else "fail"} | {m["pressure"]} | '
               f'{m["audit"]["min_position"]:.3%} | {m["headroom"]:.3f} | {m["width"]:.2%} | '
               f'{m["curvature"]:.4f} | {verdict} |')
    yield ""
    yield from _comparisons(data)
    yield from _inverse(data)
    yield "## Starts and control travel"
    yield ""
    for code, m in data["models"].items():
        a, audit = m["attempts"], m["audit"]
        position = audit["closest_positions"][0]
        scores = " and ".join(pct(r["mean"]) for r in m["omissions"])
        yield (f'**{code}** rejected {a["rejected"]}/36 starts and {a["at_cap"]} reached the step limit. '
               f'Mean holdout changes when omitting starts 0 and 1 were {scores}. '
               f'Maximum forward–inverse open error was {_number(m["roundtrip"])}. '
               f'{m["shape"]["fits_with_inflections"]} fits had an inflection inside a Tone interval.')
        yield ""
        yield (f'The least remaining travel was {audit["min_position"]:.3%} for {position["name"]} '
               f'on {position["grade"]} / {position["weight"]}. {audit["near_only"]} active settings were '
               f'near a limit without a flag. {len(audit["uncovered"])} had no measurable chart response.')
        yield ""
        for event in audit["events"]:
            if event["old_exhausted"]:
                i = int(event["old_side"] == "high")
                yield (f'{event["name"]} on {event["grade"]} / {event["weight"]} crossed its earlier '
                       f'{event["old_side"]} limit. The remaining fractions in that direction were '
                       f'{event["travel"][i]:.2%} of slider travel, {event["stage_travel"][i]:.2%} of isolated '
                       f'response and {event["chart_travel"][i]:.2%} of chart response. Each needs at least 5%.')
                yield ""
    yield "## Continuous placement"
    yield ""
    yield "| Coordinate | B10-008 and B12-000 | B12-001 | Fixed nits | Refit nits |"
    yield "|---|---:|---:|---:|---:|"
    fixed, refit = (data["models"][k] for k in CANDIDATES)
    for name, value in fixed["coordinates"].items():
        before, after = (_number(m["landmarks"].get(name, {}).get("nits")) for m in (fixed, refit))
        yield f'| {name} | {value} | {refit["coordinates"][name]} | {before} | {after} |'
    yield ""
    flagged = {k: k for k, m in data["models"].items() if m["pressure"]}
    yield from b09_report._stops(dict(models=data["models"], closest=flagged))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rows", "continuous", "a02", "coverage", "ablation", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = [run.read(args.rows / f"{i}.json") for i in range(3)]
    coverage = [run.read(args.coverage / f"{i}.json") for i in range(4)]
    data = collect(rows, run.read(args.continuous), run.read(args.a02), coverage, run.read(args.ablation))
    run.save(args.output_dir, data, "report.json")
    (args.output_dir / "summary.md").write_text("\n".join(sections(data)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
