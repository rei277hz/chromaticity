"""Compare global saturation laws on two open XYZ grades at frozen B25 landmarks."""
import argparse
from html import escape
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b25_fit, b25_model, b25_report
from . import b25_saturation_diagnostics as diagnostics, b25_saturation_model as model
from .a02_highlights import A02_1000, CODE as A02_CODE
from .b25_saturation_fit import GRADES
from .b25_saturation_replay import LABELS, LGG_LABELS, LGG_VARIANTS, VARIANTS


BASELINE, ORIGINAL, PIVOT = LABELS[:3]
UNIFIED = LABELS[3:]
LGG = LGG_LABELS[-1]
WEIGHTED = ("holdout", "validation")
METRICS = ("fit", *WEIGHTED, "uniform_fit", "uniform_holdout", "uniform_validation")
DIAGNOSTICS = ("saturation_diagnostics", "saturation_diagnostics_512")


def _check_diagnostics(record, d, grade, info):
    names = {d.names()[i] for i in (model.CONTRAST, model.GAIN, model.PIVOT) if d.mask("xyz")[i]}
    if (record["unit"] != grade["unit"] or record["inputs"] != info
            or record["validation_inputs"] != grade["inputs"]):
        raise ValueError("Saturation diagnostics use a different fitted Grade")
    for key, split in zip(DIAGNOSTICS, WEIGHTED, strict=True):
        data = record[key]
        fitted = record[DIAGNOSTICS[0]]
        if (data["split"] != split or data["response"].keys() != names
                or data["bins"] != list(diagnostics.BINS) or data["curve"] != fitted["curve"]
                or data["pivot"] != fitted["pivot"]):
            raise ValueError("Mismatched saturation controls, curve or split")
        if getattr(d, "saturation_variant", None) == LGG_VARIANTS[-1]:
            curve = data["curve"]
            if (data["pivot"] is not None or data["anchors"] != list(model.LGG_ANCHORS)
                    or len(data["photo_mass_below_anchors"]) != len(data["anchors"])
                    or curve["slider_response"].keys() != names
                    or any(len(y) != len(curve["input"]) for y in curve["slider_response"].values())):
                raise ValueError("Mismatched LGG control response")


def _matched(rows, validations, measurements, labels, variants):
    count = len(labels)
    if len(rows) != count or len(validations) != count or len(measurements) != count - 1:
        raise ValueError(f"Expected {count} matched replays and {count - 1} diagnostics")
    base = rows[0]
    if base["code"] != A02_CODE or base["design"] != A02_1000.fields():
        raise ValueError("Expected the refreshed A02_1000 baseline")
    inputs = base["inputs"]
    if (tuple(info["grade"] for info in inputs) != GRADES
            or any(info["mode"] != "xyz" or info["photo_count"] != 100 or info["objective"] != "photo"
                   for info in inputs)):
        raise ValueError("Expected two open XYZ grades with the B22 photo profile")
    original = b25_model.Design.read(rows[1]["design"])
    frozen = {}
    for i, (label, row, replay) in enumerate(zip(labels, rows, validations, strict=True)):
        if (row["inputs"] != inputs or tuple(row["budget"]) != b25_fit.BUDGET
                or row["design"] != replay["design"] or replay["grades"].keys() != set(GRADES)):
            raise ValueError("Changed chart, layout, grade set or fit budget")
        if i:
            variant, measurement = variants[i], measurements[i - 1]
            d = original if i == 1 else model.design_from(original, variant)
            if (row["variant"] != variant or measurement["variant"] != variant or replay["variant"] != variant
                    or row["code"] != d.key or measurement["code"] != d.key
                    or row["design"] != d.fields() or measurement["design"] != row["design"]
                    or measurement["grades"].keys() != set(GRADES)):
                raise ValueError("Changed saturation law or continuous landmarks")
        grades = []
        for grade, info in zip(row["grades"], inputs, strict=True):
            name = info["grade"]
            item = replay["grades"][name]
            meta = item["inputs"]
            if (grade["grade"] != name or grade["mode"] != "xyz" or meta["chart_sha256"] == info["chart_sha256"]
                    or meta != validations[0]["grades"][name]["inputs"]
                    or any(meta[k] != v for k, v in info.items() if k not in ("chart_sha256", "grade_sha256"))):
                raise ValueError("Mismatched independent chart, grade or photo profile")
            merged = dict(grade, inputs=meta, validation=item["validation"], uniform_validation=item["uniform_validation"])
            if i:
                record = measurement["grades"][name]
                _check_diagnostics(record, d, merged, info)
                merged.update({key: record[key] for key in DIAGNOSTICS})
            grades.append(merged)
        frozen[label] = dict(row, grades=grades)
    return frozen


def _scores(row, base):
    comparison = b25_report.compare(row, base)
    for grade, ref in zip(row["grades"], base["grades"], strict=True):
        pair = comparison["pairs"][grade["grade"]]
        for key in ("validation", "uniform_fit", "uniform_validation"):
            pair[key] = b25_report.change(grade[key], ref[key])
    for key in METRICS:
        comparison[key] = fmean(p[key] for p in comparison["pairs"].values())
    return comparison


def _shared_curvature(row, original):
    first, second = row["audit"], original["audit"]
    if "regional curvature" not in first["failures"] or "regional curvature" not in second["failures"]:
        return None
    peak = first["regional"]["peak_curvature"]
    return peak if peak == second["regional"]["peak_curvature"] else None


def _assess(row, original, *, allow_shared_curvature=False):
    """Use only paired A02 ratios for accuracy. The 512 travel audit is descriptive."""
    audit = row["audit"]
    failures = list(audit["failures"])
    if allow_shared_curvature and _shared_curvature(row, original) is not None:
        failures.remove("regional curvature")
    if audit["grade_endpoints"] or audit["grade_blocked"] or audit["roundtrip_failures"]:
        failures.append("Grade endpoint, blocked travel or round-trip failure")
    for g in row["grades"]:
        data = g[DIAGNOSTICS[0]]
        if data["curve"]["min_slope"] <= 0. or data["curve"]["endpoint_error"] > 1.e-10:
            failures.append(f'{g["grade"]} invalid saturation curve')
        for name, response in data["response"].items():
            if not response["travel_passed"]:
                failures.append(f'{g["grade"]} {name} lacks 5% travel')
            elif response["status"] != "active" or response["negligible_span"]:
                failures.append(f'{g["grade"]} {name} has negligible response')
    metrics = row["against"][BASELINE]
    reference = original["against"][BASELINE]
    disagreements = []
    for key in WEIGHTED:
        if metrics[key] >= reference[key]:
            failures.append(f"No mean {key} improvement over continuous B25")
        changes = [metrics["pairs"][grade][key] - reference["pairs"][grade][key] for grade in GRADES]
        if min(changes) < 0. < max(changes):
            disagreements.append(key)
    return dict(failures=failures, disagreements=disagreements)


def collect(rows, validations, measurements, *, lgg=False):
    labels, variants = (LGG_LABELS, LGG_VARIANTS) if lgg else (LABELS, VARIANTS)
    models = _matched(rows, validations, measurements, labels, variants)
    for row in models.values():
        row["against"] = {BASELINE: _scores(row, models[BASELINE])}
        row["mean_loss"] = {k: fmean(g[k] for g in row["grades"]) for k in METRICS}
    candidates = (LGG,) if lgg else UNIFIED
    decisions = {label: _assess(models[label], models[ORIGINAL], allow_shared_curvature=lgg) for label in candidates}
    passing = [label for label in candidates if not decisions[label]["failures"]]
    selected = min(passing, key=lambda label: models[label]["against"][BASELINE]["holdout"], default=None)
    return dict(baseline=BASELINE, inputs=rows[0]["inputs"], budget=rows[0]["budget"], models=models,
                decisions=decisions, recommended=selected)


def _percentages(metrics):
    return " | ".join(f"{metrics[k]:+.3f}%" for k in METRICS)


def summary(report):
    models = report["models"]
    lgg = LGG in models
    yield "# B25 · Saturation Lift / Gamma / Gain" if lgg else "# B25 · Global Saturation"
    yield ""
    selected = report["recommended"]
    scope = "a Blender preview" if lgg else "further study"
    yield f"**Recommend {selected} for {scope}.**" if selected else "**Retain the original global Saturation.**"
    yield ""
    yield "The two open XYZ grades use the same continuous T17 landmarks across B25 variants."
    if lgg:
        yield ("Lift shapes muted colors, Gamma shapes moderate saturation and Gain shapes vivid colors. "
               "The controls overlap, and signed J_A stays fixed. No display Output participates.")
    else:
        yield ("Legacy + pivot isolates the effect of freeing the pivot. The rational laws hold signed J_A "
               "or H–K brightness fixed. No display Output participates.")
    starts, steps = report["budget"]
    yield (f"Each fit used {starts} starts of up to {steps} steps. Only training chose controls. "
           "The 256 holdout and independent 512 replay use those frozen controls.")
    yield ""
    candidate = "LGG" if lgg else "A rational law"
    yield (f"{candidate} must improve both photo means over continuous B25, pass the numerical and "
           "Grade checks and retain at least 5% physical and effective travel in each direction on "
           "each global slider on both holdout grades. The response must also exceed the local and full-range cutoffs below.")
    if not lgg:
        yield "The lowest passing photo holdout mean wins."
    for label, decision in report["decisions"].items():
        reasons = ", ".join(decision["failures"]) or "passed"
        yield f"- **{label}** {reasons}."
        for key in decision["disagreements"]:
            yield f"  - The two grades disagree on {key} relative to continuous B25."
    yield ""
    yield "## Mean squared perceptual error relative to A02_1000"
    yield ""
    yield ("Lower is better. Each mean averages the two grade percentage changes equally. "
           "The 100-scene photo weights and uniform weights score the same renders.")
    yield ""
    yield "| Law | Grade | Photo train | Photo holdout | Photo 512 | Uniform train | Uniform holdout | Uniform 512 |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for label, row in models.items():
        means = row["against"][BASELINE]
        yield f"| **{label}** | **Mean** | {_percentages(means)} |"
        for grade, pair in means["pairs"].items():
            yield f"| {label} | {grade} | {_percentages(pair)} |"
    yield ""
    yield "## Grade bounds and curve checks"
    yield ""
    b25_labels = (LGG_LABELS if lgg else LABELS)[1:]
    audits = [models[label]["audit"] for label in b25_labels]
    if lgg:
        peak = _shared_curvature(models[LGG], models[ORIGINAL])
        if peak is not None:
            yield (f"The frozen regional landmarks give both B25 laws a peak curvature of {peak:.3f}, "
                   "above the limit of 15. This shared warning is recorded separately from the LGG preview decision.")
            yield ""
    elif all("regional curvature" in audit["failures"] for audit in audits):
        peaks = ", ".join(f'{x:.3f}' for x in sorted({a["regional"]["peak_curvature"] for a in audits}))
        yield (f"All B25 variants, including the original, exceed the regional curvature limit of 15. "
               f"The shared landmark layout gives peak curvature {peaks}. The study freezes that layout.")
        yield ""
    if lgg:
        yield "The three LGG sliders each span ±3 stops with a zero reset."
    else:
        yield (f"Gain spans ±3 stops. The adjustable pivot ranges from {model.PIVOT_MIN:g} to {model.PIVOT_MAX:g}. "
               f"Legacy contrast spans 0.1 to 4. Rational contrast spans {model.CONTRAST_MIN:g} to "
               f"{model.CONTRAST_MAX:+g} stops.")
    yield "Open [the measured curves](saturation.html) for both grades. Slopes are sampled secants in normalized saturation q."
    yield ""
    yield "| Law | Grade | Endpoints | Blocked | Near | Round-trip failures | Min slope | Max slope | Endpoint error |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    cases = []
    for label in b25_labels:
        row = models[label]
        grade_audits = {a["grade"]: a for a in row["audit"]["grades"]}
        for g in row["grades"]:
            grade = g["grade"]
            audit = grade_audits[grade]
            statuses = [v["status"] for v in audit["travel"].values()]
            curve = g[DIAGNOSTICS[0]]["curve"]
            yield (f'| {label} | {grade} | {statuses.count("endpoint")} | {statuses.count("blocked")} | '
                   f'{statuses.count("near")} | {audit["roundtrip"]["failures"]} | {curve["min_slope"]:.5g} | '
                   f'{curve["max_slope"]:.5g} | {curve["endpoint_error"]:.2g} |')
            cases.append((label, grade, g))
    for key, title in zip(DIAGNOSTICS, ("256 holdout", "Independent 512"), strict=True):
        yield ""
        yield f"## {title} · Photographic coverage"
        yield ""
        yield "The bins show photo mass entering global Saturation. Effective sample size is the reciprocal of summed squared normalized weights."
        yield ""
        bins = diagnostics.BINS
        headers = " | ".join(f"{a:g}–{b:g}" for a, b in zip(bins, bins[1:]))
        refs = "Curve landmarks | Photo mass below each" if lgg else "Pivot | Below pivot"
        yield f"| Law | Grade | {refs} | Pixels | Effective | {headers} |"
        yield "|---|---|" + ("---|---|" if lgg else "---:|---:|") + "---:|" * (len(bins) + 1)
        for label, grade, g in cases:
            data = g[key]
            masses = " | ".join(f"{v:.2%}" for v in data["photo_mass"])
            positions = ", ".join(f"{q:g}" for q in data["anchors"]) if label == LGG else f'{data["pivot"]:.4f}'
            below = (", ".join(f"{v:.2%}" for v in data["photo_mass_below_anchors"])
                     if label == LGG else f'{data["below_pivot"]:.2%}')
            yield (f'| {label} | {grade} | {positions} | {below} | '
                   f'{data["supported_pixels"]} | {data["effective_samples"]:.1f} | {masses} |')
        yield ""
        yield f"### {title} · Slider response"
        yield ""
        yield ("The local RMS and peak measure changes in q per 1% of slider range at fixed incoming colors. "
               "Travel shows the lower and upper shares of slider range and photo-weighted RMS distance "
               "to each end. Span measures the RMS change between ends. "
               f"Local RMS below {diagnostics.NEGLIGIBLE_LOCAL:g} and span below {diagnostics.NEGLIGIBLE_SPAN:g} "
               "are flagged for review.")
        yield ""
        yield "| Law | Grade | Slider | Setting | Physical ↓/↑ | Effective ↓/↑ | RMS | Peak | Span | Local response |"
        yield "|---|---|---|---:|---:|---:|---:|---:|---:|---|"
        for label, grade, g in cases:
            for name, response in g[key]["response"].items():
                travel = [" / ".join(f"{x:.1%}" for x in response[k]) for k in ("physical_travel", "effective_travel")]
                flag = " (small)" if response["negligible_span"] else ""
                yield (f'| {label} | {grade} | {name} | {g["controls"]["grade"][name]:.5g} | {travel[0]} | '
                       f'{travel[1]} | {response["rms_per_percent"]:.4g} | {response["peak_per_percent"]:.4g} | '
                       f'{response["span_rms"]:.4g}{flag} | {response["status"]} |')
        if lgg:
            yield ""
            yield f"### {title} · Weighted response overlap"
            yield ""
            yield ("Cosine compares slider responses over the photo-weighted colors. Values near +1 indicate similar effects, "
                   "values near −1 indicate opposite effects, and values near zero indicate distinct effects.")
            yield ""
            yield "| Law | Grade | First slider | Second slider | Cosine |"
            yield "|---|---|---|---|---:|"
            for label, grade, g in cases:
                pairs = g[key]["response_cosines"]
                if not pairs:
                    yield f"| {label} | {grade} | | | unavailable |"
                for pair in pairs:
                    yield f'| {label} | {grade} | {pair["first"]} | {pair["second"]} | {pair["cosine"]:+.3f} |'
    yield ""
    yield "The JSON includes raw losses, fitted controls, start histories, sampled curves and response cosines."


def _svg(series, key, title, *, response=False, anchors=()):
    values = [value for _, curve in series for value in curve[key] if value is not None]
    lower = min(0., min(values)) if response else 0.
    upper = max(1.e-6 if response else 1., max(values))
    height = upper - lower
    yield f'<svg viewBox="0 0 460 288" role="img" aria-label="{title}"><title>{title}</title>'
    for i in range(5):
        x, y = 52 + 96 * i, 244 - 56 * i
        yield (f'<path class="grid" d="M{x} 20V244 M52 {y}H436"/>'
               f'<text x="{x}" y="260" text-anchor="middle">{i / 4:g}</text>'
               f'<text x="45" y="{y + 4}" text-anchor="end">{lower + height * i / 4:.3g}</text>')
    if key == "output":
        yield '<path d="M52 244L436 20" stroke="#8895a5" stroke-dasharray="3 5"/>'
    for q in anchors:
        x = 52 + 384 * q
        yield f'<path class="landmark" d="M{x:g} 20V244"><title>Curve landmark at q = {q:g}</title></path>'
    cls = "slider" if response else "law"
    for i, (label, curve) in enumerate(series):
        points = " ".join(f"{52 + 384 * x:.3f},{244 - 224 * (y - lower) / height:.3f}"
                          for x, y in zip(curve["input"], curve[key], strict=True) if y is not None)
        yield f'<polyline class="{cls}{i}" points="{points}"><title>{escape(label)}</title></polyline>'
    yield '<text x="244" y="281" text-anchor="middle">Input saturation q</text></svg>'


def plot(report):
    models = report["models"]
    lgg = LGG in models
    labels = (LGG_LABELS if lgg else LABELS)[1:]
    title = "Saturation Lift / Gamma / Gain" if lgg else "Global Saturation"
    yield ("<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width\">"
           f"<title>B25 · {title}</title>")
    yield """<style>
body{background:#12171d;color:#e6eef5;font:16px system-ui,sans-serif;margin:auto;max-width:1160px;padding:24px}
p{line-height:1.5;max-width:76ch} section,nav{display:flex;flex-wrap:wrap;gap:16px}
figure{flex:1 1 420px;margin:0} svg{width:100%;background:#0d1319} text{fill:#dce5ed;font-size:11px}
.grid{stroke:#2c3947} polyline{stroke:currentColor;fill:none;stroke-width:2}
.law0{color:#7acef6}.law1{color:#ffbb60}.law2{color:#dd98ee}.law3{color:#8de7b6}
.landmark{stroke:#657486;stroke-dasharray:3 5}
.slider0{color:#7acef6}.slider1{color:#dd98ee}.slider2{color:#8de7b6}
.legend{display:flex;gap:12px}
input{accent-color:currentColor} body:has(#c0:not(:checked)) polyline.law0,body:has(#c1:not(:checked)) polyline.law1,
body:has(#c2:not(:checked)) polyline.law2,body:has(#c3:not(:checked)) polyline.law3{display:none}
</style>"""
    yield f"<h1>{title}</h1>"
    yield "<p>Each line shows the fitted global stage alone. The dashed diagonal is unchanged saturation."
    if lgg:
        yield ("The response plots show the local change in output saturation per 1% of each LGG slider's range. "
               "Vertical guides mark the two fixed slope landmarks.")
    else:
        yield "Fixed J_A laws overlap at unit gain. At q = 1, J_A is zero and its gain is undefined."
    yield "Toggle a law to inspect overlapping curves.</p><nav>"
    for i, label in enumerate(labels):
        yield f'<label class="law{i}"><input id="c{i}" type="checkbox" checked> {escape(label)}</label>'
    yield "</nav>"
    for i, grade in enumerate(GRADES):
        yield f"<h2>{escape(grade)}</h2><section>"
        series = [(label, models[label]["grades"][i][DIAGNOSTICS[0]]["curve"]) for label in labels]
        data = models[LGG]["grades"][i][DIAGNOSTICS[0]] if lgg else None
        heading = "Output saturation q"
        yield f"<figure><figcaption>{heading}</figcaption>"
        yield from _svg(series, "output", heading, anchors=data["anchors"] if lgg else ())
        yield "</figure>"
        if lgg:
            curve = data["curve"]
            names = ("Lift", "Gamma", "Gain")
            responses = [(name, dict(input=curve["input"], response=curve["slider_response"][f"saturation_{name.lower()}_stops"]))
                         for name in names]
            heading = "Change in q per 1% slider travel"
            yield f"<figure><figcaption>{heading}</figcaption>"
            yield from _svg(responses, "response", heading, response=True, anchors=data["anchors"])
            yield '<div class="legend">'
            for index, name in enumerate(names):
                yield f'<span class="slider{index}">{name}</span>'
            yield "</div></figure>"
        else:
            yield "<figure><figcaption>J_A gain</figcaption>"
            yield from _svg(series, "ja_gain", "J_A gain")
            yield "</figure>"
        yield "</section>"
    yield "</html>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("row", "validation", "diagnostics"):
        parser.add_argument("--" + key, action="append", type=Path, required=True)
    parser.add_argument("--lgg", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = collect(*(list(map(run.read, files)) for files in (args.row, args.validation, args.diagnostics)), lgg=args.lgg)
    run.save(args.output_dir, report)
    for name, content in (("summary.md", summary(report)), ("saturation.html", plot(report))):
        (args.output_dir / name).write_text("\n".join(content) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
