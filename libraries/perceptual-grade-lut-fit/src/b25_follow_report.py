"""Compare a continuous T17 Color Follows Contrast experiment with A02_1000."""
import argparse
from html import escape
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b25_follow_model, b25_follow_shape, b25_report
from . import b25_follow_place, b25_model
from .a02_highlights import A02_1000, CODE as A02_CODE


BASELINE = "A02_1000"
CONTINUOUS = "Continuous B25"
FIXED = "Follow · fixed landmarks"
REFITTED = "Follow · refitted landmarks"
LABELS = (BASELINE, CONTINUOUS, FIXED, REFITTED)
METRICS = ("fit", "holdout", "validation", "uniform_holdout", "uniform_validation")
REPLAY = ("validation", "uniform_validation")


def _freeze_rows(rows, validations, placement):
    if len(rows) != len(LABELS) or len(validations) != len(rows):
        raise ValueError("Expected four matched training and independent replays")
    baseline = rows[0]
    if baseline["code"] != A02_CODE or baseline["design"] != A02_1000.fields():
        raise ValueError("Expected the refreshed A02_1000 baseline")
    grade_keys = {g["grade"] for g in baseline["grades"]}
    if len(grade_keys) != 9 or sorted(g["mode"] for g in baseline["grades"]) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected seven ACES and two open XYZ grades")
    expected_unused = not placement["next"]
    if (placement["inputs"] != baseline["inputs"] or len(placement["next"]) > 1
            or expected_unused != bool(placement["blocked"])):
        raise ValueError("Mismatched Follow placement result")
    frozen = {}
    for label, row, replay in zip(LABELS, rows, validations, strict=True):
        if label == REFITTED and expected_unused:
            if not row.get("unused") or not replay.get("unused"):
                raise ValueError("A blocked placement cannot have a refitted replay")
            continue
        if (row["inputs"] != baseline["inputs"] or row["budget"] != baseline["budget"]
                or row["design"] != replay["design"] or grade_keys != replay["grades"].keys()
                or len(row["grades"]) != len(grade_keys) or len(row["inputs"]) != len(grade_keys)):
            raise ValueError("Changed chart, fit budget, layout or grade set")
        if label == REFITTED and row["design"] != placement["next"][0]["design"]:
            raise ValueError("Refitted Follow replay does not match the selected continuous layout")
        grades = []
        for g, info in zip(row["grades"], row["inputs"], strict=True):
            item = replay["grades"][g["grade"]]
            meta = item["inputs"]
            if (g["grade"] != info["grade"] or g["mode"] != info["mode"]
                    or meta["chart_sha256"] == info["chart_sha256"]
                    or any(meta[k] != info[k] for k in ("mode", "grade", "recipe", "photo_count",
                                                        "corpus_sha256", "weights_sha256"))
                    or meta != validations[0]["grades"][g["grade"]]["inputs"]):
                raise ValueError("Mismatched independent chart or photo profile")
            grades.append(dict(g, **item))
        frozen[label] = dict(row, grades=grades)
    return frozen


def _compare(row, baseline):
    metrics = b25_report.compare(row, baseline)
    pairs = metrics["pairs"]
    for g, ref in zip(row["grades"], baseline["grades"], strict=True):
        pairs[g["grade"]].update(mode=g["mode"], **{k: b25_report.change(g[k], ref[k]) for k in REPLAY})
    for k in REPLAY:
        metrics[k] = fmean(p[k] for p in pairs.values())
    metrics["modes"] = {
        mode: {k: fmean(p[k] for p in pairs.values() if p["mode"] == mode) for k in METRICS}
        for mode in ("xyz", "aces")
    }
    return metrics


def collect(rows, validations, placement, *, auditor=b25_follow_shape.audit):
    frozen = _freeze_rows(rows, validations, placement)
    continuous = b25_model.Design.read(frozen[CONTINUOUS]["design"])
    fixed = b25_follow_model.Design.read(frozen[FIXED]["design"])
    if b25_follow_model.design_from(continuous) != fixed or placement["source"] != fixed.fields():
        raise ValueError("Fixed Follow must use the continuous B25 landmarks")
    active = {b25_follow_place.NAMES[i] for i in b25_follow_place.ACTIVE}
    for label, row in frozen.items():
        row["against"] = {BASELINE: _compare(row, frozen[BASELINE])}
        if label == CONTINUOUS:
            row["coordinates"] = b25_report.coordinates(continuous)
        if label in (FIXED, REFITTED):
            d = b25_follow_model.Design.read(row["design"])
            row["coordinates"] = {name: v for name, v in b25_report.coordinates(d).items() if name in active}
            row["follow_shape"] = auditor(d, row["grades"])
    return dict(inputs=frozen[BASELINE]["inputs"], baseline=BASELINE, budget=frozen[BASELINE]["budget"],
                models=frozen, placement=placement)


def _fmt(value):
    return f"{value:+.2f}%"


def _losses(metrics):
    return " | ".join(_fmt(metrics[k]) for k in METRICS)


def summary(report):
    yield "# B25 · Color Follows Contrast"
    yield ""
    yield ("Differences are mean squared perceptual errors relative to A02_1000 under the current "
           "100-scene weights. Each grade contributes equally to the mean relative change. "
           "Lower is better. Uniform and independent 512 scores replay the same frozen settings.")
    starts, steps = report["budget"]
    yield f"Each grade used {starts} matched starts with up to {steps} solver iterations."
    yield ""
    yield "| Model | Training | Holdout | Independent 512 | Uniform holdout | Uniform 512 | Worst holdout |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for label, row in report["models"].items():
        m = row["against"][BASELINE]
        yield f'| {label} | {_losses(m)} | {_fmt(m["worst"])} ({m["worst_grade"]}) |'
    if report["placement"]["blocked"]:
        yield ""
        yield "**Refitted Follow is unavailable.** Continuous placement did not clear its boundary checks."
        for seed, hits in report["placement"]["blocked"].items():
            for hit in hits.values():
                yield (f'- Start {seed}, {hit["landmark"]} {hit["side"]} at {hit["value"]:.6g} '
                       f'({hit["kind"]} limit {hit["limit"]:.6g}, {hit["cause"]}).')
        yield "See the placement record in `result.json` for the blocked coordinates and retries."
    yield ""
    yield "## Open and display"
    yield ""
    yield "| Model | Grade group | Training | Holdout | Independent 512 | Uniform holdout | Uniform 512 |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for label, row in report["models"].items():
        for mode, title in (("xyz", "Open XYZ"), ("aces", "ACES display")):
            yield f'| {label} | {title} | {_losses(row["against"][BASELINE]["modes"][mode])} |'
    yield ""
    yield "## Grade travel and numerical checks"
    yield ""
    yield "| Model | Grade endpoints | Grade blocked | Grade near | Output endpoints | Round-trip failures |"
    yield "|---|---:|---:|---:|---:|---:|"
    for label, row in report["models"].items():
        if "audit" in row:
            a = row["audit"]
            counts = (a["grade_endpoints"], a["grade_blocked"], a["grade_near"], a["output_endpoints"],
                      a["roundtrip_failures"])
            yield f"| {label} | " + " | ".join(map(str, counts)) + " |"
    yield ""
    yield "## By grade"
    yield ""
    for label, row in report["models"].items():
        if label == BASELINE:
            continue
        yield f"### {label}"
        yield ""
        yield "| Grade | Mode | Training | Holdout | Independent 512 | Uniform holdout | Uniform 512 |"
        yield "|---|---|---:|---:|---:|---:|---:|"
        for grade, m in row["against"][BASELINE]["pairs"].items():
            yield f'| {grade} | {m["mode"]} | {_losses(m)} |'
        yield ""
    yield "## Color Follows Contrast shape"
    yield ""
    yield ("Follow multiplies the chroma-to-lightness ratio by "
           "`2^(amount × (e² − 1)/(e² + 1))`, where `e` is Tone’s local logarithmic slope. "
           "The edit preserves hue, signed lightness direction and H–K brightness.")
    yield ""
    yield ("Each guide uses a fixed input saturation of 0.25, 0.5 or 0.75 and shows the actual "
           "Follow output at the H–K brightness delivered by Tone. Black Level, Toning, global "
           "Saturation and Output are omitted. Curvature sign changes are measured inside each "
           "Tone interval. Slope jumps compare the one-sided limits at the joins. Derivatives "
           "use H–K brightness normalized to white. These diagnostics do not change the fit scores.")
    yield ""
    yield "| Model | Grade | Follow amount | Curvature sign changes | Slope jumps | Largest slope jump |"
    yield "|---|---|---:|---:|---:|---:|"
    for label, row in report["models"].items():
        if "follow_shape" not in row:
            continue
        for grade in row["grades"]:
            shape = row["follow_shape"][grade["grade"]]
            amount = grade["controls"]["grade"]["color_follows_contrast"]
            yield (f'| {label} | {grade["grade"]} | {amount:+.4f} | {shape["curvature_reversals"]} '
                   f'| {shape["slope_jumps"]} | {shape["maximum_slope_jump"]:.6g} |')
    yield ""
    yield "Open [the Follow plot](follow.html) to inspect the measured curves. The JSON records knots, intervals and fit diagnostics."


def _svg(shape, upper):
    curves = shape["curves"]
    y = lambda h: 230 - 208 * h / upper
    x = lambda q: 60 + 450 * q
    yield '<svg viewBox="0 0 550 276" role="img" aria-label="Saturation versus output H–K brightness">'
    for i in range(5):
        h = upper * i / 4
        yield (f'<path class="grid" d="M60 {y(h):.2f}H510"/>'
               f'<text x="54" y="{y(h) + 4:.2f}" text-anchor="end">{h:.3g}</text>')
        q = i / 4
        yield (f'<path class="grid" d="M{x(q):.2f} 22V230"/>'
               f'<text x="{x(q):.2f}" y="246" text-anchor="middle">{q:g}</text>')
    for knot in shape["knots"]:
        h = knot["lightness"]
        yield f'<path class="knot" d="M60 {y(h):.2f}H510"><title>Tone anchor at H–K {h:.5g}</title></path>'
    for i, (q, color) in enumerate(zip(b25_follow_shape.GUIDES, ("#62d7ec", "#ffc371", "#bfabff"), strict=True)):
        for h_values, guides in zip(curves["lightness"], curves["saturation"], strict=True):
            points = " ".join(f"{x(v[i]):.3f},{y(h):.3f}" for h, v in zip(h_values, guides, strict=True))
            yield f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"><title>Input saturation {q:g}</title></polyline>'
    yield '<text x="285" y="267" text-anchor="middle">Output saturation</text>'
    yield '<text transform="translate(17 126) rotate(-90)" text-anchor="middle">Tone output H–K</text></svg>'


def plot(report):
    yield """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>B25 Color Follows Contrast responses</title>
<style>
body{background:#151920;color:#eef3f8;font:16px system-ui,sans-serif;margin:0 auto;max-width:1200px;padding:24px}
p{max-width:74ch;line-height:1.5} details{border-top:1px solid #424b5b;padding:12px 0}
summary{cursor:pointer;font-weight:600} .plots{display:flex;flex-wrap:wrap;gap:18px;margin:12px 0}
figure{margin:0;flex:1 1 400px;max-width:590px} figcaption{line-height:1.4}
svg{width:100%;background:#10141b} svg text{fill:#d5dfed;font-size:11px}
.grid{stroke:#313847} .knot{stroke:#808c9f;stroke-dasharray:3 5}
</style>
<h1>Color Follows Contrast</h1>
<p>Each guide shows the fitted control alone, before later appearance stages.
Dashed horizontal lines mark the Tone anchors.
Input saturation is <b style="color:#62d7ec">0.25</b>,
<b style="color:#ffc371">0.5</b> and <b style="color:#bfabff">0.75</b>.</p>"""
    models = [(label, row) for label, row in report["models"].items() if "follow_shape" in row]
    for i, grade in enumerate(report["models"][BASELINE]["grades"]):
        key = grade["grade"]
        cases = [(label, row["follow_shape"][key], row["grades"][i]["controls"]["grade"]["color_follows_contrast"])
                 for label, row in models]
        upper = max(case[1]["intervals"][-1]["lightness"][-1] for case in cases)
        expanded = " open" if i == 0 else ""
        yield f'<details{expanded}><summary>{escape(key)}</summary><div class="plots">'
        for label, shape, amount in cases:
            yield (f'<figure><figcaption><b>{escape(label)}</b> · Follow {amount:+.4f}<br>'
                   f'{shape["curvature_reversals"]} curvature sign changes and {shape["slope_jumps"]} slope jumps.</figcaption>')
            yield from _svg(shape, upper)
            yield "</figure>"
        yield "</div></details>"
    yield "</html>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("row", "validation"):
        parser.add_argument("--" + key, type=Path, required=True, action="append")
    for key in ("placement", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run.pin(0, 1)
    report = collect(list(map(run.read, args.row)), list(map(run.read, args.validation)), run.read(args.placement))
    run.save(args.output_dir, report)
    for name, content in (("summary.md", summary(report)), ("follow.html", plot(report))):
        (args.output_dir / name).write_text("\n".join(content) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
