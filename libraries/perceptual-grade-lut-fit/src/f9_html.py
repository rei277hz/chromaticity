"""Offline F9-044 and A02 comparisons with a single-file study switcher for Pages."""
import argparse
from collections import Counter
from html import escape
import json
import math
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")


LANDMARKS = ("Tone Shadows", "Tone Midtones", "Toning Shadows", "Toning Lower Midtones", "Toning Midtones",
             "Shadow Slope Transition", "Black Level fade", "Tone Peak", "Toning Highlights",
             "Black Level linear fraction", "Compressed Saturation Pivot")
PAIRS = ("photo", "uniform")
PARTS = ("holdout", "validation", "fit")
BLACKS = {"current": "Linear + quadratic", "quadratic": "Quadratic", "rational": "Rational lift",
          "spline": "Rational spline"}
VIEWS = {"cpu_display": "CPU display", "gpu_display": "GPU display", "cpu_open": "CPU open", "gpu_open": "GPU open"}
# One shared abscissa per family. Multiple ordinates share their retained joins.
PLOTS = {
    "tone": ("Tone", "T", 1, "Input J_HK", "Output J_HK", "The dots mark the exact knots through the fitted peak."),
    "black": ("Black Level", "B", 1, "Input Jₐ", "Output Jₐ", "The lift at zero is the Black Level setting."),
    "slope": ("Black Level slope", "B", 2, "Input Jₐ", "Slope", "The lowest derivative sets inverse sensitivity."),
    "inverse": ("Black inverse gain", "B", 3, "Forward input Jₐ", "Inverse slope",
                "Reciprocal derivative at the corresponding lifted value. Higher means more amplification."),
    "toning_a": ("Toning a", "N", 1, "Neutral Jₐ", "Output a", "Actual opponent response on the neutral axis."),
    "toning_b": ("Toning b", "N", 2, "Neutral Jₐ", "Output b", "The final interval continues above Highlights."),
    "sat": ("Saturation", "S", 1, "Input C", "Output C", "At Jₐ = 50. The dot marks the pivot before global gain."),
    "low_c": ("Compression · shadow chroma", "L", 1, "Input C", "Output C",
              "At Jₐ = 25. The dot marks the Saturation Knee."),
    "low_j": ("Compression · shadow lightness", "L", 2, "Input C", "Output Jₐ",
              "At Jₐ = 25. The dot marks the Saturation Knee."),
    "high_c": ("Compression · white chroma", "H", 1, "Input C", "Output C",
               "At Jₐ = 100. The dot marks the Saturation Knee."),
    "high_j": ("Compression · white lightness", "H", 2, "Input C", "Output Jₐ",
               "At Jₐ = 100. The dot marks the Saturation Knee."),
}


def _series(rows, joins):
    """Thin each segment separately, preserving all marked knots and the two ends."""
    import numpy as np

    values = np.asarray(rows, dtype=float)
    x = values[0]
    if not np.isfinite(values).all() or not np.all(np.diff(x) > 0.):
        raise ValueError("Expected finite ordered stage samples")
    marked = np.unique(np.searchsorted(x, joins))
    if not np.array_equal(x[marked], np.unique(joins)):
        raise ValueError("Missing curve landmark")
    keep = np.unique(np.r_[0, marked, len(x) - 1])
    stack = list(zip(keep[:-1], keep[1:], strict=True))
    selected = np.zeros(len(x), dtype=bool)
    selected[keep] = True
    y = values[1:]
    # Relative to the plotted vertical extent, allow 0.1 pixel in a 250 px graph.
    tolerance = np.maximum(np.ptp(y, axis=1), .01)[:, None] * .0004
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        t = (x[i + 1:j] - x[i]) / (x[j] - x[i])
        line = y[:, i, None] + t * (y[:, j] - y[:, i])[:, None]
        error = np.max(np.abs(line - y[:, i + 1:j]) / tolerance, axis=0)
        k = int(np.argmax(error))
        if error[k] > 1.:
            index = i + 1 + k
            selected[index] = True
            stack.extend(((i, index), (index, j)))
    packed = np.round(values[:, selected], 7)
    # Preserve the exact inputs, particularly for very closely spaced joins.
    packed[0] = x[selected]
    return [*packed.tolist(), np.searchsorted(packed[0], x[marked]).tolist()]


def sampler(fields):
    """Plot the same specialized forward stages that generated the fitted settings."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from . import alt_order_knots, alt_tone, control_appearance, control_toning, f9_model, stages

    design = f9_model.Design.read(fields)
    knots = alt_order_knots.knots(design.locations)
    levels = list(map(float, control_toning.nits(design.locations[:9])))
    endpoint, fraction = design.locations[6], design.locations[9]
    joins = [-endpoint, 0., endpoint]
    if design.black == "current" and fraction:
        joins.insert(2, fraction * endpoint)
    if design.black == "spline":
        joins.insert(2, .5 * endpoint)
    pivot = float(stages._decode_saturation(knots[4][1])) * 50.

    def axis(bounds):
        # Include joins exactly, with denser samples close to each one.
        u = .5 - .5 * np.cos(np.pi * np.arange(64) / 64.)
        return np.r_[(bounds[:-1, None] + u * np.diff(bounds)[:, None]).ravel(), bounds[-1]]

    black = axis(np.r_[-1.1 * endpoint, joins, 1.1 * endpoint])
    tint = axis(np.r_[knots[1], 1.2 * design.locations[8]])
    saturation = axis(np.array([0., pivot, max(120., 1.2 * pivot)]))

    @jax.jit
    def mapped(theta, tone, low, high):
        def stage(token, j, c=0.):
            rows = jnp.stack(jnp.broadcast_arrays(j, c, 0.), axis=1)
            return f9_model.advance(token, theta, rows, knots, design)

        b = jnp.asarray(black)
        lifted, derivative = jax.jvp(lambda x: stage("B", x)[:, 0], (b,), (jnp.ones_like(b),))
        return (stage("T", tone)[:, 0], lifted, derivative, stage("N", jnp.asarray(tint))[:, 1:],
                stage("S", 50., jnp.asarray(saturation))[:, 1],
                stage("C", 25., low)[:, :2], stage("C", 100., high)[:, :2])

    def sample(fit):
        theta = design.reset.copy()
        for i, name in enumerate(design.names()):
            if name in fit["settings"]:
                theta[i] = fit["settings"][name]
        inputs = np.asarray(alt_tone.landmarks_j(("tone-kernel-tangent",), theta)[1])
        tone = axis(inputs)
        knee = float(stages._decode_saturation(theta[control_appearance.KNEE]))

        def compression_axis(j):
            return axis(np.unique([0., knee * j, 180.]))

        low, high = compression_axis(25.), compression_axis(100.)
        y, lift, slope, ab, gain, c1, c2 = map(np.asarray, mapped(theta, tone, low, high))
        if not np.all(slope > 0.) or not np.allclose(y[::64], knots[0], rtol=1.e-10, atol=1.e-10):
            raise ValueError("Sampled curves disagree with the fitted Tone or Black Level")
        return {
            "T": _series([tone, y], inputs),
            "B": _series([black, lift, slope, 1. / slope], joins),
            "N": _series([tint, *ab.T], np.asarray(knots[1])),
            "S": _series([saturation, gain], [pivot]),
            "L": _series([low, c1[:, 1], c1[:, 0]], [25. * knee]),
            "H": _series([high, c2[:, 1], c2[:, 0]], [100. * knee]),
            "minimum": f9_model.minimum(design, fit["settings"]["merged_black_level"]),
        }

    return sample, levels, f9_model.maximum(design)


def _json(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")


def _take(item, *names):
    return {key: item[key] for key in names}


def _metrics(fit):
    """Keep public summaries small and omit optimizer points and source fingerprints."""
    starts = fit["starts"]
    stops = Counter(start["stop"] for start in starts)
    scores = {part: {w: _take(fit[part][w], "loss", "mean_delta_e", "p95_delta_e") for w in PAIRS}
              for part in PARTS}
    return {
        **scores, **_take(fit, "settings", "hits", "prefix_loss", "start"),
        "regions": {k: _take(v, "pixels", "mass", "contribution") for k, v in fit["validation_regions"].items()},
        "stops": stops,
        "iterations": sum(s["iterations"] for s in starts),
        "screens": {k: _take(v, "passed") | {"error": v.get("max_error")} for k, v in fit["screens"].items()},
    }


def _payload(report, sample_model, a02):
    blocks = []
    reference = report["reference"]
    default = report["recommendations"].get("retained") or report["recommendations"]["balanced"] or reference
    initial = next(iter(report["targets"]))
    preview = {}

    def store(value):
        key = f"f9-{len(blocks)}"
        blocks.append(f'<script id="{key}" type="application/json">{_json(value)}</script>')
        return key

    models = {}
    for row in report["ranking"]:
        key = row["code"]
        design = report["designs"][key]
        sample, nits, maximum = sample_model(design)
        grades = {}
        for name, grade in report["targets"].items():
            grades[name] = {}
            for objective in PAIRS:
                fit = grade["orders"][key][objective]
                values = {**_metrics(fit), "curves": sample(fit)}
                if key in (default, reference) and name == initial and objective == "photo":
                    preview[key] = values
                grades[name][objective] = store(values)
        costs = {path: {stage: _take(value, "operations", "cpu", "gpu") for stage, value in stats["stages"].items()}
                 for path, stats in report["costs"][key].items()}
        model = {**_take(row, "eligible", "safe", "role", "constants", "branches", "failures", "boundaries"),
                 **(_take(row, "kind", "tangent") if a02 else {}),
                 "design": _take(design, "black", "floor", "locations", "ranges", "shapes", "ties"),
                 "costs": costs, "grades": grades, "maximum": maximum, "nits": nits,
                 "views": {k: row["views"][k]["cost"] for k in VIEWS},
                 "gridParent": row.get("grid_parent"),
                 "neighbors": [_take(v, "index", "lower", "upper") for v in row["neighbors"]],
                 "ablations": {k: _take(v, "code", "holdout", "validation") for k, v in row["ablations"].items()}}
        for part in ("holdout", "validation"):
            model[part] = _take(row[part], "joint_change_pct", "worst_diagonal_grade_pct", "mean_delta_e_squared")
        models[key] = model
    grades = {g: _grade_name(g) for g in report["targets"]}
    return ({"default": default, "grade": initial, "a02": a02,
             **_take(report, "reference", "recommendations"), "models": models,
             "names": LANDMARKS, "grades": grades, "families": BLACKS, "plots": PLOTS, "views": VIEWS},
            blocks, (preview[reference]["curves"], preview[default]["curves"]))


def _grade_name(name):
    if name == "ev0-2383fix":
        return "Direct 2383"
    stock = "5219" if "5219" in name else "8547"
    if name.endswith(stock):
        return stock + " · open XYZ"
    ev = name.split("-")[0][2:].replace("m", "−")
    return stock + " · EV" + ev


def _percent(number):
    return f"{number:+.2f}%" if number is not None else "—"


def _table(headers, rows, *, name):
    head = "".join(f'<th scope="col">{escape(k)}</th>' for k in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody id="{name}">{body}</tbody></table></div>'


def _ranking(models, a02):
    def row(code, model):
        if a02:
            peaks = "Shared" if "highlights" in model["design"]["ties"] else "Independent"
            values = [code, model["kind"].capitalize(), peaks, model["constants"], f'±{model["tangent"]}']
        else:
            values = [code, model["role"], BLACKS[model["design"]["black"]], model["constants"], model["branches"]]
        for part in ("holdout", "validation"):
            values.extend(_percent(model[part][k]) for k in ("joint_change_pct", "worst_diagonal_grade_pct"))
        values.extend(f'{model[p]["mean_delta_e_squared"]:.4f}' for p in ("holdout", "validation"))
        sound = model["safe"] and model["role"] not in ("Reference", "Continuous")
        return [*values, "Yes" if sound else "—", "Yes" if model["eligible"] else "—"]

    columns = ("Highlights", "Constants", "Tangent") if a02 else ("Black Level", "Constants", "Branches")
    return _table(("Model", "Role", *columns, "256 mean", "256 worst", "512 mean",
                   "512 worst", "256 ΔE²", "512 ΔE²", "Sound rounded fit", "Eligible"),
                  (row(k, v) for k, v in models.items()), name="ranking")


def _search(report, a02):
    if a02:
        screen = _table(("Rounded fit", "256 mean", "256 worst", "Minimum savings"),
                        ((r["code"], _percent(r["change"]), _percent(r["worst"]), _percent(r["savings"]))
                         for r in report["short"]), name="screen")
        rejected = "".join(f'<p>{escape(r["name"])} · {escape(r["reason"])}</p>' for r in report["rejected"])
        screen = f"""<details><summary>Rounded shortlist</summary>
<p>Eight placement seeds received 350 iterations each. The best two continued for up to 2,400 steps.
The grouped search and direct rounding then competed on the 256 holdout at 32 starts × 750 steps.
Minimum savings use the least favorable of the four work estimates.</p>{screen}{rejected}</details>"""
    else:
        screen = _table(("Change tested", "Joint Δ", "Worst Δ"),
                        ((r["name"], _percent(r["change"]), _percent(r["worst"])) for r in report["screen"]),
                        name="screen")
        screen = f"""<details><summary>Individual comparisons</summary>
<p>Each change uses eight matched starts and up to 250 steps. These deltas compare training losses.</p>
{screen}</details>"""

    def placement(p):
        yield p["name"]
        yield p.get("seed", "—")
        yield p.get("phase", "—")
        yield "Expanded" if p["expanded"] else "Initial"
        yield f'{p["ratio"]:.7f}'
        yield p["iterations"]
        yield "Yes" if p["converged"] else "—"
        yield ", ".join(map(str, p["boundaries"])) or "—"
        yield " · ".join(f"{v:.4g}" for v in p["shapes"])
        yield " · ".join(f"{v:.5g}" for v in p["locations"])
        yield p["stop"]

    runs = _table(("Placement", "Seed", "Phase", "Bounds", "Loss ratio", "Steps", "Converged", "Boundary hits", "Shapes",
                   "J landmarks, fraction and pivot", "Stop reason"),
                  (placement(p) for p in report["placements"]), name="placements")
    return screen, runs


def _a02_comparisons(report):
    """Expose deduplication, direct pairs and the signed AP1 sensitivity separately from selection."""
    rows = {r["code"]: r for r in report["ranking"]}

    def families():
        for group in ("S", "I"):
            for limit in (2, 3, 4):
                name = f"A02-{group}{limit}"
                code = report["aliases"].get(name)
                if not code:
                    yield [name, "Excluded", "—", "—", "—", "—"]
                    continue
                r = rows[code]
                yield [name, code, _percent(r["holdout"]["joint_change_pct"]),
                       _percent(r["validation"]["joint_change_pct"]), _percent(r["validation"]["worst_diagonal_grade_pct"]),
                       "Pass" if r["eligible"] else " · ".join(r["failures"])]

    table = _table(("Family", "Fitted model", "256 mean", "512 mean", "512 worst", "Checks"),
                   families(), name="families")
    pairs = _table(("Change", "Model", "Compared with", "256 mean", "512 mean"),
                   ((c["kind"].capitalize(), c["code"], c["other"], _percent(c["holdout"]), _percent(c["validation"]))
                    for c in report["comparisons"]), name="comparisons")
    raw = report["raw_leaders"]

    def regions():
        for code, r in rows.items():
            yield [code, *(_percent(r["validation"][w][w]["mean_change_pct"]) for w in PAIRS),
                   *(f'{r["regions"]["uniform"][k]:+.3f}' for k in ("signed_pp", "other_pp")),
                   _percent(r["regions"]["uniform"]["other_change_pct"])]

    signed = _table(("Model", "Photo", "Uniform", "Signed AP1 · pp", "Other regions · pp", "Uniform excluding signed"),
                    regions(), name="signed")
    return f"""<section id="variants">
<h2>Shared or independent highlights</h2>
<p>S ties the Tone and Toning peaks together. I places them independently. Each suffix gives the Tone tangent
limit in stops, symmetric about zero. Identical definitions share one fitted model. Checks use F9-044 as the benchmark.</p>
{table}
<h3>Direct comparisons</h3>
<p>Each percentage compares the first model with the second for the same grade and weight.
Tangent comparisons keep the landmarks fixed. Highlight comparisons use independently optimized layouts.</p>
{pairs}
<h3>Signed AP1 on 512 validation</h3>
<p>Photo and uniform changes compare each fit with F9-044. The two contributions in percentage points
sum to the uniform change. The last column rescales the comparison to the remaining regions for diagnosis.
All colors count toward the official scores.</p>
{signed}
<p>Lowest raw mean ΔE² among numerically sound A02 candidates · 256 holdout
<strong>{escape(raw["holdout"] or "—")}</strong> · 512 validation
<strong>{escape(raw["validation"] or "—")}</strong></p>
</section>"""


def _preview(label, plot, curves, *, plots=PLOTS):
    """Draw the first comparison in the document, independently of script execution."""
    title, kind, column, xunit, yunit, _ = plots[plot]
    xs, ys = zip(*[(c[kind][0], c[kind][column]) for c in curves], strict=True)
    xmin = min(map(min, xs))
    xmax = max(map(max, xs))
    ymin = min(map(min, ys))
    ymax = max(map(max, ys))
    lines = []
    for x, y in zip(xs, ys, strict=True):
        points = " ".join(f"{40+436*(a-xmin)/(xmax-xmin):.2f},{188-164*(b-ymin)/(ymax-ymin):.2f}"
                          for a, b in zip(x, y, strict=True))
        lines.append(f'<polyline points="{points}"/>')
    return f"""<section><h2>{title}</h2><p>{label}</p>
<svg viewBox="0 0 500 225" role="img" aria-label="{title}">
<path d="M40 24V188H476" stroke="#afc1c5" fill="none"/>
<text x="32" y="26" text-anchor="end">{ymax:.0f}</text><text x="32" y="190" text-anchor="end">{ymin:.0f}</text>
<text x="40" y="211">{xmin:.0f}</text><text x="476" y="211" text-anchor="end">{xmax:.0f}</text>
<text x="250" y="211" text-anchor="middle">{xunit}</text><text x="40" y="14">{yunit}</text>
{''.join(lines)}</svg></section>"""


def _transitions(report):
    """Compare fitted response with the original on a common lightness axis."""
    titles = {"f9-044": "F9-044", "reciprocal": "Reciprocal", "gentle": "Gentle", "strong": "Strong",
              "smooth-half": "Smooth · p = ½", "smooth": "Smooth · p = 1", "smooth-two": "Smooth · p = 2",
              **{f"bridge{d}": f"Bridge · d = {d}" for d in (2, 3, 4, 6)}}
    ranking = report["ranking"]
    reference = next(r for r in ranking if r["code"] == "f9-044")
    leaders = report.get("leaders", {})
    minima = ""
    if leaders:
        minima = (f'<p>Lowest relative error among numerically sound rounded alternatives · 256 holdout '
                  f'<strong>{titles.get(leaders["holdout"], "—")}</strong> · 512 validation '
                  f'<strong>{titles.get(leaders["validation"], "—")}</strong></p>')

    def row(item):
        yield titles[item["code"]]
        yield f'{item["a"]:.4g}'
        for j in ("50", "100", "200"):
            yield f'{item["response"][j]:.1%}'
        for part in ("holdout", "validation"):
            yield _percent(item[part]["joint_change_pct"])
            yield _percent(item[part]["worst_diagonal_grade_pct"])
        for part in ("holdout", "validation"):
            yield f'{item[part]["mean_delta_e_squared"]:.4f}'
        yield _percent(item["highlight_change_pct"])
        for path in ("display", "open"):
            yield " / ".join(str(item["views"][device + "_" + path]["cost"]) for device in ("cpu", "gpu"))
        yield " · ".join(item["failures"]) or "Pass"

    table = _table(("Axis", "A", "At 50", "At 100", "At 200", "256 mean", "256 worst", "512 mean",
                    "512 worst", "256 ΔE²", "512 ΔE²", "Highlights", "Display CPU / GPU", "Open CPU / GPU", "Checks"),
                   map(row, ranking), name="transitionRows")

    def curve(r):
        xs = list(range(201))
        return {"slope": [xs, [100. * r["response"][str(j)] for j in xs]]}

    diagrams = []
    for item in sorted(ranking, key=lambda r: not r["code"].startswith("smooth")):
        code = item["code"]
        if code == "f9-044":
            continue
        plot = {code: (titles[code], "slope", 1, "|Jₐ|", "Slope response (%)", "")}
        label = f'F9-044 dashed · A = {item["a"]:g} solid'
        diagrams.append(_preview(label, code, [curve(reference), curve(item)], plots=plot))
    rejected = "".join(f'<p>{titles[p["kind"]]} · A = {p["best"]["a"]:.5g} · {escape(p["reason"])}</p>'
                       for p in report["placements"] if p["reason"])
    return f"""<section id="transitions"><h2>Shadow Slope Transition</h2>
<p>These separate 32-start fits use the original F9-044 landmarks except for A. The graphs show the fraction
of the selected Compression Slope applied at each lightness. Smooth curves reach half strength at A and approach
full strength gradually. All other curves reach full strength at A. The bridge has response 1/d at A/2.</p>
<p>Highlights show the change in matched 512 error for source Y ≥ 1. The same checks apply to each curve.
This comparison leaves the full-budget landmark ranking unchanged.</p>{minima}{table}{rejected}
<div class="grid">{''.join(diagrams)}</div></section>"""


def html(report, *, sample_model=sampler, transitions=None, a02=False):
    index, blocks, curves = _payload(report, sample_model, a02)
    models = index["models"]
    reference, default, grade = index["reference"], index["default"], index["grade"]

    screen, placements = _search(report, a02)
    recommendations = index["recommendations"]
    fallback = recommendations.get("retained") if not recommendations["balanced"] else None
    note = "No model passed every check. F9-044 remains the reference."
    if recommendations["balanced"]:
        note = (f"<strong>Selected · {escape(default)}</strong> passed every check." if a02 else
                "The recommendation awaits review. F9-044 remains the reference.")
    if fallback:
        group = "A02 candidates" if a02 else "candidates"
        note += (f" <strong>Retained for research · {escape(fallback)}</strong> had the lowest 256 holdout "
                 f"loss among numerically sound rounded {group}. Check the validation "
                 "regressions before using it.")
    elif a02 and not recommendations["retained"]:
        note += " No A02 candidate met the numerical and landmark requirements."
    failed = [f'{_grade_name(g)} / {w} · {stage}' for g, grade in report["targets"].items()
              for w, fit in grade["orders"][reference].items()
              for stage, check in fit["screens"].items() if not check["passed"]]
    if failed:
        note += ' <strong class="bad">Reference checks failed for ' + escape(", ".join(failed)) + ".</strong>"
    label = f'{escape(index["grades"][grade])} · Photo · F9-044 vs {escape(default)}'
    preview = "".join(_preview(label, plot, curves) for plot in ("tone", "black"))
    selected = models[default]
    positions = []
    for i, name in enumerate(LANDMARKS):
        value = selected["design"]["locations"][i]
        native = "—" if i == 9 and selected["design"]["black"] != "current" else f"{value:.5f}"
        row = [name, native]
        if i < 9:
            nits = selected["nits"][i]
            row.extend((f"{nits:.3f}", f"{math.log2(nits / 203.):.3f}"))
        else:
            row.extend(("—", "—"))
        positions.append(row)
    table = _table(("Landmark", "J or fraction", "Nits", "EV"), positions, name="staticLandmarks")
    preview += f'<section><h2>{escape(default)} shared constants</h2>{table}</section>'

    choices = []
    leaders = report.get("leaders", {})
    if leaders:
        choice = "Study selection" if a02 else ("Research fit" if fallback else "Recommended")
        cards = [(choice, recommendations["retained"], "holdout"),
                 ("Lowest 256 · sound", leaders["holdout"], "holdout"),
                 ("Lowest 512 · sound", leaders["validation"], "validation")]
        note += (" Only the original A02 and its six refinements compete for selection. "
                 "The minima require rounded landmarks and passing numerical checks." if a02 else
                 " Both relative minima require rounded landmarks and passing numerical checks. They include refits "
                 "that revert one change. The 512 result is for comparison only.")
    else:
        cards = [("Recommended", recommendations["balanced"], "holdout"),
                 ("Lowest loss", recommendations["best"], "holdout"),
                 ("Simplest", recommendations["simplest"], "holdout")]
    for title, code, part in [*cards, ("Reference", reference, "holdout")]:
        value = "No qualifier" if not code else _percent(models[code][part]["joint_change_pct"])
        label = (code + (" · 512" if part == "validation" else " · 256")) if code else "—"
        choices.append(f'<button data-model="{escape(code or "")}" data-part="{part}" disabled><small>{title}</small>'
                       f'<strong>{value}</strong><span>{escape(label)}</span></button>')
    if transitions and any(report[k] != transitions[k] for k in ("chart", "validation_chart")):
        raise ValueError("Inconsistent transition charts")
    if a02:
        title = "Historical A02 optimization"
        peak = models["A02"]["nits"][7]
        note = ("In this study, A02 used a shared Tone peak and Toning Highlights anchor at "
                f"{math.log2(peak / 203.):+.1f} EV ({peak:,.2f} nits). " + note)
        extra = _a02_comparisons(report)
        link = '<a href="#variants">A02 variants</a>'
        preferences = "fewer independent constants, a narrower tangent range, lower estimated work and then lower loss"
    else:
        title = "F9-044 landmark study"
        extra = _transitions(transitions) if transitions else ""
        link = '<a href="#transitions">Slope curves</a>' if transitions else ""
        preferences = "fewer shared constants and branches, then lower estimated work"
    return (_PAGE.replace("<!--counts-->", f'{len(models)} models · {len(index["grades"])} grades')
            .replace("<!--study-title-->", title).replace("<!--preferences-->", preferences)
            .replace("<!--extra-->", extra).replace("<!--extra-link-->", link)
            .replace("<!--note-->", note).replace("<!--choices-->", "".join(choices))
            .replace("<!--preview-->", preview).replace("<!--ranking-->", _ranking(models, a02))
            .replace("<!--screen-->", screen).replace("<!--placements-->", placements)
            .replace("<!--data-->", _json(index)).replace("<!--fits-->", "\n".join(blocks)))


def combined(historical, explorer, landmarks=None):
    """Isolate styles and controls while keeping every static view available offline."""
    if ('id="study" type="application/json"' not in historical or 'id="preview"' not in historical or
            explorer.count("<!--switch-->") != 1 or explorer.count("<!--archive-->") != 1):
        raise ValueError("Expected complete F9 and historical explorers")

    def frame(title, key, page):
        encoded = escape(page, quote=False).replace("'", "&#39;")
        return f"""<iframe title="{title}" id="{key}" loading="lazy" srcdoc='{encoded}'></iframe>"""

    archive = frame("Tone comparison", "archive", historical)
    switches = '<div id="history"></div>'
    links = '<a href="#landmarks">F9 landmarks</a>'
    if landmarks is not None:
        if 'id="variants"' not in explorer or 'id="transitions"' not in landmarks or 'id="ranking"' not in landmarks:
            raise ValueError("Expected complete A02 and F9 explorers")
        switches += '<div id="f9"></div>'
        links = '<a href="#landmarks">A02 study</a><a href="#f9">F9 landmarks</a>'
        archive += frame("F9 landmarks", "f9Archive", landmarks)
    bar = f"""<nav class="switch" aria-label="Study">{links}<a href="#history">Tone comparison</a></nav>"""
    return explorer.replace("<!--switch-->", switches + bar).replace("<!--archive-->", archive)


_PAGE = """<!doctype html>
<html lang="en" translate="no">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title><!--study-title--> · Perceptual Grade</title>
<style>
:root{font:14px/1.5 system-ui,sans-serif;--ink:#142e36;--muted:#536874;--sea:#006858;--aqua:#d9f4ec;
 --line:#d9e1e3;--warm:#a23c21;--accent:#375dab;background:#f5f7f8;color:var(--ink);
 font-variant-numeric:tabular-nums}
*{box-sizing:border-box;min-width:0}body,h1,h2,h3,p,figure{margin:0}
:focus-visible{outline:3px solid #347bd8;outline-offset:1px}
#history,#f9{position:fixed;top:0}
.switch{display:flex;height:50px;gap:5px;padding:6px 8px;align-items:stretch;justify-content:center;background:#163e43;
 flex-wrap:nowrap}
.switch a{color:white;text-decoration:none;font-size:14px;font-weight:600;padding:7px 12px;border-radius:7px;
 display:flex;align-items:center;justify-content:center;line-height:1.1;text-align:center}
.switch a:first-child,#history:target~.switch a:last-child,#f9:target~.switch a[href="#f9"]{color:#163e43;background:var(--aqua)}
#history:target~.switch a:first-child,#f9:target~.switch a:first-child{color:white;background:none}
iframe{border:none;display:block;visibility:hidden;position:absolute;left:0;top:50px;width:100%;height:calc(100vh - 50px);
 height:calc(100dvh - 50px)}
#history:target~#archive,#f9:target~#f9Archive{visibility:visible}
#history:target~#landmarks,#f9:target~#landmarks,[hidden]{display:none!important}
#landmarks{max-width:1400px;margin:auto;padding:24px clamp(12px,2.5vw,36px) 48px}
h1,h2,h3{line-height:1.2;letter-spacing:-.025em}h1{font-size:clamp(26px,3vw,38px);letter-spacing:-.04em;margin:5px 0}
h2{font-size:19px}h3{font-size:15px;margin-top:16px}
p,small,summary,output,label{font-size:13px;color:var(--muted)}p{margin-top:6px}
.kicker{font-size:12px;font-weight:660;text-transform:uppercase;letter-spacing:.08em;color:var(--sea)}
.kicker:before{content:"";display:inline-block;background:conic-gradient(#ed9a54,#d6ce66,#60c799,#529fe9,#ac7bc4,#dd6573,#ed9a54);
 height:17px;aspect-ratio:1;border-radius:50%;vertical-align:-4px;margin-right:8px}
.line,.tools,nav,.legend{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap}.line{justify-content:space-between}
.tools{margin-top:12px}.tools label{display:grid;gap:4px;flex:1 1 150px}.tools label:first-child{flex-grow:1.8}
a{color:var(--accent);font-size:13px}
section,details,.cards button{border:1px solid var(--line);border-radius:12px;background:white}
section,details{padding:16px 18px;margin-top:14px}details details{margin-top:10px;padding:10px}
summary{font-weight:630;cursor:pointer}summary:hover{color:var(--sea)}
details>summary{font-size:15px;color:var(--ink)}
input,select,button{font:inherit;cursor:pointer;accent-color:var(--sea)}
select,button{background:white;border-radius:7px;border:1px solid #afc1c5;color:var(--ink);padding:6px 9px;max-width:100%}
button:hover,select:hover{color:var(--sea);border-color:var(--sea)}
select{font-size:14px}option{color:var(--ink)}
.cards,.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 14px;align-items:start}
#preview section:last-child{grid-column:1/-1}
.cards{grid-template-columns:repeat(4,1fr);margin:18px 0 0}
.cards button{padding:12px 16px;text-align:left;line-height:1.25}
.cards button:disabled{cursor:default;color:var(--muted)}
.cards strong{display:block;font-size:23px;letter-spacing:-.025em;margin:6px 0}
.cards button[aria-pressed=true]{background:#163e43;color:white}
.cards button[aria-pressed=true] small{color:var(--aqua)}
#controls{border-top:3px solid var(--sea)}
#reason,#evidence,#status{overflow-wrap:anywhere}
#status{background:#fff0d3;padding:10px 14px;border-radius:8px;color:#734615}
.legend{margin-top:12px;font-weight:620;font-size:13px}
.legend span:before{content:"";display:inline-block;width:28px;vertical-align:middle;margin-right:6px;border-top:3px solid}
.legend span:first-child:before{border-top-style:dashed}
.ref{color:var(--accent)}.current,.good{color:var(--sea)}.bad{color:var(--warm)}
svg{width:100%;height:auto;display:block;touch-action:pan-y;margin-top:10px}
svg text{fill:var(--muted);font:13px system-ui,sans-serif}
svg line{stroke:#dbe4e5}svg polyline{fill:none;stroke:var(--sea);stroke-width:2.6;stroke-linejoin:round}
svg polyline:first-of-type{stroke:var(--accent);stroke-dasharray:6 4;stroke-width:2.2}
svg circle{stroke:white;stroke-width:1.3}svg .guide{stroke:#8198a6;stroke-dasharray:3 3}
figure svg{cursor:crosshair}figure input{width:100%}
output{display:block;font-weight:600;min-height:22px}
.scroll{overflow:auto;margin-top:9px;max-height:420px}
table{width:100%;text-align:right;border-collapse:collapse;font-size:13px;white-space:nowrap}
th,td{padding:6px 8px;border-bottom:1px solid #e5ebed}th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--muted);position:sticky;top:0;background:#f1f5f6;box-shadow:0 1px var(--line)}
tr.active{background:var(--aqua)}tr:hover{background:#f2faf7}
td button{border:none;padding:0;color:var(--accent);font-weight:610;background:none}
td button:hover{text-decoration:underline}#ranking tr,#errors tr{scroll-margin:40px}
#ranking td:nth-child(2),#ranking td:nth-child(3){text-align:left}
#settings td:first-child{white-space:normal;overflow-wrap:anywhere}
#placements td:nth-last-child(-n+2){max-width:390px;white-space:normal;text-align:left}
#placements td:nth-last-child(2){min-width:245px}
#families td:last-child{white-space:normal;text-align:left;min-width:220px}
#plot1,#plot2{max-width:100%}
#provenance{margin-top:18px}
@media(max-width:940px){.grid{grid-template-columns:1fr}.cards{grid-template-columns:1fr 1fr;gap:8px}}
@media(max-width:580px){
 #landmarks{padding-top:16px}section,details{padding:12px}
 .cards button{padding:10px}.cards strong{font-size:19px}
 .cards button>span,.cards button>small{font-size:12px}
 td,th{padding:6px}.switch a{padding:8px 7px;font-size:13px}
 .tools{gap:7px}.tools label{flex:1 1 45%}select{padding:7px 3px}
}
</style>
</head>
<body>
<!--switch-->
<div id="landmarks">
<header>
<div class="line"><span class="kicker">Perceptual Grade · <!--counts--></span>
<nav><a href="#finalists">Finalists</a><!--extra-link--><a href="#search">Search history</a></nav></div>
<h1><!--study-title--></h1>
<p><!--note--> Percentages show relative changes in mean squared modCAM16 UCS ΔE against a fresh F9-044 fit.
Negative values indicate lower error.</p>
<div class="cards" id="choices"><!--choices--></div>
</header>
<div id="preview" class="grid"><!--preview--></div>
<p id="status" role="status" hidden></p>
<main id="interactive" hidden>
<section id="controls">
<div class="line"><h2 id="title"></h2><strong id="eligibility"></strong></div>
<p id="reason"></p>
<div class="tools">
<label>Model<select id="model"></select></label>
<label id="compareLabel" hidden>Compare with<select id="compare"></select></label>
<label>Grade<select id="grade"></select></label>
<label>Training → scoring<select id="pair">
<option value="photo-photo">Photo → photo</option><option value="uniform-uniform">Uniform → uniform</option>
<option value="photo-uniform">Photo → uniform</option><option value="uniform-photo">Uniform → photo</option>
</select></label>
<label>Chart<select id="chart"><option value="holdout">256 holdout</option><option value="validation">512 validation</option>
<option value="fit">256 training</option></select></label>
</div>
<div class="legend"><span class="ref" data-base>F9-044</span><span class="current" id="legend"></span></div>
<p>Each plot isolates one stage at the selected grade’s fitted settings. Training determines the curves.
Scoring and chart changes only affect error measurements.</p>
<p id="compareNote" hidden>The comparison affects the plots, grade scores, settings and work below.
The selection, checks and ranking always use F9-044 as the reference.</p>
</section>
<div class="grid" id="panels"></div>
<div class="grid">
<section><h2>Shared constants</h2>
<p>J values use H–K brightness in Tone and achromatic lightness elsewhere. Neutral equivalents use 203-nit white.</p>
<div class="scroll"><table><thead><tr><th>Position</th><th data-base>F9-044</th><th>Selected</th><th>Nits</th><th>EV</th></tr></thead>
<tbody id="locations"></tbody></table></div>
<p id="evidence"></p><p id="ranges"></p>
</section>
<section><h2>Fitted Black Level</h2>
<p>Inverse amplification is the reciprocal of the minimum slope for this fit.</p>
<div class="scroll"><table><thead><tr><th>Measurement</th><th data-base>F9-044</th><th>Selected</th></tr></thead>
<tbody id="black"></tbody></table></div>
<h3>Shift at the input knots</h3>
<p>All three input levels remain independently adjustable. The white knot stays at 203 nits.</p>
<div class="scroll"><table><thead><tr><th>Tone source</th><th><span data-base>F9-044</span> nits</th><th>Selected nits</th></tr></thead>
<tbody id="sources"></tbody></table></div>
</section>
</div>
<section><h2>Grade errors</h2><p id="errorNote"></p>
<div class="scroll"><table><thead><tr><th>Grade</th><th><span data-base>F9-044</span> ΔE²</th><th>Selected ΔE²</th><th>Change</th>
<th>Mean ΔE</th><th>P95 ΔE</th><th>First 32 · fit ΔE²</th><th>64 · fit ΔE²</th><th>Fit change</th></tr></thead>
<tbody id="errors"></tbody></table></div>
<h3>Matched and crossed scoring</h3><p>Each grade has equal weight. Only matched rows determine eligibility.</p>
<div class="scroll"><table><thead><tr><th>Training → scoring</th><th>Mean change</th><th>Worst change</th>
<th>Worst grade</th></tr></thead><tbody id="pairs"></tbody></table></div></section>
<div class="grid">
<section><h2>Regional error contributions</h2>
<p id="regionNote"></p>
<div class="scroll"><table><thead><tr><th>512 sample group</th><th>Weight</th><th data-base>F9-044</th><th>Selected</th>
<th>Δ points</th></tr></thead><tbody id="regions"></tbody></table></div>
</section>
<section><h2>Estimated work per pixel</h2>
<p>Display includes AP1 limiting and excludes ACES. Open combines forward and inverse. These are weighted operations.</p>
<div class="scroll"><table><thead><tr><th>View</th><th data-base>F9-044</th><th>Selected</th><th>Change</th></tr></thead>
<tbody id="costs"></tbody></table></div>
<h3>Work by stage</h3><div class="scroll"><table><thead><tr><th>Stage</th><th>Display CPU</th>
<th>Display GPU</th><th>Open CPU</th><th>Open GPU</th><th>Display ops</th><th>Open ops</th></tr></thead>
<tbody id="stages"></tbody></table></div>
</section>
</div>
<div class="grid">
<section><h2>Boundary and convergence checks</h2><p id="boundary"></p>
<p>Neighbor columns show joint relative training loss after moving one landmark by one grid step.</p>
<div class="scroll"><table><thead><tr><th>Position</th><th>Lower ratio</th><th>Upper ratio</th></tr></thead>
<tbody id="neighbors"></tbody></table></div>
<h3>Per-grade slider limits</h3><p id="hits"></p>
<h3>Fit termination</h3><p id="fitSummary"></p>
<div class="scroll"><table><thead><tr><th>Stop reason</th><th>Starts</th></tr></thead><tbody id="stops"></tbody></table></div>
</section>
<section><h2>Range and safety checks</h2>
<p>Each change is compared with a refit that reverts just that change. A wider range or lower safety floor needs at least
0.5% lower joint loss on each chart.</p>
<div class="scroll"><table><thead><tr><th>Change</th><th>Reverted model</th><th>256 Δ</th><th>512 Δ</th></tr></thead>
<tbody id="ablations"></tbody></table></div>
<h3>Numerical checks</h3><div class="scroll"><table><thead><tr><th>Stage</th><th>Maximum error</th><th>Result</th></tr></thead>
<tbody id="checks"></tbody></table></div>
</section>
</div>
<details><summary>Fitted grade settings</summary>
<div class="scroll"><table><thead><tr><th>Control</th><th data-base>F9-044</th><th>Selected</th><th>At limit</th></tr></thead>
<tbody id="settings"></tbody></table></div></details>
</main>
<section id="finalists">
<h2>Full-budget comparison</h2>
<p>Ranking uses the mean percentage change in ΔE² across 18 matched fits, one photo and one uniform fit per grade.
The worst value is the largest increase for one fit. The ΔE² columns give the raw means across the same fits.
Select a model to inspect it above.</p>
<!--ranking-->
<p>The 256 holdout sets the ranking. Frozen settings receive a separate check on the 512 chart.
Both charts allow a mean regression up to 1% and a worst regression up to 5%. Each work estimate allows 5% extra cost.
Within 1% of the best eligible holdout loss ratio, the recommendation favors <!--preferences-->.
Rounding is required. Continuous fits are diagnostic only. If none pass every check,
the research fit minimizes 256 holdout loss among numerically sound rounded candidates with interior landmarks
and a tested neighbor on each side of each independent value.</p>
</section>
<!--extra-->
<section id="search">
<h2>Search history</h2>
<!--screen-->
<details><summary>Continuous placement and boundary checks</summary>
<p>Shapes list the Toning exponent, Tone tangent exponent and Compression shape. Positions follow the shared constants
table. A search boundary disqualifies an estimated constant. Structural simplifications compete separately.</p>
<!--placements--></details>
</section>
<p id="provenance">Linear → Warp Density + Hue → exact Tone + Squared Follow → Black Level → Toning →
Saturation → Compression → Warp Exposure → Output. Open grading uses scene-linear XYZ D65.
Display grading adds AP1 gamut limiting and the ACES 2.0 SDR Rec.709 view.</p>
</div>
<script id="study" type="application/json"><!--data--></script>
<!--fits-->
<script>
(function(){
'use strict';
const get=id=>document.getElementById(id);
const text=(id,value)=>{get(id).textContent=value;};
const read=id=>JSON.parse(get(id).textContent);
const fmt=(value,n=4)=>Number.isFinite(value)?value.toFixed(n):'—';
const pct=value=>Number.isFinite(value)?(value>0?'+':'')+fmt(value,2)+'%':'—';
const change=(before,after)=>100*(after/before-1);
const info=value=>value>0?'bad':value<0?'good':'';
const join=list=>list.length?list.join(', '):'None';
const human=word=>word.split('_').join(' ');
const fail=(error)=>{
  get('interactive').hidden=true;
  get('preview').hidden=false;
  get('status').hidden=false;
  text('status','Interactive comparison unavailable. '+error.message+' Showing the initial comparison.');
};
function add(parent,tag,value,style){
  const el=document.createElement(tag);
  if(value!=null)el.textContent=value;
  if(style)el.className=style;
  parent.appendChild(el);
  return el;
}
function clear(id){text(id,'');}
function row(id,values,active=false){
  const tr=add(get(id),'tr',null,active?'active':'');
  values.forEach(v=>add(tr,'td',v));
  return tr;
}
function clickable(td,callback){
  const label=td.textContent;
  td.textContent='';
  add(td,'button',label).onclick=callback;
}
function svg(root,tag,attrs,value){
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const k in attrs)el.setAttribute(k,attrs[k]);
  if(value!=null)el.textContent=value;
  root.appendChild(el);
  return el;
}
function sample(x,y,t){
  if(t<x[0]||t>x[x.length-1])return null;
  let i=1;
  while(i<x.length-1&&x[i]<t)i++;
  return y[i-1]+(t-x[i-1])/(x[i]-x[i-1])*(y[i]-y[i-1]);
}
function makePlot(plots,index,start){
  const section=add(get('panels'),'section'), name='plot'+index;
  const control=add(section,'label','Response '+index+'  ');
  const select=add(control,'select');
  select.id=name;
  for(const [id,plot] of Object.entries(plots))select.add(new Option(plot[0],id));
  select.value=start;
  const note=add(section,'p'),figure=add(section,'figure');
  const canvas=svg(figure,'svg',{viewBox:'0 0 500 260',role:'img'});
  const slider=add(figure,'input');
  slider.type='range'; slider.min=0; slider.max=1000; slider.value=500;
  const value=add(figure,'output');
  return (reference,selected,code,baseName)=>{
    const [title,kind,column,xaxis,yaxis,caption]=plots[select.value];
    note.textContent=caption;
    canvas.textContent='';
    canvas.setAttribute('aria-label',title);
    slider.setAttribute('aria-label',title+' input');
    const data=[reference[kind],selected[kind]];
    const xs=data.map(v=>v[0]),ys=data.map(v=>v[column]);
    const left=Math.min(xs[0][0],xs[1][0]),right=Math.max(...xs[0],...xs[1]);
    const bottom=Math.min(0,...ys[0],...ys[1]),top=Math.max(0,...ys[0],...ys[1]);
    const ymax=top===bottom?bottom+1:top;
    const x=a=>48+(a-left)/(right-left)*430,y=b=>218-(b-bottom)/(ymax-bottom)*185;
    for(let i=0;i<=4;i++){
      const h=left+(right-left)*i/4,v=bottom+(ymax-bottom)*i/4;
      svg(canvas,'line',{x1:48,x2:478,y1:y(v),y2:y(v)});
      svg(canvas,'line',{x1:x(h),x2:x(h),y1:33,y2:218});
      svg(canvas,'text',{x:x(h),y:236,'text-anchor':'middle'},fmt(h,1));
      svg(canvas,'text',{x:41,y:y(v)+4,'text-anchor':'end'},fmt(v,ymax-bottom<5?2:1));
    }
    svg(canvas,'text',{x:262,y:257,'text-anchor':'middle'},xaxis);
    svg(canvas,'text',{x:48,y:17},yaxis);
    if(column===1&&kind!=='N'){
      const lo=Math.max(left,bottom),hi=Math.min(right,ymax);
      if(lo<hi)svg(canvas,'line',{x1:x(lo),x2:x(hi),y1:y(lo),y2:y(hi),class:'guide'});
    }
    data.forEach((series,i)=>{
      svg(canvas,'polyline',{points:xs[i].map((a,j)=>x(a)+','+y(ys[i][j])).join(' ')});
      for(const k of series[series.length-1]){
        svg(canvas,'circle',{cx:x(xs[i][k]),cy:y(ys[i][k]),r:i===0?4.8:3.5,fill:i===0?'var(--accent)':'var(--sea)'});
      }
    });
    const guide=svg(canvas,'line',{y1:33,y2:218,class:'guide'});
    slider.oninput=()=>{
      const t=left+(right-left)*slider.value/1000;
      const values=data.map((_,i)=>fmt(sample(xs[i],ys[i],t),3));
      guide.setAttribute('x1',x(t));
      guide.setAttribute('x2',x(t));
      value.textContent=xaxis+' '+fmt(t,2)+'  ·  '+baseName+'  '+values[0]+'  ·  '+code+'  '+values[1];
    };
    canvas.onpointermove=e=>{
      const rect=canvas.getBoundingClientRect();
      slider.value=1000*((e.clientX-rect.left)*500/rect.width-48)/430;
      slider.oninput();
    };
    slider.oninput();
  };
}

try{
  const study=read('study'),models=study.models,ref=study.reference;
  const compare=get('compare'),baseLabel=key=>key===ref?'F9-044':key;
  const grades=Object.keys(study.grades), cards=get('choices').querySelectorAll('button');
  const label=g=>study.grades[g];
  const plots=[makePlot(study.plots,1,'tone'),makePlot(study.plots,2,'black')];
  const rank=get('ranking').rows;
  function select(key){
    get('model').value=key;
    render();
    get('controls').scrollIntoView({block:'start'});
  }
  function buttons(){
    for(const btn of cards){
      const key=btn.dataset.model;
      if(!key)continue;
      btn.disabled=false;
      btn.onclick=()=>{
        get('chart').value=btn.dataset.part;
        compare.value=ref;
        select(key);
      };
    }
    for(const tr of rank){
      const key=tr.cells[0].textContent;
      tr.dataset.code=key;
      clickable(tr.cells[0],()=>select(key));
      const m=models[key];
      [m.holdout,m.validation].forEach((p,i)=>{
        tr.cells[5+2*i].className=info(p.joint_change_pct);
        tr.cells[6+2*i].className=p.worst_diagonal_grade_pct>5+1e-12?'bad':'';
      });
    }
    if(study.a02){
      for(const tr of get('families').rows){
        const key=tr.cells[1].textContent;
        if(models[key])clickable(tr.cells[1],()=>select(key));
      }
      for(const tr of get('comparisons').rows){
        const key=tr.cells[1].textContent,other=tr.cells[2].textContent;
        if(models[key]&&models[other])clickable(tr.cells[1],()=>{compare.value=other;select(key);});
      }
    }
  }
  function modelInfo(key,m,fit,reference,base){
    const d=m.design;
    for(const element of document.querySelectorAll('[data-base]'))element.textContent=baseLabel(compare.value);
    for(const b of cards)b.setAttribute('aria-pressed',String(b.dataset.model===key&&b.dataset.part===get('chart').value));
    for(const tr of rank)tr.className=tr.dataset.code===key?'active':'';
    text('title',baseLabel(key)+' · '+study.families[d.black]+' · '+(study.a02?m.kind+' · ±'+m.tangent+' stops':m.role));
    text('legend',baseLabel(key));
    text('eligibility',m.kind==='benchmark'?'Benchmark':key===ref?'Reference':m.eligible?'Eligible':
      key===study.recommendations.retained?'Retained for research':'Diagnostic');
    get('eligibility').className=key===ref||m.kind==='benchmark'?'ref':m.eligible?'good':'bad';
    text('reason',m.failures.length?m.failures.join(' · '):'Matched change on the 256 holdout '+
      pct(m.holdout.joint_change_pct)+' · Independent 512 change '+pct(m.validation.joint_change_pct));
    clear('locations');
    function location(model,i){
      return i===9&&model.design.black!=='current'?'—':fmt(model.design.locations[i],5);
    }
    study.names.forEach((name,i)=>{
      const n=m.nits[i];
      row('locations',[name+(i<9?' · J':''),location(base,i),location(m,i),fmt(n,3),fmt(Math.log2(n/203),3)]);
    });
    text('evidence','Toning exponent '+fmt(d.shapes[0],3)+' · Tone tangent exponent '+fmt(d.shapes[1],3)+
      ' · Compression shape '+fmt(d.shapes[2],3));
    const ties={'fade-tone':'Fade = Tone Midtones','fade-toning':'Fade = Toning Midtones',
      'midtones':'Shared Midtones','highlights':'Shared Highlights'};
    text('ranges','Shared positions · '+join(d.ties.map(v=>ties[v]||v))+
      (study.a02?'  /  Tone tangent · ±'+m.tangent+' stops':'  /  Extended ranges · '+join(d.ranges)));
    clear('black');
    function measurement(name,a,b){row('black',[name,fmt(a),fmt(b)]);}
    measurement('Fitted lift in J',reference.settings.merged_black_level,fit.settings.merged_black_level);
    measurement('Lift limit in J',base.maximum,m.maximum);
    measurement('Safety floor',base.design.floor,d.floor);
    measurement('Minimum slope',reference.curves.minimum,fit.curves.minimum);
    measurement('Peak inverse amplification',1/reference.curves.minimum,1/fit.curves.minimum);
    clear('sources');
    for(const name of ['Shadows','Midtones','Highlights']){
      const id='input_'+name.toLowerCase()+'_nits';
      row('sources',[name,fmt(reference.settings[id]),fmt(fit.settings[id])]);
    }
    clear('settings');
    for(const [k,v] of Object.entries(fit.settings)){
      const hit=fit.hits.includes(k);
      row('settings',[human(k),fmt(reference.settings[k],6),fmt(v,6),hit?'Yes':'—'],hit);
    }
  }
  function scores(m,grade,train,score,chart,candidate,baseline,base){
    const index=g=>read(m.grades[g][train]);
    const stats=[...get('pair').options].map(o=>{
      const [t,s]=o.value.split('-');
      const list=grades.map(g=>{
        const a=read(base.grades[g][t])[chart][s].loss;
        const b=read(m.grades[g][t])[chart][s].loss;
        return change(a,b);
      });
      const worst=Math.max(...list);
      return [o.textContent,pct(list.reduce((x,y)=>x+y,0)/list.length),pct(worst),label(grades[list.indexOf(worst)])];
    });
    clear('pairs');
    stats.forEach((values,i)=>row('pairs',values,i===get('pair').selectedIndex));
    text('errorNote',get('chart').selectedOptions[0].textContent+' · '+get('pair').selectedOptions[0].textContent+
      '. The last three columns compare training loss under '+train+' weights.');
    clear('errors');
    for(const g of grades){
      const fit=index(g), a=read(base.grades[g][train])[chart][score].loss;
      const b=fit[chart][score],delta=change(a,b.loss),loss=fit.fit[train].loss;
      const tr=row('errors',[label(g),fmt(a),fmt(b.loss),pct(delta),fmt(b.mean_delta_e),fmt(b.p95_delta_e),
        fmt(fit.prefix_loss),fmt(loss),pct(change(fit.prefix_loss,loss))],g===grade);
      tr.cells[3].className=info(delta);
      clickable(tr.cells[0],()=>{get('grade').value=g; render();});
    }
    clear('regions');
    text('regionNote',label(grade)+' · 512 validation · '+train+' scoring. The last column gives each region’s '+
      'contribution to the percentage change in matched error.');
    for(const [k,v] of Object.entries(candidate.regions)){
      const a=baseline.regions[k].contribution;
      const delta=100*(v.contribution-a)/baseline.validation[train].loss;
      const tr=row('regions',[human(k),fmt(100*v.mass,2)+'%',fmt(a),fmt(v.contribution),fmt(delta,3)]);
      tr.cells[4].className=info(delta);
    }
  }
  function work(m,base){
    clear('costs');
    for(const [k,v] of Object.entries(study.views)){
      const delta=change(base.views[k],m.views[k]);
      row('costs',[v,base.views[k],m.views[k],pct(delta)]).cells[3].className=info(delta);
    }
    const stages={X:'Warp Hue + Density',T:'Tone + Follow',B:'Black Level',N:'Toning',S:'Saturation',C:'Compression',
      E:'Warp Exposure',Enter:'Open chart',Linear:'Linear',Output:'Output',BlackSettings:'Lift settings'};
    const names=new Set();
    for(const costs of Object.values(m.costs))for(const stage in costs)names.add(stage);
    clear('stages');
    for(const name of names){
      const values=Object.keys(study.views).concat('operations_display','operations_open').map(view=>{
        const [device,mode]=view.split('_');
        const paths=mode==='display'?['display']:['open','inverse'];
        return paths.reduce((sum,p)=>sum+(m.costs[p][name]?m.costs[p][name][device]:0),0);
      });
      row('stages',[stages[name]||name,...values]);
    }
  }
  function checks(m,fit){
    text('boundary','Shared boundary hits · '+join(m.boundaries.map(human))+
      (m.gridParent?' · Grid measurements from '+m.gridParent+' before reverting one change':''));
    clear('neighbors');
    const neighbors=m.gridParent?models[m.gridParent].neighbors:m.neighbors;
    for(const v of neighbors)row('neighbors',[study.names[v.index],fmt(v.lower,6),fmt(v.upper,6)]);
    if(!neighbors.length)row('neighbors',['No grid comparison','—','—']);
    text('hits',join(fit.hits.map(human)));
    text('fitSummary',(fit.start==null?'Reset won':'Winning start '+fit.start)+' · '+fit.iterations.toLocaleString()+
      ' total iterations');
    clear('stops');
    for(const [k,v] of Object.entries(fit.stops))row('stops',[human(k),v]);
    clear('ablations');
    for(const [k,v] of Object.entries(m.ablations)){
      const tr=row('ablations',[human(k),v.code,pct(v.holdout),pct(v.validation)]);
      if(models[v.code])clickable(tr.cells[1],()=>select(v.code));
    }
    if(!Object.keys(m.ablations).length)row('ablations',['No reversion required','—','—','—']);
    clear('checks');
    for(const [k,v] of Object.entries(fit.screens)){
      const tr=row('checks',[human(k),Number.isFinite(v.error)?v.error.toExponential(2):'—',v.passed?'Pass':'Fail']);
      tr.cells[2].className=v.passed?'good':'bad';
    }
  }
  function render(){
    try{
      const key=get('model').value,m=models[key],grade=get('grade').value;
      const [train,score]=get('pair').value.split('-');
      const base=models[compare.value];
      const fit=read(m.grades[grade][train]), reference=read(base.grades[grade][train]);
      modelInfo(key,m,fit,reference,base);
      scores(m,grade,train,score,get('chart').value,fit,reference,base);
      work(m,base);
      checks(m,fit);
      plots.forEach(plot=>plot(reference.curves,fit.curves,baseLabel(key),baseLabel(compare.value)));
      get('interactive').hidden=false;
      get('preview').hidden=true;
      get('status').hidden=true;
    }catch(error){fail(error);}
  }
  for(const [key,m] of Object.entries(models)){
    const name=study.a02?baseLabel(key)+' · '+m.kind+' · ±'+m.tangent:key+' · '+study.families[m.design.black]+' · '+m.role;
    get('model').add(new Option(name,key));
    compare.add(new Option(baseLabel(key),key));
  }
  for(const grade of grades)get('grade').add(new Option(label(grade),grade));
  get('compareLabel').hidden=get('compareNote').hidden=!study.a02;
  compare.value=ref;
  get('model').value=study.default;
  get('grade').value=study.grade;
  for(const name of ['model','compare','grade','pair','chart','plot1','plot2'])get(name).onchange=render;
  buttons();
  render();
}catch(error){fail(error);}
})();
</script>
<!--archive-->
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a02", action="store_true")
    for key in ("report", "historical", "explorer", "landmarks", "transitions", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    args = parser.parse_args()
    if args.report and not any((args.historical, args.explorer, args.landmarks, args.a02 and args.transitions)):
        page = html(json.loads(args.report.read_text(encoding="utf-8")), a02=args.a02,
                    transitions=json.loads(args.transitions.read_text(encoding="utf-8")) if args.transitions else None)
    elif args.historical and args.explorer and not any((args.report, args.a02, args.transitions)):
        page = combined(args.historical.read_text(encoding="utf-8"), args.explorer.read_text(encoding="utf-8"),
                        args.landmarks.read_text(encoding="utf-8") if args.landmarks else None)
    else:
        parser.error("Expected --report or both --historical and --explorer")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
