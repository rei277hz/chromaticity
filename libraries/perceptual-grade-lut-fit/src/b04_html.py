"""Offline B04 exploratory comparisons and editable controls."""
from html import escape
from pathlib import Path

from . import b02_html, b03_html, b04_model


_GUIDES = """
<div class="duo">
<section><h3>Center guide curvature</h3>
<p class="note">Each lobe shows one direction of bending. Dashed lines mark saturation landmarks.
Taller peaks mean tighter turns. This plot follows your edits.</p>
<svg id="curvature" role="img" aria-label="Signed geometric curvature of the editable center guide"></svg>
<p id="geometry" class="note"></p></section>
<section><h3>Regional saturation response</h3>
<p class="note">The curve shows how far a regional slider moves colors at its own anchor.
Dots mark the three guides after global adjustments. The dashed line shows the original T9+C8 response.</p>
<svg id="response" role="img" aria-label="Saturation change in percentage points per slider unit"></svg>
<p id="law" class="note"></p></section>
</div>
"""


def _standings(data):
    rows = []
    for code in data["ranking"]:
        model = data["models"][code]
        label = escape(code)
        if code in data["references"]:
            status = "Reference"
        elif code in data["guards"]:
            status = "Hue guard"
        else:
            label = b03_html._button(code)
            status = "Pass" if model["eligible"] else "Excluded"
        peak = model["shape"]["max_curvature"] if model["shape"] is not None else None
        row = [label, status, model["panel_count"]]
        row.extend(f'{model["scores"][part]["joint_change_pct"]:+.3f}%'
                   for part in ("fit", "holdout", "validation"))
        row.extend([f'{model["vs_t9"]["holdout"]["joint_change_pct"]:+.3f}%',
                    f"{peak:.3f}" if peak is not None else "—", f'{model["passed_fits"]} / 18'])
        rows.append("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>")
    starts, steps = data["budget"]
    return f"""
<section><h2>Matched fits</h2>
<p>Each grade and weighting gets {starts} starts of up to {steps} steps plus a reset.
Changes show the mean relative difference in modCAM16 UCS ΔE² across 18 fits.
Negative values mean less error. Holdout against A02 ranks the passing finalists.
Control counts include the global saturation controls.
Peak curvature covers all three saved guides across all grades.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Status</th><th>Controls</th>
<th>Training vs A02</th><th>Holdout vs A02</th><th>Validation vs A02</th>
<th>Holdout vs T9+C8</th><th>Peak curvature</th><th>Checks</th>
</tr></thead><tbody id="ranking">{''.join(rows)}</tbody></table></div></section>"""


def _matrices(screen):
    """Keep each row's baseline visible so that small geometry effects remain legible."""
    values = {r["code"]: r["ratio"] for r in screen}
    families = {3: "Harmonic", 9: "Weighted", 11: "Blended", 12: "Geometric White",
                13: "Integrated weighted", 14: "Integrated harmonic"}
    geometries = ("1%", "2%", "5%", "8%", "10%", "Fixed ends", "Centered", "Both", "Quintic", "Broad")
    responses = ("Original", "No global", "No middle", "±0.97", "Muted", "Vivid", "Fitted")

    def matrix(label, columns, rows):
        head = "".join(f"<th>{c}</th>" for c in columns)
        output = []
        for name, codes in rows:
            base = values[codes[0]]
            cells = []
            for code in codes:
                change = 100. * (values[code] / base - 1.)
                rgb = "112,225,200" if change < 0. else "255,189,112"
                opacity = min(.38, abs(change) ** .5 * .26)
                cells.append(f'<td title="{code} · {values[code]:.8f}" '
                             f'style="background:rgba({rgb},{opacity:.3f})">{change:+.3f}%</td>')
            output.append(f'<tr><th scope="row">{name}</th>{"".join(cells)}</tr>')
        return (f'<div class="scroll"><table><thead><tr><th>{label}</th>{head}</tr></thead>'
                f'<tbody>{"".join(output)}</tbody></table></div>')

    grid = [(f"T{t} · {name}", [b04_model.code(t, g, 0) for g in range(10)]) for t, name in families.items()]
    variants = [(f"T{t} · G{g}", [b04_model.code(t, g, r) for r in range(7)])
                for t in families for g in range(10) if b04_model.code(t, g, 1) in values]
    return ("""<p>Each row compares full training ratios with its first column.
Green means lower error and amber means higher error. Hover over a cell for its exact model and ratio.</p>"""
            + matrix("Geometry vs G0", geometries, grid)
            + matrix("Response vs R0", responses, variants))


def _screen(selection):
    refined = {r["code"]: r["ratio"] for r in selection["placements"]}
    rows = []
    for item in sorted(selection["screen"], key=lambda r: (r["ratio"], r["code"])):
        code = item["code"]
        ratio = f"{refined[code]:.6f}" if code in refined else "—"
        rows.append(f'<tr><td>{escape(code)}</td><td>{item["ratio"]:.6f}</td><td>{ratio}</td></tr>')
    return f"""
<details><summary>Training screen · {len(rows)} designs</summary>
{_matrices(selection["screen"])}
<p>Lower ratios indicate a closer training fit. Only the {len(refined)} refined finalists received
matched per-grade fits and holdout checks.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Screen ratio</th><th>Refined ratio</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></div></details>"""


def html(data):
    preview = b03_html._preview(data)
    preview["compare"] = data["references"][1]
    preview["candidates"] = [c for c in data["ranking"] if c not in data["references"] and c not in data["guards"]]
    for code in preview["candidates"]:
        row = preview["models"][code]
        design = b04_model.Design.read(row["design"])
        row.update(panel_count=data["models"][code]["panel_count"], gap=design.gap, region_limit=design.limit)
    head = b02_html._HEAD.replace("B02 · Tone and color", "B04 · Tone and saturation")
    picks = b03_html._picks(data, (("best", "Lowest error"), ("simpler", "Fewest controls"),
                                   ("smoothest", "Lowest peak curvature"), ("robust", "Most robust")))
    script = Path(__file__).with_name("b04_browser.js").read_text(encoding="utf-8")
    return (head + '<header><div><span class="badge">B04 · Short exploratory fits</span>'
            '<h1>Tone and saturation</h1>'
            '<p>Compare the finalists with T9+C8 and A02-1000. Holdout figures are changes against A02.</p>'
            '</div>' + picks + '</header>' + b03_html._PLOTS + _GUIDES + b03_html._TABLES
            + _standings(data) + _screen(data["selection"]) + b03_html._workbench(preview, script))
