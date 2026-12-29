"""Self-contained B02 study with editable curves and immutable fitted scores."""
from html import escape
import json
from pathlib import Path


_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>B02 · Tone and color</title>
<style>
:root{color-scheme:dark;--bg:#101316;--panel:#191e23;--field:#11161b;--stroke:#323c46;
--muted:#a9b7c4;--live:#70e1c8;--a02:#afacff;--b01:#ffbd70;--ghost:#ec8bb2;--ink:#eff3f7}
*{box-sizing:border-box}
body{margin:0 auto;padding:24px clamp(12px,2.7vw,42px);max-width:1550px;color:var(--ink);background:var(--bg);
font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(24px,3vw,34px);line-height:1.15;letter-spacing:-.04em}
h2,summary{font-size:18px;font-weight:600;letter-spacing:-.018em}h3,figcaption{font-size:15px;font-weight:570}
p,small,.note{color:var(--muted)}small,.note{font-size:12px;line-height:1.45}
header,.row,nav,.legend,.actions{display:flex;flex-wrap:wrap;align-items:center;gap:9px}
header,.row{justify-content:space-between}header{margin-bottom:16px}header p{max-width:68ch;margin-top:5px}
section,details{padding:16px;background:var(--panel);border:1px solid var(--stroke);border-radius:13px;min-width:0}
section,details,.duo,.trio{margin:14px 0}
.duo,.trio,.box,.readout{display:grid;gap:14px}.duo{grid-template-columns:repeat(2,minmax(0,1fr))}
.trio,.readout{grid-template-columns:repeat(3,minmax(0,1fr))}.duo>section,.trio>section{margin:0}
.box{grid-template-columns:minmax(0,1fr) minmax(172px,29%);margin:13px 0 8px;align-items:start}
.box figure{border-radius:8px;background:var(--field)}
button,select{min-height:34px;font:inherit;color:inherit;background:#242b33;border:1px solid #43505c;
padding:6px 10px;border-radius:7px;cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:#8a9ba8}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--live);outline-offset:2px}
button:disabled{opacity:.45;cursor:default}summary{cursor:pointer}summary+p,summary+div{margin-top:10px}
label{min-width:0}select{width:100%;display:block;margin-top:4px}
.row select{width:auto;margin:0;padding:4px 6px;font-size:13px}
nav{padding:12px 0;align-items:flex-end;border-block:1px solid var(--stroke)}
nav label{flex:1;font-size:12px;color:var(--muted);min-width:118px}nav label:first-child{flex:2;min-width:min(315px,100%)}
nav label:nth-child(2){flex:1.4;min-width:min(212px,100%)}nav select{font-size:14px;color:var(--ink)}
.legend{margin-top:14px;gap:18px;font-size:13px}.legend label{display:flex;align-items:center;gap:5px}
.legend span:before{content:"";display:inline-block;width:15px;height:3px;background:currentColor;
vertical-align:middle;margin-right:6px}
input{accent-color:var(--live);margin:0}input[type=range]{cursor:pointer;width:100%;min-width:0;display:block;height:20px}
.badge{display:inline-block;color:var(--live);text-transform:uppercase;letter-spacing:.105em;font:600 11px/1.5 system-ui}
#state{font-weight:550;color:var(--live);margin-left:auto}
#state.edited{color:var(--b01)}
.controls{font-size:12px}.control{display:block;margin-bottom:6px;padding:5px;border-radius:6px;border:1px solid transparent}
.control:focus-within,.control.active,.control.targeted{background:#20332f;border-color:#37655b}
.control.targeted{border-color:var(--live)}#guideHint{color:var(--live);margin-bottom:4px}
.control output{color:var(--live);font-weight:570}.control button{font-size:11px;line-height:1.2;color:var(--muted);
background:none;min-height:20px;padding:0 5px;border:0}.control div:first-child{display:flex;justify-content:space-between;align-items:center}
.controls>p{padding:4px 5px}
svg{display:block;width:100%;font:13px system-ui;fill:var(--muted);overflow:visible}
svg [data-handle]{touch-action:none;cursor:ns-resize;outline:none}
svg [data-axis=x]{cursor:ew-resize}svg [data-handle]:hover,svg [data-handle]:focus{filter:drop-shadow(0 0 4px var(--live))}
svg .handle{stroke-width:2;stroke:var(--bg)}
.scroll{max-width:100%;overflow:auto;margin-top:10px}table{width:100%;border-collapse:collapse;text-align:right;font-size:13px}
td,th{padding:7px 10px;white-space:nowrap;border-bottom:1px solid var(--stroke)}
th{text-align:right;color:var(--muted);font-weight:550}td:first-child,th:first-child{text-align:left}
tr:hover,tr.selected{background:#253139}td button{font-size:12px;min-height:25px;padding:3px 8px}
#failure{padding:12px;border:1px solid #aa695e;color:#ffb1a5;border-radius:8px}
#excluded{margin:12px 0;color:#ffd092}
.probes{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin-top:10px}
.probes label{font-size:13px;display:block}.probes output{color:var(--live);float:right}
.readout>div{background:var(--field);border:1px solid transparent;border-radius:8px;padding:12px}
.readout>div.chosen{border-color:var(--live)}.readout{margin-top:10px}.readout b{display:block;font-size:16px}
[hidden]{display:none!important}
@media(max-width:1180px){.box{grid-template-columns:1fr}.controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:2px}
.controls p{grid-column:1/-1}.control{margin:0}}
@media(max-width:800px){.duo,.trio{grid-template-columns:minmax(0,1fr)}.legend{gap:10px}
section,details{padding:11px}.readout,.probes{grid-template-columns:minmax(0,1fr);gap:6px}
nav .actions{width:100%}#state{margin-left:0}.row{gap:5px}.trio svg{max-height:215px}}
</style></head><body>"""

_WORKBENCH = """
<p role="alert" id="failure" hidden></p>
<main id="workbench" hidden>
<nav aria-label="Select a frozen fit">
<label>Candidate<select id="model"></select></label>
<label>Grade<select id="grade"></select></label>
<label>Weights<select id="weights"><option value="photo">Photo</option><option value="uniform">Uniform</option></select></label>
<div class="actions"><button id="neutral">Neutral controls</button><button id="restore">Restore fit</button></div>
</nav>
<div class="legend">
<span style="color:var(--live)">Editable</span>
<label><input type="checkbox" id="showA" checked><span style="color:var(--a02)">A02</span></label>
<label><input type="checkbox" id="showB" checked><span style="color:var(--b01)">B01</span></label>
<label><input type="checkbox" id="isolate"><span style="color:var(--ghost)">Reset one control</span></label>
<select id="control" aria-label="Control to isolate" style="width:auto;max-width:100%;margin:0"></select>
<strong role="status" id="state"></strong>
</div>
<p id="excluded" hidden></p>
<div class="duo">
<section>
<div class="row"><h2>Tone curve</h2>
<select id="zoom" aria-label="Tone plot range"><option value="auto">Fit view</option><option value="full">Full range</option>
<option value="100">Through White</option><option value="35">Shadows</option></select></div>
<p id="toneNote"></p>
<div class="box">
<figure><svg id="tone" role="group" aria-label="Output versus input H–K brightness"></svg></figure>
<div class="controls" id="toneControls"></div></div>
<p class="note">Drag circles horizontally to change input levels. Drag diamonds vertically for local slope
and squares for segment bend. Inputs are in nits. Plot axes use H–K brightness.</p>
</section>
<section>
<div class="row"><h2>Appearance Distribution</h2>
<select id="order" aria-label="Color stage"><option value="early">After Tone</option>
<option value="late">After Saturation</option><option value="none">Off</option></select></div>
<p id="colorNote"></p>
<div class="box">
<figure><svg id="appearance" role="group" aria-label="Saturation guides by plotted lightness"></svg></figure>
<div class="controls" id="colorControls"></div></div>
<p class="note" id="guideHint"></p>
<p class="note">The editable guides start at 25%, 50% and 75% before Saturation Contrast and Saturation.
The references show their center guide. Each model uses its own peak. The guides isolate color before compression.</p>
</section>
</div>
<div class="trio">
<section><h3>Tone slope</h3><p class="note">Output change per input unit · log₂ scale</p>
<svg id="slope" role="img" aria-label="Log slope versus input brightness"></svg></section>
<section><h3>Local contrast</h3><p class="note">Relative output change per relative input change</p>
<svg id="elasticity" role="img" aria-label="Elasticity versus input brightness"></svg></section>
<section><h3>Color response</h3><p class="note">Center guide shift in percentage points</p>
<svg id="response" role="img" aria-label="Center guide movement versus plotted lightness"></svg></section>
</div>
<section>
<div class="row"><h2>One color through both orders</h2><span class="badge">Before Chroma Compression</span></div>
<p>The isolated guides are the same in either order. A real sample also passes through Black Level and
Toning. Compare the same input to Tone, with every other setting held fixed.</p>
<div class="probes">
<label>Input brightness <output id="hLabel"></output><input type="range" id="h" min="1" max="200" step=".5" value="45"></label>
<label>Input saturation <output id="qLabel"></output><input type="range" id="q" min="0" max=".99" step=".01" value=".5"></label>
<label>Hue <output id="hueLabel"></output><input type="range" id="hue" min="0" max="360" step="1" value="30"></label>
</div>
<div id="probe" class="readout"></div>
</section>
<section><h2>Fitted comparison</h2>
<p id="fitNote"></p><div id="comparison" class="scroll"></div></section>
<details><summary>Continuous landmarks</summary>
<p>The figures retain full precision. EV is relative to 203 nits. The Black Level cap follows from the fade endpoint.</p>
<div id="positions" class="scroll"></div></details>
<details><summary>Per-grade errors and control limits</summary>
<p>Mean modCAM16 UCS ΔE² for each frozen fit. Changes use the matching A02 grade and weights.</p>
<div id="grades" class="scroll"></div></details>
<details><summary>Control behavior in the fitted candidate</summary>
<p>Each row measures one control near its fitted value. Higher direction and consistency scores mean
edits follow the intended direction and the local prediction. Lower leakage and overlap mean the effect
stays in its intended region and is harder to reproduce with other controls within its panel.
The last column measures the largest guide movement in percentage points at fixed lightness
when a Tone control moves by up to a quarter stop. It has no effect on the ranking.</p>
<div id="behavior" class="scroll"></div></details>
<details><summary>Numerical checks for this fit</summary>
<p>Each B02 guide should trace a monotone quadratic between neighboring anchors and join with a continuous
tangent. The same measurements on A02 and B01 are for comparison only.</p>
<div id="profiles" class="scroll"></div><div id="checks" class="scroll"></div></details>
<details><summary>Initial search across all designs</summary>
<p>Each cell shows the change in training error from the archived A02-1000 fits after optimizing the continuous
landmarks. A star marks a design selected for fresh fits. Empty cells would exceed the eight-control budget.
These early scores use different starts and denominators from the comparison above.</p>
<div id="placements" class="scroll"></div></details>
</main>
"""


def _standings(data):
    """Provide the full table even if scripts are disabled."""
    models = data["models"]
    body = []
    for code in dict.fromkeys([*data["ranking"], *models]):
        item = models[code]
        scores = item["scores"]
        label = escape(code)
        if "family" in item["design"]:
            label = f'<button data-model="{escape(code, quote=True)}">{label}</button>'
        rows = [label, escape(item["tone"]), escape(item["color"]), escape(item["order"]),
                item["control_count"], f'{item["quality"]:.3f}']
        rows.extend(f'{scores[part]["joint_change_pct"]:+.3f}%' for part in ("fit", "holdout", "validation"))
        rows += [f'{scores["validation"]["worst_diagonal_grade_pct"]:+.3f}%', f'{item["passed_fits"]} / 18']
        body.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in rows) + "</tr>")
    return """
<section><h2>All fitted models</h2>
<p>Each layout used the same eight starts of up to 250 steps. Errors show mean changes in modCAM16 UCS ΔE²
against A02-1000 over the 18 matched fits. The last percentage reports the largest single increase.
The recommendation favors predictable controls among passing models within 5% of the lowest holdout error.
Validation had no role in selection. Choose a candidate to load it above.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Tone</th><th>Color</th><th>Stage</th>
<th>Controls</th><th>Predictability ↑</th><th>Training</th><th>Holdout</th><th>Validation</th>
<th>Worst validation</th><th>Checks</th>
</tr></thead><tbody id="ranking">""" + "".join(body) + "</tbody></table></div></section>"


def _preview(data):
    """Keep the large search histories in report.json, outside the browser."""
    names = ("fit", "holdout", "validation", "curves", "settings", "hits", "screens", "passed", "diagnostics",
             "profile")
    targets = {}
    for name, target in data["targets"].items():
        orders = {}
        for code, fits in target["orders"].items():
            orders[code] = {w: {k: row[k] for k in names} for w, row in fits.items()}
        targets[name] = dict(orders=orders)
    placements = {row["code"]: row["ratio"] for row in data["selection"]["placements"]}
    return dict(targets=targets, placements=placements, **{k: data[k] for k in ("ranking", "recommendation", "models")})


def html(data):
    intro = (f'Control pick · {escape(data["recommendation"])}. '
             f'Lowest passing B02 holdout error · {escape(data["best"])}.' if data["recommendation"] else
             "No candidate met every recommendation criterion.")
    script = Path(__file__).with_name("b02_browser.js").read_text(encoding="utf-8")
    payload = json.dumps(_preview(data), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (_HEAD + '<header><div><span class="badge">B02 · Continuous study</span><h1>Tone and color</h1>'
            '<p>Explore one candidate against the frozen A02 and B01 fits. ' + intro + '</p></div></header>'
            + _WORKBENCH + _standings(data) + '<script type="application/json" id="study">' + payload
            + '</script><script>' + script + '</script></body></html>')
