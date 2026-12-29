"""Offline controls for the independent Tone and saturation study."""
from html import escape
import json
from pathlib import Path

from . import b02_html


_PLOTS = """
<p role="alert" id="failure" hidden></p>
<main id="workbench" hidden>
<nav aria-label="Select fitted settings">
<label>Candidate<select id="model"></select></label>
<label>Grade<select id="grade"></select></label>
<label>Weights<select id="weights"><option value="photo">Photo</option><option value="uniform">Uniform</option></select></label>
<div class="actions"><button id="neutral">Neutral controls</button><button id="restore">Restore fit</button></div>
</nav>
<div class="legend">
<span style="color:var(--live)">Editable</span>
<label><input type="checkbox" id="baseline" checked><span style="color:var(--a02)">A02-1000</span></label>
<label><input type="checkbox" id="overlay" checked><span style="color:var(--b01)">Compare</span></label>
<select id="compare" aria-label="Frozen comparison" style="width:auto;margin:0"></select>
<strong role="status" id="state"></strong>
</div>
<p id="excluded" hidden></p>
<div class="duo">
<section>
<div class="row"><h2>Tone curve</h2>
<select id="zoom" aria-label="Tone plot range"><option value="auto">Fit view</option>
<option value="100">Through White</option><option value="35">Shadows</option>
<option value="full">Full range</option></select></div>
<p id="toneNote"></p>
<div class="box">
<figure><svg id="tone" role="group" aria-label="Output versus input H–K brightness"></svg></figure>
<div class="controls" id="toneControls"></div>
</div>
<p class="note">Drag a circle horizontally to change its input. Inputs use nits. The axes show H–K brightness.
Contrast and tangent controls use stops.</p>
</section>
<section>
<div class="row"><h2>Appearance Distribution</h2>
<label><input id="toneTicks" type="checkbox" checked> Tone anchors</label></div>
<p id="colorNote"></p>
<div class="box">
<figure><svg id="appearance" role="group" aria-label="Saturation guides by plotted lightness"></svg></figure>
<div class="controls" id="colorControls"></div>
</div>
<p id="guideHint" class="note"></p>
<p class="note">The guides start at 25%, 50% and 75% saturation. They isolate the band controls and global
saturation adjustments before compression. Overlays show the center guide. Each model uses its own peak.</p>
</section>
</div>
<div class="duo">
<section><h3>Tone slope</h3><p class="note">Output change per input unit on a log₂ scale</p>
<svg id="slope" role="img" aria-label="Log slope versus input brightness"></svg></section>
<section><h3>Center guide displacement</h3><p class="note">Change from global saturation alone in percentage points</p>
<svg id="shift" role="img" aria-label="Center guide movement versus plotted lightness"></svg></section>
</div>
"""

_TABLES = """
<section><h2>Independent saturation landmarks</h2>
<p>Dashed lines on the plot mark these five fixed heights. The circles at the right edge mark the Tone anchors.
The saturation effect stays constant below the first and above the last landmark.
<span id="gapNote">Each gap must span at least 1% of the plot height.</span></p>
<div id="bands" class="scroll"></div></section>
<section><h2>Selected grade</h2>
<p>Scores and checks use the saved fits. Edits update only the plots and working controls.</p>
<div id="comparison" class="scroll"></div></section>
<details><summary>Full precision landmarks</summary>
<p>Native coordinates with neutral equivalents where available. EV is relative to 203 nits.</p>
<div id="positions" class="scroll"></div></details>
<details><summary>Shape and inverse checks</summary>
<p>Each segment between neighboring saturation landmarks must have a single curvature sign.
The four inflection counts span Black to Shadows, Shadows to Midtones, Midtones to White and White to Highlights.</p>
<div id="profiles" class="scroll"></div><div id="checks" class="scroll"></div></details>
<details><summary>Fitted controls</summary>
<p>These values include the rest of the Grade. Only the parameters shown above affect the isolated plots.</p>
<div id="settings" class="scroll"></div></details>
<details><summary>Every grade for this candidate</summary>
<p>Changes use the matching A02 grade and weighting. A negative change means less error.</p>
<div id="grades" class="scroll"></div></details>
</main>
"""


def _button(code):
    return f'<button data-model="{escape(code, quote=True)}">{escape(code)}</button>'


def _standings(data):
    rows = []
    for code in data["ranking"]:
        item = data["models"][code]
        scores = item["scores"]
        if "saturation" in item["design"]:
            status = "Pass" if item["eligible"] else "Excluded"
            label = _button(code)
        else:
            status = "Reference"
            label = escape(code)
        cells = [label, status, item["control_count"], f'{item["quality"]:.3f}']
        cells.extend(f'{scores[k]["joint_change_pct"]:+.3f}%' for k in ("fit", "holdout", "validation"))
        cells.extend([f'{scores["validation"]["worst_diagonal_grade_pct"]:+.3f}%', f'{item["passed_fits"]} / 18'])
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return """
<section><h2>Matched fits</h2>
<p>Four starts of up to 150 steps and an exact reset per grade and weighting. Each column shows the mean
change in modCAM16 UCS ΔE² over 18 matched fits against A02-1000. Worst validation shows the largest
single change. The lowest passing holdout error wins. Validation does not affect the ranking.
Choose a candidate to load its controls.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Status</th><th>Controls</th><th>Predictability ↑</th>
<th>Training</th><th>Holdout</th><th>Validation</th><th>Worst validation</th><th>Checks</th>
</tr></thead><tbody id="ranking">""" + "".join(rows) + "</tbody></table></div></section>"


def _preview(data):
    # Keep the full start histories and multidimensional diagnostics in the JSON report.
    names = ("design", "landmarks", "eligible", "control_count")
    models = {code: {k: m[k] for k in names} for code, m in data["models"].items()}
    targets = {}
    for name, target in data["targets"].items():
        orders = {}
        for code, fits in target["orders"].items():
            pair = {}
            for w, fit in fits.items():
                row = {k: fit[k] for k in ("curves", "settings", "profile", "screens", "hits", "passed")}
                row["errors"] = [fit[part][w]["loss"] for part in ("fit", "holdout", "validation")]
                pair[w] = row
            orders[code] = pair
        targets[name] = orders
    return dict(models=models, targets=targets, **{k: data[k] for k in ("ranking", "reference", "best", "simpler")})


def _picks(data, choices):
    picks = []
    for key, title in choices:
        code = data[key]
        if code:
            holdout = data["models"][code]["scores"]["holdout"]["joint_change_pct"]
            title += f" · {holdout:+.3f}% holdout"
            value = _button(code)
        else:
            value = "No passing candidate"
        picks.append(f'<div><div class="note">{title}</div>{value}</div>')
    return '<div class="actions">' + "".join(picks) + '</div>'


def _workbench(preview, startup="init()"):
    script = Path(__file__).with_name("b03_browser.js").read_text(encoding="utf-8")
    payload = json.dumps(preview, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return ('<script type="application/json" id="study">' + payload
            + '</script><script>' + script + '\n' + startup + '</script></body></html>')


def html(data):
    head = b02_html._HEAD.replace("B02 · Tone and color", "B03 · Independent saturation landmarks")
    picks = _picks(data, (("best", "Overall"), ("simpler", "Up to eight controls")))
    return (head + '<header><div><span class="badge">B03 · Exploratory fits</span>'
            '<h1>Independent saturation landmarks</h1>'
            '<p>Compare quadratic and curvature-continuous ramps across six Tone families.</p></div>'
            + picks + '</header>' + _PLOTS + _TABLES + _standings(data) + _workbench(_preview(data)))
