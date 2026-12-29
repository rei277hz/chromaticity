"""Self-contained B05 comparison of the short fits and the spacing experiment."""
from html import escape
import json
from pathlib import Path


_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>B05 · Regional saturation</title>
<style>
:root{color-scheme:dark;--bg:#101417;--panel:#181e23;--line:#333e46;--text:#f1f5f8;--soft:#afbdc8;
--a:#6ce2c7;--b:#ffb270;--grid:#303a43;--field:#10161a}
*{box-sizing:border-box}
body{margin:0 auto;padding:24px clamp(12px,3vw,44px);max-width:1350px;background:var(--bg);color:var(--text);
font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p,figure{margin:0}h1{font-size:clamp(25px,3vw,36px);letter-spacing:-.045em;line-height:1.23}
h2,summary{font-size:18px;font-weight:600;letter-spacing:-.018em}
p,small,label,th{color:var(--soft)}p{max-width:105ch}small,label,figcaption{font-size:12px}
header,nav,.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:18px}header p{margin-top:6px;max-width:60ch}
.kicker{color:var(--a);text-transform:uppercase;font-size:11px;font-weight:650;letter-spacing:.14em}
button,select{font:inherit;color:var(--text);background:#212b32;border:1px solid #44525d;
border-radius:8px;padding:7px 10px;cursor:pointer;max-width:100%}
select{display:block;margin-top:4px;font-size:14px;width:100%}
button:hover,select:hover{border-color:var(--soft)}button:focus-visible,select:focus-visible,input:focus-visible{
outline:2px solid var(--a);outline-offset:2px}
button.pick{text-align:left;display:grid;gap:2px}button.pick strong{font-size:15px;font-weight:550}
.pick small,.ink-a{color:var(--a)}.ink-b,.bound{color:var(--b)}
input{accent-color:var(--a);vertical-align:middle}input[type=range]{flex:auto;min-width:50px;cursor:pointer}
nav{align-items:end;padding:13px 0;border-block:1px solid var(--line)}
nav label{flex:1.4;min-width:min(192px,100%)}nav label.compact{flex:1;min-width:110px}
.legend{padding:12px 0 0;gap:18px}
.legend span:before{content:"";display:inline-block;width:19px;margin-right:7px;vertical-align:middle;
border-top:3px solid}.legend span.ink-b:before{border-top-style:dashed}
section,details{border-radius:14px;border:1px solid var(--line);background:var(--panel);
padding:clamp(12px,1.5vw,20px);margin-top:16px;min-width:0}
summary{cursor:pointer}summary+p,h2+p,figure+p{margin-top:6px}
.plots{display:grid;gap:18px;grid-template-columns:repeat(2,minmax(0,1fr));margin-bottom:8px}
svg{display:block;width:100%;font:12px system-ui,sans-serif;fill:var(--soft);cursor:crosshair}
figcaption{color:var(--soft)}.scroll{overflow:auto;margin-top:10px}
table{width:100%;border-collapse:collapse;text-align:right;font-size:13px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:560}th:first-child,td:first-child{text-align:left}
tbody tr:last-child td{border-bottom:0}tbody tr:hover,tr.selected{background:#243139}
td button{padding:3px 8px;font-size:12px}#ranking td:nth-child(3){font-weight:650}
#screen th{position:sticky;top:0;background:var(--panel)}.tall{max-height:550px}
#screen tr.new td{border-top:2px solid #596b77}
#failure{color:#ffb29c}.probe{border-block:1px solid var(--line);padding:10px 0}
output{font-size:13px}output span{white-space:nowrap;display:inline-block;margin:0 7px}
[hidden]{display:none!important}
@media(max-width:730px){.plots{grid-template-columns:minmax(0,1fr)}
nav{gap:8px}nav label{min-width:min(170px,100%)}.legend{gap:9px}.probe output{width:100%}
section{margin-top:12px}header .row{gap:6px}}
</style></head><body>
<header><div><div class="kicker">B05 &nbsp; / &nbsp; T12 &nbsp; / &nbsp; Short continuous fits</div>
<h1>Regional saturation</h1>
<p>R2 fades both adjustments to zero at one height. R7 lets the shadow fade end before
the highlights begin, leaving a neutral band.</p></div><div class="row">
"""

_EXPLORER = """
</div></header>
<p id="failure" role="alert" hidden></p>
<main id="workbench" hidden>
<nav aria-label="Compare contours">
<label class="ink-a">Model<select id="model"></select></label>
<label class="ink-b">Compare with<select id="compare"></select></label>
<label>Grade<select id="grade"></select></label>
<label class="compact">Weights<select id="weights"><option value="photo">Photo</option>
<option value="uniform">Uniform</option></select></label>
<label>Controls<select id="mode"><option value="fitted">Fitted</option>
<option value="standard">Standard · +0.9 / +0.9</option>
<option value="opposed">Standard · +0.9 / −0.9</option></select></label>
<label class="compact">Guide<select id="guide"><option value="0">25%</option>
<option value="1" selected>50%</option><option value="2">75%</option></select></label>
</nav>
<div class="row legend"><span id="first" class="ink-a"></span><span id="second" class="ink-b"></span>
<label id="neutralLabel"><input type="checkbox" id="neutral"> Zero R0 Midtone Saturation in comparison</label>
<button id="isolate">Compare R0 with its middle set to zero</button></div>
<section>
<div class="plots">
<figure><h2>Appearance Distribution</h2>
<svg id="appearance" role="img" aria-label="Saturation by plotted lightness"></svg>
<figcaption>Lightness rises vertically. Faint lines show the other guides before compression.
Horizontal marks show the first model’s saturation landmarks. Shading marks its neutral band.</figcaption></figure>
<figure><h2>Signed curvature</h2>
<svg id="curvature" role="img" aria-label="Geometric curvature by plotted lightness"></svg>
<figcaption>Wider excursions mean tighter bends. Dots locate each curve’s sharpest turn on the selected guide.
Each model uses its own fitted peak lightness.</figcaption></figure>
</div>
<div class="row probe"><label for="height">Inspect lightness</label>
<input type="range" id="height" min="0" max="1" step="0.0001" value=".5">
<output for="height" id="readout"></output></div>
<div id="metrics" class="scroll"></div>
<p id="note"></p>
</section>
<details><summary>Continuous landmarks and neutral nits</summary>
<p>Full precision for the selected pair. Saturation heights use the normalized plot axis.</p>
<div class="scroll" id="landmarks"></div></details>
<details><summary>Matched scores and checks for the selected grade</summary>
<p>Training, holdout and validation show saved modCAM16 UCS ΔE². The four counts track inflections
inside successive Tone intervals from black through highlights. A curvature sign change across a
flat interval appears separately as a span.</p>
<div id="grades" class="scroll"></div></details>
</main>
"""


def _button(code):
    text = escape(code)
    return f'<button data-model="{text}">{text}</button>'


def _picks(data):
    for key, name in (("best", "Lowest holdout error"), ("smoothest", "Smoother choice")):
        code = data[key]
        if code:
            delta = data["models"][code]["scores"]["holdout"]["joint_change_pct"]
            yield (f'<button class="pick" data-model="{escape(code)}"><small>{name}</small>'
                   f'<strong>{escape(code)}</strong>{delta:+.3f}% vs A02</button>')


def _value(value):
    return "—" if value is None else f"{value:.3f}"


def _ranking(data):
    rows = []
    for code in data["ranking"]:
        model = data["models"][code]
        caption = escape(code) if code == data["reference"] else _button(code)
        status = "Reference" if code in data["references"] else "Pass" if model["eligible"] else "Excluded"
        shape = model.get("shape") or {}
        std = model.get("standardized") or {}
        row = [caption, status]
        row.extend(f'{model["scores"][part]["joint_change_pct"]:+.3f}%' for part in ("holdout", "validation"))
        row.extend([_value(shape.get("max_curvature")), _value(std.get("max_curvature")),
                    _value(shape.get("max_second_derivative")), f'{model["passed_fits"]} / 18'])
        rows.append("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>")
    return """
<section><h2>Matched fits</h2>
<p>Lower is better. Each percentage averages 18 paired ΔE² changes against A02-1000. Holdout ranks
passing finalists. The independent 512 chart measures validation. Two starts per fit had up to 60 steps
each plus exact reset.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Role</th><th>Holdout</th><th>Validation</th>
<th>Fitted peak |κ|</th><th>Standard peak |κ|</th><th>Fitted peak |x″|</th><th>Checks</th></tr></thead>
<tbody id="ranking">""" + "".join(rows) + """</tbody></table></div>
<p>Peaks cover all three guides. Fitted peaks span all grades and weightings.
Standard peaks use neutral global adjustments, zero middle and both regional controls at +0.9.</p></section>"""


def _screen(data):
    screen = data["selection"]["screen"]
    rows = []
    halves = ("Shadow 1", "Shadow 2", "High 1", "High 2")
    maxima = max(r[k]["max_curvature"] for r in screen for k in ("fitted", "standardized"))
    bases = {(d["response"], d["geometry"]): r["ratio"] for r in screen
             for d in [r["design"]] if not d["targeted"] and d["spacing"] == 1}

    def key(row):
        d = row["design"]
        return d["response"], d["targeted"], d["geometry"], d["spacing"]

    def bar(peak):
        pct = 100. * peak / maxima if maxima else 0.
        return (f'<td style="background:linear-gradient(to right,#26524a {pct:.2f}%,transparent {pct:.2f}%)">'
                f'{peak:.2f}</td>')

    for item in sorted(screen, key=key):
        d = item["design"]
        code, ratio = item["code"], item["ratio"]
        peaks = [half["max_curvature"] for half in item["fitted"]["halves"]]
        sharpest = halves[peaks.index(max(peaks))] if max(peaks) else "—"
        ramp = {0: "Smoothstep", 8: "Quintic", 9: "Broad"}[d["geometry"]]
        delta = 100. * (ratio / bases[d["response"], d["geometry"]] - 1.)
        levels = d["saturation"]
        widths = [100. * (hi - lo) for lo, hi in zip(levels, levels[1:])]
        band = f"{widths.pop(2):.3f}%" if len(levels) == 6 else "—"
        cells = []
        for i, gap in enumerate(widths):
            minimum = d["spacing"] if not d["targeted"] or i == 1 else 1
            attr = ' class="bound"' if gap <= minimum + .0001 else ""
            cells.append(f'<td{attr} title="Fitted peak |κ| · {peaks[i]:.3f}">{gap:.3f}%</td>')
        kind = "Lower only" if d["targeted"] else ramp
        label = escape(code) + (" *" if code in data["models"] else "")
        group = ' class="new"' if d["spacing"] == (2 if d["targeted"] else 1) else ""
        rows.append(f'<tr{group}><td>{label}</td><td>{kind}</td><td>{d["spacing"]}%</td>'
                    f'<td>{ratio:.6f}</td><td>{delta:+.3f}%</td>'
                    f'{bar(item["fitted"]["max_curvature"])}{bar(item["standardized"]["max_curvature"])}'
                    f'<td>{sharpest}</td>{"".join(cells[:2])}<td>{band}</td>{"".join(cells[2:])}</tr>')
    return f"""
<section><h2>Spacing experiment · {len(rows)} screens</h2>
<p>Each row uses up to 30 steps on 1,024 samples per distribution, then a full training rescore.
Δ compares the ratio with the 1% run of the same model and ramp. Bars show peak curvature on a common
scale. An asterisk marks each design selected for further fitting.</p>
<p>Hover over a ramp width to see its fitted peak. <span class="bound">Amber</span> marks an active lower bound.
“Lower only” varies the second half of the shadow smoothstep and holds the other minima at 1%.
The neutral band may close completely.</p>
<div class="scroll tall"><table><thead><tr><th>Screen</th><th>Ramp</th><th>Min</th><th>Train ratio</th>
<th>Δ vs 1%</th><th>Fitted |κ|</th><th>Standard |κ|</th><th>Sharpest fit</th>
<th>Shadow 1</th><th>Shadow 2</th><th>Band</th>
<th>High 1</th><th>High 2</th></tr></thead><tbody id="screen">{''.join(rows)}</tbody></table></div></section>"""


def _preview(data):
    models = {k: {field: row[field] for field in ("design", "landmarks", "eligible")}
              for k, row in data["models"].items() if k != data["reference"]}
    targets = {}
    for name, target in data["targets"].items():
        orders = targets[name] = {}
        for code, fits in target["orders"].items():
            pairs = orders[code] = {}
            for weight, fit in fits.items():
                row = pairs[weight] = dict(passed=fit["passed"],
                                           errors=[fit[k][weight]["loss"] for k in ("fit", "holdout", "validation")])
                if code in models:
                    row.update(guides=fit["curves"]["guides"], neutral_guides=fit.get("neutral_guides"),
                               neutral_holdout=fit.get("neutral_holdout"),
                               inflections=fit["profile"]["tone_inflections"],
                               span=fit["profile"].get("inflection_span"))
    return dict(models=models, targets=targets,
                **{k: data[k] for k in ("best", "ranking", "reference", "references")})


def render(report, findings=""):
    script = Path(__file__).with_name("b05_browser.js").read_text(encoding="utf-8")
    payload = json.dumps(_preview(report), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    summary = f'<section><h2>Short-fit findings</h2><p>{escape(findings)}</p></section>' if findings else ""
    return (_HEAD + "".join(_picks(report)) + _EXPLORER + summary + _ranking(report) + _screen(report)
            + '<script type="application/json" id="study">' + payload
            + '</script><script>' + script + '</script></body></html>')
