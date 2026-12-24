"""Offline comparison of exact Tone and integrated Tone with lookup tables."""
import argparse
import json
from pathlib import Path

from . import balance_snapshot


def _payload(data):
    # Leave source identifiers, failed pixel probes and optimizer state in the
    # local JSON. Only plotted samples are rounded, never the selection data.
    parts = ["holdout", "fit"]
    if data["refined"]:
        parts.append("validation")
    objectives = ("photo", "uniform")
    axis = None
    lookup_metrics = ("max_delta_e", "mean_delta_e", "validation_max_delta_e", "validation_mean_delta_e")

    def fit(record, historical=False):
        nonlocal axis
        metrics = ("loss", "mean_delta_e", "p95_delta_e")
        result = {part: {w: [record[part][w][k] for k in metrics] for w in objectives} for part in parts}
        if historical:
            return result
        screens = record["screens"]
        hue = screens["hue"] if "hue" in screens else screens["hue_density"]
        result.update(settings=record["settings"], regions=record.get("validation_regions", {}),
                      jumps=list(zip(hue["knot_degrees"], hue["slope_jumps"], strict=True)), curves={})
        if record.get("lookup"):
            result["lookup"] = {k: record["lookup"][k] for k in lookup_metrics if k in record["lookup"]}
        result["inverse"] = {k: screens["open_roundtrip"][k] for k in ("passed", "max_error", "tolerance")}
        for name, (x, y) in record.get("curves", {}).items():
            if axis is None:
                axis = x
            if x != axis or len(x) != len(y) or len(x) < 2:
                raise ValueError(f"Inconsistent Hue axis for {name}")
            result["curves"][name] = [None if v is None else round(v, 7) for v in y]
        return result

    def work(item):
        return {k: item[k] for k in ("operations", "cpu", "gpu")}

    def model(row):
        code = row["code"]
        design = {"tone_family": "exact", "implementation": "exact", "fit_key": code, **data["designs"][code]}
        costs = {path: {stage: work(v) for stage, v in item["stages"].items()}
                 for path, item in data["costs"][code].items()}
        fields = ("eligible", "passed", "failures", "views", "max_slope_jump", "lookup", "break_even_pixels")
        quality = {}
        for part in parts:
            metric = row[part]
            weight = max(objectives, key=lambda w: metric[w][w]["worst_change_pct"])
            quality[part] = {"photo": metric["photo"]["photo"]["mean_change_pct"],
                             "uniform": metric["uniform"]["uniform"]["mean_change_pct"],
                             "joint": metric["joint_change_pct"], "worst": metric["worst_diagonal_grade_pct"],
                             "worst_grade": metric[weight][weight]["worst_grade"], "weight": weight}
        approximation = row.get("approximation")
        if approximation:
            for part in parts:
                penalty = approximation[part]
                quality[part]["penalty"] = penalty["joint_change_pct"]
                quality[part]["worst_penalty"] = penalty["worst_diagonal_grade_pct"]
        return {**{k: row[k] for k in fields}, "design": design, "quality": quality, "costs": costs,
                "grades": {g: {w: fit(t["orders"][code][w]) for w in objectives}
                           for g, t in data["targets"].items()}}

    models = {row["code"]: model(row) for row in data["ranking"]}
    split = {}
    if "split" in data["designs"]:
        split = {g: {w: fit(t["orders"]["split"][w], historical=True) for w in objectives}
                 for g, t in data["targets"].items()}
    return {"models": models, "axis": axis, "parts": parts, "reference": data["reference"], "split": split,
            "recommendations": data["recommendations"], "families": data["family_recommendations"],
            "tone": data["tone"], "pixels": data["pixels"],
            "reasons": data["reasons"],
            "grades": {g: t["mode"] for g, t in data["targets"].items()}}


def _json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def html(data, curves):
    # Keep the model summaries separate from the much larger sample arrays.
    # Both table deployments share their fit's original Tone and Warp curves.
    index = _payload(data)
    blocks = []

    by_content = {}

    def block(kind, value):
        content = _json(value)
        if (kind, content) in by_content:
            return by_content[kind, content]
        key = f"{kind}-{len(blocks)}"
        blocks.append(f'<script id="{key}" type="application/json">{content}</script>')
        by_content[kind, content] = key
        return key

    models = index.pop("models")
    index["models"], index["responses"] = {}, {}
    reference = models[index["reference"]]["grades"]
    index["warp_series"] = list(next(iter(reference.values()))["photo"]["curves"])
    for code, model in models.items():
        key = model["design"]["fit_key"]
        if key not in index["responses"]:
            index["responses"][key] = {
                g: {w: block("tone", {k: curves[key][g][w][k] for k in ("points", "knots")})
                    for w in ("photo", "uniform")} for g in index["grades"]
            }
        for records in model["grades"].values():
            for fit in records.values():
                fit["curves"] = block("warp", fit["curves"])
        index["models"][code] = block("model", model)
    counts = f'{len(index["responses"])} fits · {len(models)} implementations · {len(index["grades"])} grades'
    return (_PAGE.replace("<!--counts-->", counts).replace("<!--report-->", _json(index))
            .replace("<!--blocks-->", "\n".join(blocks)))


_PAGE = r"""<!doctype html>
<html lang="en" translate="no">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tone comparison · Perceptual Grade</title>
<style>
:root{font:14px/1.48 system-ui,sans-serif;--ink:#142e36;--muted:#526572;--sea:#006655;--aqua:#d9f4ec;
 --line:#d9e1e3;--warm:#a23c21;--indigo:#305baa;background:#f5f7f8;color:var(--ink);font-variant-numeric:tabular-nums}
*{box-sizing:border-box;min-width:0}
body{margin:0 auto;padding:28px clamp(10px,2.5vw,36px) 54px;max-width:1410px}
h1,h2,h3,p,figure{margin:0}h1,h2,h3{line-height:1.2;letter-spacing:-.035em}
h1{font-size:clamp(26px,3vw,38px);margin:4px 0}h2{font-size:19px}h3{font-size:16px}
p,small,summary,output,label{font-size:13px;color:var(--muted)}
p{margin-top:7px}b{font-weight:630}
button,select,input,summary{cursor:pointer;accent-color:var(--sea)}
button,select{font:inherit;color:inherit;background:white;border:1px solid #afc1c5;border-radius:7px;padding:6px 10px}
button:hover,select:hover{border-color:var(--sea);color:var(--sea)}
a{color:var(--indigo);font-size:13px}
:focus-visible{outline:3px solid #347bd8;outline-offset:-2px}
select{max-width:100%}label,nav,.line{display:flex;align-items:center;flex-wrap:wrap;gap:6px 10px}
.line{justify-content:space-between}.line+*{margin-top:10px}
#meta,.kicker{color:var(--sea);font-size:12px;font-weight:640;letter-spacing:.08em;text-transform:uppercase}
.kicker:before{content:"";display:inline-block;background:conic-gradient(#ed9a54,#d6ce66,#60c799,#529fe9,#ac7bc4,#dd6573,#ed9a54);
 height:17px;aspect-ratio:1;border-radius:50%;vertical-align:-4px;margin-right:8px}
#picks,.previewPicks{display:grid;grid-template-columns:repeat(4,1fr);margin:20px 0 14px;gap:14px}
#picks button,.previewPicks>div{text-align:left;padding:14px 18px;border:1px solid var(--line);border-radius:12px;background:white}
#picks button[aria-pressed=true]{background:#163e43;color:white;border-color:#163e43}
#picks button[aria-pressed=true] small{color:#c2dedd}
#picks strong,.previewPicks strong{display:block;margin:4px 0;letter-spacing:-.04em;font-size:24px;line-height:1.28}
#picks span,.previewPicks span{overflow-wrap:anywhere}
main,.previewGrid{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:14px;align-items:start}
.previewGrid svg,.previewGrid h3{margin-top:15px}
section{border:1px solid var(--line);border-radius:12px;background:white;padding:18px}
.full{grid-column:1/-1}
.scroll{overflow:auto;margin-top:10px}
table{width:100%;font-size:13px;text-align:right;border-collapse:collapse;white-space:nowrap}
th,td{padding:6px 8px;border-bottom:1px solid #e5ebed}
th{font-weight:590;color:var(--muted)}th:first-child,td:first-child{text-align:left}
td button{padding:0;background:none;border:0;color:var(--indigo);font-weight:600;text-align:left}
td button:hover{text-decoration:underline}tr.active{background:var(--aqua)}
#rankScroll{max-height:430px}
#rankScroll thead{position:sticky;top:0;background:#f0f4f4;box-shadow:0 1px var(--line);z-index:1}
#ranking td small{display:block;max-width:215px;white-space:normal;font-size:12px}
#ranking tr{scroll-margin:44px}
#tonePanel{border-top:3px solid var(--sea)}
#toneLayout{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(440px,1fr);gap:14px 26px}
#tonePlot{cursor:crosshair;touch-action:pan-y;height:clamp(285px,29vw,385px)}
#toneCursor{flex:1}
#toneLegend{display:flex;gap:5px 18px;flex-wrap:wrap;justify-content:center}
#toneLegend output{font-size:14px}
#toneLegend span{white-space:nowrap}
.spline{color:var(--sea)}.integrated{color:var(--warm)}
#toneLayout h3{margin-top:17px;font-size:14px}
#toneLayout th,#toneLayout td{padding:5px 7px}
#toneLayout th[colspan]{text-align:center}
@media(min-width:511px){
 #toneLayout :is(th,td):is(:nth-child(2),:nth-child(5)){border-left:1px solid var(--line)}
}
#toneChoices label{font-weight:640}
#toneChoices select{flex:1 1 230px;width:100%;font-weight:400;color:var(--ink)}
#toneChoices p{margin:4px 0 12px}
#toneChoices button{font:inherit;border:none;padding:0;text-decoration:underline;text-underline-offset:2px}
#familyNote{background:#f5f7f8;padding:10px;border-radius:7px}
#familyNote:empty{display:none}
#gradeLimit button{font-size:12px;margin:5px 5px 0 0}
#precision{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;
 margin-top:12px;padding:12px;background:#edf5f3;border-radius:7px}
#precision strong{display:block;font-size:clamp(15px,1.3vw,20px)}
.good{color:var(--sea)}.bad{color:var(--warm)}
summary{font-weight:620;margin-top:12px}
#code,#note,#reason{overflow-wrap:anywhere}
#pipeline{display:flex;flex-wrap:wrap;align-items:center;gap:5px;margin:12px 0}
#pipeline span{font-size:12px;font-weight:610;padding:4px 6px;background:#ecf1f4;border-radius:5px}
#pipeline span+span:before{content:"→ ";color:var(--muted)}
#pipeline .warp{background:var(--aqua);color:var(--sea)}
#pipeline .tint{background:#f0ebff;color:#60449c}
#status{font-size:13px;font-weight:620}
#loading,#toneError,#warpError{padding:10px 14px;background:#fff3db;border-radius:7px;color:#734615;overflow-wrap:anywhere}
#curves{padding:10px 0 4px}
svg{display:block;width:100%;height:auto}svg text{font:12px system-ui,sans-serif;fill:var(--muted)}
polyline{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
#cursor{flex:1}output{font-weight:610}.bar{width:110px}
.bar i{display:block;height:6px;border-radius:3px;background:currentColor}
#settings td:first-child{white-space:normal;overflow-wrap:anywhere}
[hidden]{display:none!important}
@media(max-width:1040px){main,.previewGrid,#toneLayout{grid-template-columns:1fr}#picks,.previewPicks{grid-template-columns:repeat(2,1fr)}}
@media(max-width:690px){body{padding-top:15px}section{padding:12px}
 #picks,.previewPicks{grid-template-columns:1fr;gap:7px}
 #picks button,.previewPicks>div{display:grid;grid-template-columns:1fr auto;align-items:center;padding:10px 14px}
 #picks strong,.previewPicks strong{font-size:20px;margin:0}#picks span,.previewPicks span{grid-column:1/-1}td,th{padding:6px 5px}
 .bar{width:48px}#precision{gap:7px;padding:8px}#precision small{font-size:11px}}
@media(max-width:510px){
 #toneToolbar{display:grid;grid-template-columns:1fr 1fr;width:100%}
 #toneToolbar select{width:100%;padding:6px 2px}
 #toneChoices label{display:grid}
 .landmarks,.landmarks thead,.landmarks tbody{display:block}
 .landmarks tr{display:grid;grid-template-columns:1.3fr 1fr 1fr 1fr}
 .landmarks thead tr:first-child,.landmarks thead th:nth-child(n+5){display:none}
 #toneLayout th,#toneLayout td,.landmarks th,.landmarks td{padding:4px}
 .landmarks td:first-child{grid-row:span 2;align-content:center}
 .landmarks td:nth-child(n+2):nth-child(-n+4){color:var(--sea);border-bottom:0}
 .landmarks td:nth-child(n+5){color:var(--warm)}
 .landmarks td:nth-child(2):before{content:'● ';font-size:10px}
 .landmarks td:nth-child(5):before{content:'◆ ';font-size:10px}
}
</style>
</head>
<body>
<header>
<div class="kicker">Perceptual Grade &nbsp; / &nbsp; LUT fit</div>
<div class="line"><h1>Tone and processing order</h1><span id="meta"><!--counts--></span></div>
<p>Compare exact splines with integrated Tone on six hue anchors and one Toning pass. Both table implementations
share the same integrated fit. The reference is F9-044. Lower error and lower arithmetic cost are better.</p>
<p id="loading" role="status">Showing the default fit. Enable JavaScript to explore other fits.</p>
</header>
<script>
(function(){
  var message=document.getElementById('loading');
  message.textContent='Showing the default fit while the interactive comparison loads…';
  window.addEventListener('error',function(event){
    message.dataset.step='error';
    message.hidden=false;
    message.textContent='The study could not render. '+(event.message||'Reload the page to try again.');
  });
  document.addEventListener('DOMContentLoaded',function(){
    if(!message.hidden&&message.dataset.step==='download'){
      message.textContent='The interactive study did not finish loading. Reload to try again.';
    }
  });
  message.dataset.step='download';
})();
</script>
<div id="preview"><!--initial-view--></div>
<div id="explorer" hidden>
<nav id="picks" aria-label="Model recommendations"></nav>
<main>
<section class="full" aria-labelledby="fittedTone">
<div class="line"><h2 id="fittedTone">Fitted Tone</h2>
<nav id="toneToolbar" aria-label="Grade and fitted curves">
<label>Grade <select id="grade"></select></label>
<label>Train → score <select id="pair">
<option value="photo-photo">Photo → photo</option><option value="uniform-uniform">Uniform → uniform</option>
<option value="photo-uniform">Photo → uniform</option><option value="uniform-photo">Uniform → photo</option>
</select></label>
<label>Axes <select id="toneAxes"><option value="j">Brightness (J_HK)</option>
<option value="ev">Stops (EV)</option></select></label>
<label>Range <select id="toneRange"><option value="full">Full fitted range</option>
<option value="white">Through white</option></select></label>
</nav></div>
<p id="toneError" role="alert" hidden></p>
<div id="toneLayout">
<figure id="toneFigure">
<svg id="tonePlot" role="img" aria-labelledby="toneCaption"></svg>
<label>Input <input id="toneCursor" type="range" min="0" max="10000" step="1" value="2500">
<output id="toneInput" for="toneCursor"></output></label>
<div id="toneLegend">
<span class="spline">● Exact <output class="spline" id="exactValue" for="toneCursor"></output></span>
<span class="integrated">◆ Original <output class="integrated" id="integratedValue" for="toneCursor"></output></span>
<span><small>– – Identity</small></span>
</div>
<figcaption><p id="toneCaption"></p></figcaption>
</figure>
<div>
<div id="toneChoices">
<label class="spline">● Exact spline <select id="exactFit"></select></label>
<p id="exactNote"></p>
<label class="integrated">◆ Original integrated <select id="integratedFit"></select></label>
<p id="integratedNote"></p>
</div>
<div id="toneData">
<h3>Fitted landmarks · J<sub>HK</sub></h3>
<div class="scroll"><table class="landmarks"><thead>
<tr><th></th><th class="spline" colspan="3">Exact spline</th><th class="integrated" colspan="3">Original integrated</th></tr>
<tr><th>Landmark</th><th>Input</th><th>Target</th><th>Actual</th><th>Input</th><th>Target</th><th>Actual</th></tr>
</thead><tbody id="toneKnots"></tbody></table></div>
<p>Markers show the actual outputs. The spline passes through its targets.
The original smooths the transitions and can miss its targets. Both curves include Shadow Contrast.</p>
</div>
<p id="familyNote"></p>
</div>
</div>
</section>
<section class="full">
<div class="line"><h2 id="round"></h2>
<nav aria-label="Comparison">
<label>Tone <select id="filter"><option value="">All implementations</option>
<option value="exact">Exact spline</option><option value="integrated">All integrated</option>
<option value="inverse-table">Inverse table</option><option value="paired-table">Paired lookup</option></select></label>
<label>Chart <select id="part"></select></label>
<label>Rank by <select id="sort"><option value="joint">Joint error</option><option value="worst">Worst grade</option>
<option value="cost">Estimated cost</option><option value="controls">Fewest sliders</option></select></label>
<label>Cost <select id="view"></select></label>
</nav></div>
<p id="scope"></p>
<div class="scroll" id="rankScroll"><table><thead><tr><th>Fit and order</th><th>Tone</th><th>Hue</th><th>Open / display</th>
<th>Photo</th><th>Uniform</th><th>Joint</th><th>Worst</th><th>Work</th><th>Change</th>
<th>Max Hue jump</th><th>Holdout</th></tr></thead><tbody id="ranking"></tbody></table></div>
<p>Joint averages percentage changes in mean squared modCAM16 UCS ΔE across both objectives and all grades.
Each fit uses its training weights for scoring here. Select a model or its worst result to inspect the grade.</p>
</section>
<section>
<div class="line"><h2 id="code"></h2><nav aria-label="Related implementations">
<button id="peer"></button><button id="baseline">Show F9-044</button></nav></div>
<div id="pipeline" aria-label="Stage order"></div>
<p id="status"></p><p id="reason"></p>
<div id="gradeLimit"></div>
<div class="scroll"><table><thead><tr><th>Estimated work</th><th>F9-044</th><th>Model</th><th>Change</th>
<th>Loss limit</th><th>Pass</th></tr></thead><tbody id="views"></tbody></table></div>
<p>Every view allows up to 5% more work. The worst matched holdout loss may increase by 5%, or by 10% when
that view saves over 20% in work. The balanced choice favors fewer controls within 3% of the best eligible joint loss.</p>
<details open><summary>Setup and estimated work per pixel</summary>
<div class="scroll"><table><thead><tr><th>Path</th><th>Setup</th><th>Preview</th><th>HD</th><th>4K</th></tr></thead>
<tbody id="amortized"></tbody></table></div><p id="sizes"></p></details>
<details><summary>Changing the cost of table reads</summary>
<div class="scroll"><table><thead><tr><th>Path</th><th>½× lookup</th><th>Default</th><th>2× lookup</th></tr></thead>
<tbody id="lookupWeights"></tbody></table></div>
<p>Each value compares work per pixel with F9-044 using the same weight for indexed reads and writes.
These scenarios leave selection unchanged.</p></details>
<details><summary>Work per pixel by stage</summary>
<div class="scroll"><table><thead><tr><th>Stage</th><th>Operations</th><th>CPU</th><th>GPU</th></tr></thead>
<tbody id="stages"></tbody></table></div>
<p id="workNote"></p></details>
<details><summary>Fitted design constants</summary>
<div class="scroll"><table><thead><tr><th>Landmark</th><th>F9-044</th><th>Model</th></tr></thead>
<tbody id="locations"></tbody></table></div></details>
</section>
<section id="tonePanel">
<div class="line"><h2 id="method"></h2><nav id="compare" aria-label="Balanced model by Tone family"></nav></div>
<p id="description"></p>
<div id="precision"></div>
<p id="inverse"></p>
<div id="tableInfo">
<div class="scroll"><table><thead><tr><th>Path</th><th>Reads</th><th>Packed<br>fetches</th>
<th>Dependent<br>reads</th><th>CPU work</th><th>GPU work</th></tr></thead><tbody id="reads"></tbody></table></div>
<p id="setup"></p>
<p id="accuracy"></p>
<details><summary>Quintic comparison</summary><p id="quintic"></p></details>
<div class="scroll"><table><thead><tr><th>Approximation</th><th>Joint ΔE²</th><th>Worst ΔE²</th>
<th>Mean ΔE</th><th>Max ΔE</th></tr></thead><tbody id="penalty"></tbody></table></div>
<p>Loss changes compare with the same fit using the integrated forward formula. Mean and maximum ΔE
measure the color difference from that formula across the chart.</p>
<p id="breakEven"></p>
</div>
<p id="fitError"></p>
</section>
<section>
<div class="line"><h2>Grade errors</h2><label>Train → score <select id="errorPair"></select></label></div>
<p id="partNote"></p>
<div class="scroll"><table><thead><tr><th>Grade</th><th>F9-044 ΔE²</th><th>Model ΔE²</th>
<th>Change</th><th id="old">vs split</th><th>Mean ΔE</th><th>P95 ΔE</th></tr></thead><tbody id="grades"></tbody></table></div>
<p>Photo uses the 26-photo profile. Uniform weights all eligible pixels equally.
Cross-weight comparisons are diagnostic. Select a grade to inspect its fit or <a href="#fittedTone">compare Tone curves</a>.</p>
</section>
<section>
<div class="line"><h2>Fitted Warp</h2><label>Grade <select id="warpGrade"></select></label></div>
<p id="note"></p>
<p id="warpError" role="alert" hidden></p>
<figure id="curves">
<div class="line"><select id="curve" aria-label="Response curve"></select><output id="value" for="cursor"></output></div>
<svg id="plot" viewBox="0 0 510 184" role="img" aria-label="Warp curve compared with F9-044"></svg>
<label>Input hue <input id="cursor" type="range" min="0" step="1"><output id="angle" for="cursor"></output></label>
<figcaption><p>Solid green shows the selected fit. Dashed gray shows F9-044.
Each stage reads its own input hue. Exposure is shown before Neutral Protection.</p>
<p id="rateNote" hidden>Hue rate is the change in output hue per degree of input hue.
At 1, spacing stays the same. Lower rates compress nearby hues and higher rates spread them apart.
Linear interpolation keeps hue continuous, but the rate can jump at a knot. The cursor shows
the rates just before → just after each jump.</p></figcaption>
</figure>
<p id="jump"></p>
<details><summary>Hue slope changes at each knot</summary>
<div class="scroll"><table><thead><tr><th>Knot</th><th>Hue</th><th>Right slope − left slope</th></tr></thead>
<tbody id="knots"></tbody></table></div></details>
<details><summary id="controls"></summary>
<div class="scroll"><table><thead><tr><th>Fitted control</th><th>F9-044</th><th>Model</th></tr></thead>
<tbody id="settings"></tbody></table></div></details>
</section>
<section class="full" id="regionPanel">
<h2>512 validation regions</h2>
<p id="regionNote"></p>
<div class="scroll"><table><thead><tr><th>Input region</th><th>Weight</th><th>Model ΔE²<br>contribution</th>
<th colspan="2">Change in points</th></tr></thead><tbody id="regions"></tbody></table></div>
<p id="regionTotal"></p>
<p>Each change divides the difference in weighted contributions by the full F9-044 grade loss.
Values add up to the matched percentage change, allowing for rounding.</p>
</section>
</main>
</div>
<script id="study" type="application/json"><!--report--></script>
<!--blocks-->
<script>
(function(){
'use strict';
const $=id=>document.getElementById(id);
function read(id){
  const block=$(id);
  if(!block)throw Error('Missing data block '+id+'.');
  try{return JSON.parse(block.textContent)}
  catch(error){throw Error('Could not read data block '+id+'. '+error.message)}
}
const status=$('loading');
try{
status.dataset.step='reading the study index';
const d=read('study'),models=d.models,ref=d.reference;
status.dataset.step='reading model summaries';
for(const key of Object.keys(models))models[key]=read(models[key]);
const codes=Object.keys(models),grades=Object.keys(d.grades),valid=d.parts.includes('validation');
const fits=[...new Set(codes.map(k=>models[k].design.fit_key))];
const methods={'exact':'Exact spline','inverse-table':'Inverse table','paired-table':'Paired lookup'};
const method=k=>methods[models[k].design.implementation];
const show=k=>!$('filter').value||[models[k].design.tone_family,models[k].design.implementation].includes($('filter').value);
const costLabels={cpu_display:'CPU display',gpu_display:'GPU display',cpu_open:'CPU round trip',gpu_open:'GPU round trip'};
const charts={fit:'256 training',holdout:'256 holdout',validation:'512 validation'};
const stages={X:'Density + Hue',H:'Hue',D:'Density',T:'Tone + Follow',B:'Black Level',N:'Toning',
 C:'Compression',S:'Saturation',E:'Exposure',Enter:'Conversion + Linear',Output:'Output',Linear:'Inverse Linear',BlackSettings:'Black settings'};
const names=['Tone Shadow','Tone Midtone','Toning Shadow','Toning Lower Midtone','Toning Midtone',
 'Shadow Slope Transition','Black fade','Tone peak','Toning Highlights','Black join fraction','Saturation pivot'];
const ink=n=>n>0?'bad':n<0?'good':'';
const signed=(n,places=2)=>(n>0?'+':'')+n.toFixed(places);
const pct=n=>signed(n)+'%';
const num=n=>n.toLocaleString('en-US',{maximumFractionDigits:1});
const controls=m=>m.design.controls.xyz+' / '+m.design.controls.aces;
const name=key=>key===ref?'F9-044':'M'+String(fits.indexOf(models[key].design.fit_key)+1).padStart(2,'0');
const precise=v=>v==null?'—':Number(v.toPrecision(4)).toString();
let code=d.recommendations.balanced||ref;
function gradeName(g){
  if(g==='ev0-2383fix') return 'Direct 2383';
  const stock=g.includes('5219')?'Kodak 5219':g.includes('8547')?'Fuji 8547':null;
  return stock?stock+' · '+(d.grades[g]==='xyz'?'XYZ':'EV'+g.split('-')[0].slice(2).replace('m','−')):g;
}
function add(parent,tag,text,cls){
  const item=document.createElement(tag);
  if(text!==undefined)item.textContent=text;
  if(cls)item.className=cls;
  parent.append(item);
  return item;
}
function svgElement(plot,tag,attr,text){
  const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [k,v] of Object.entries(attr))node.setAttribute(k,v);
  if(text!==undefined)node.textContent=text;
  plot.append(node);
  return node;
}
function row(table,values,active=false){
  const tr=add($(table),'tr',undefined,active?'active':'');
  for(const v of values)add(tr,'td',v);
  return tr;
}
function action(tr,label,fn){
  const button=add(tr.cells[0],'button',label);
  button.onclick=fn;
  button.setAttribute('aria-pressed',tr.classList.contains('active'));
}
function pick(next){
  if(!show(next))$('filter').value='';
  code=next;
  const design=models[code].design;
  $(design.tone_family+'Fit').value=design.fit_key;
  render();
  const area=$('rankScroll'),tr=$('ranking').querySelector('.active');
  const top=tr.getBoundingClientRect().top-area.getBoundingClientRect().top;
  if(top<40||top+tr.offsetHeight>area.clientHeight)area.scrollTop+=top-area.clientHeight/2;
}
function ranking(){
  const part=$('part').value,view=$('view').value,sort=$('sort').value;
  $('scope').textContent=charts[part]+' · '+costLabels[view]+'. Recommendations and eligibility always use the 256 holdout. '+
    (part==='validation'?'These scores replay the frozen settings.':'');
  for(const el of $('picks').children)el.setAttribute('aria-pressed',el.dataset.code===code);
  $('ranking').replaceChildren();
  const metric=m=>sort==='cost'?m.views[view].cost:sort==='controls'?m.design.controls.aces:m.quality[part][sort];
  for(const key of codes.filter(show).sort((a,b)=>metric(models[a])-metric(models[b]))){
    const m=models[key],q=m.quality[part],v=m.views[view];
    const state=m.eligible?'Eligible':m.passed?'Over limit':'Check failed';
    const tr=row('ranking',['',method(key),m.design.hue,controls(m),pct(q.photo),pct(q.uniform),pct(q.joint),'',
      num(v.cost),pct(-v.savings_pct),m.max_slope_jump==null?'—':m.max_slope_jump.toFixed(3),state],key===code);
    tr.title=key;
    tr.dataset.code=key;
    action(tr,name(key)+' · '+m.design.order,()=>pick(key));
    if(m.design.edits.length)add(tr.cells[0],'small',m.design.edits.map(k=>
      k==='drop-tangent'&&m.design.tone_family==='integrated'?'fixed Remap Fit':k.replace(/-/g,' ')).join(' · '));
    tr.lastElementChild.className=m.eligible?'good':'bad';
    const worst=add(tr.cells[7],'button',pct(q.worst),ink(q.worst));
    worst.title=gradeName(q.worst_grade)+' · '+q.weight;
    worst.onclick=()=>{
      $('grade').value=q.worst_grade;
      $('pair').value=q.weight+'-'+q.weight;
      pick(key);
      $('grades').querySelector('.active button').focus();
    };
    [q.photo,q.uniform,q.joint].forEach((value,i)=>tr.cells[i+4].className=ink(value));
    tr.cells[6].style.fontWeight=700;
    tr.cells[9].className=ink(-v.savings_pct);
  }
}
function lossLimit(m){
  return Math.min(...Object.values(m.views).map(view=>view.limit_pct));
}
function gradeFailures(m){
  const limit=lossLimit(m),misses=[];
  for(const g of grades)for(const w of ['photo','uniform']){
    const loss=model=>model.grades[g][w].holdout[w][0];
    const delta=100*(loss(m)/loss(models[ref])-1);
    if(delta>limit+1e-12)misses.push({g,w,delta});
  }
  return misses.sort((a,b)=>b.delta-a.delta);
}
function detail(){
  const m=models[code],design=m.design,edits=design.edits;
  $('code').textContent=name(code)+(code===ref?'':' · '+code);
  const sibling=codes.find(k=>k!==code&&models[k].design.fit_key===design.fit_key);
  $('peer').hidden=!sibling;
  if(sibling){
    $('peer').textContent='Compare '+method(sibling).toLowerCase();
    $('peer').onclick=()=>pick(sibling);
  }
  $('pipeline').replaceChildren();
  for(const step of ['Linear',...design.order,'Output']){
    if(step==='B'&&edits.includes('drop-black')||step==='E'&&edits.includes('drop-exposure'))continue;
    let title=step==='Linear'?'Linear':stages[step];
    if(step==='T'&&edits.includes('drop-follow'))title='Tone';
    add($('pipeline'),'span',title,['D','H','X','E'].includes(step)?'warp':step==='N'?'tint':'');
  }
  $('status').className=m.eligible?'good':'bad';
  $('status').textContent=(m.eligible?'Eligible':m.passed?'Outside budget or grade limit':'Numerical checks failed')+
    ' · '+method(code)+' · '+controls(m)+' sliders · '+design.hue+' Hue';
  const reason=d.reasons[code];
  const failures=m.failures.map(f=>gradeName(f.grade)+' ('+f.training+', '+f.stages.join(', ')+')');
  $('reason').textContent=[reason, ...failures].filter(Boolean).join(' · ');
  const misses=gradeFailures(m),box=$('gradeLimit');
  box.replaceChildren();
  if(misses.length){
    add(box,'p','Matched 256 holdout losses above the +'+lossLimit(m)+'% limit for '+name(code));
    for(const {g,w,delta} of misses){
      const button=add(box,'button',gradeName(g)+' · '+w+' '+pct(delta),'bad');
      button.onclick=()=>{
        $('part').value='holdout';
        $('grade').value=g;
        $('pair').value=w+'-'+w;
        render();
        $('grades').querySelector('.active button').focus();
      };
    }
  }
  $('views').replaceChildren();
  $('amortized').replaceChildren();
  $('lookupWeights').replaceChildren();
  for(const [key,label] of Object.entries(costLabels)){
    const v=m.views[key];
    const tr=row('views',['',num(models[ref].views[key].cost),num(v.cost),pct(-v.savings_pct),
      '+'+v.limit_pct+'%',v.eligible?'Yes':'No'],key===$('view').value);
    tr.cells[5].className=v.eligible?'good':'bad';
    action(tr,label,()=>{$('view').value=key; render()});
    row('amortized',[label,num(v.setup),...['preview','hd','4k'].map(k=>v.amortized[k].toFixed(3))],
      key===$('view').value);
    const sensitivity=[v.lookup_sensitivity.half,v,v.lookup_sensitivity.double];
    row('lookupWeights',[label,...sensitivity.map(item=>pct(-item.savings_pct))],key===$('view').value);
  }
  $('sizes').textContent='Each estimate spreads setup work across '+['preview','hd','4k']
    .map(k=>num(d.pixels[k])+' pixels').join(', ')+', respectively.';
  $('stages').replaceChildren();
  const display=$('view').value.endsWith('display');
  const totals={};
  for(const path of display?['display']:['open','inverse']){
    for(const [stage,work] of Object.entries(m.costs[path])){
      if(!totals[stage])totals[stage]=[0,0,0];
      const total=totals[stage];
      ['operations','cpu','gpu'].forEach((k,i)=>total[i]+=work[k]);
    }
  }
  for(const [k,v] of Object.entries(totals))row('stages',[k==='T'&&edits.includes('drop-follow')?'Tone':stages[k]||k,
      ...v.map(num)]);
  $('workNote').textContent=(display?'Forward Grade includes AP1 limiting and excludes ACES.':'Open sums forward and inverse work.')+
    ' CPU and GPU values are weighted operation counts. Actual runtimes depend on hardware.';
  $('locations').replaceChildren();
  const omitted=[['drop-middle',3],['comp-slope-zero',5],['drop-black',6],['tint-white',8],['tint-extend',8],
    ['drop-black',9],['sat-gain',10]];
  design.locations.forEach((v,i)=>row('locations',[names[i]+(i<9?' (J_A)':''),models[ref].design.locations[i].toFixed(4),
    omitted.some(([edit,j])=>j===i&&edits.includes(edit))?'—':v.toFixed(4)]));
}
function tone(){
  const m=models[code],design=m.design,table=design.table;
  const exact=design.tone_family==='exact',paired=design.implementation==='paired-table';
  $('method').textContent=method(code);
  $('description').textContent=exact?'A rational quadratic spline maps the Tone landmarks exactly. Its inverse solves a quadratic.':
    paired?'Integrated Tone uses the same lookup table for both forward and inverse evaluation.':
    'Integrated Tone uses its original forward formula and a table for the inverse.';
  $('precision').replaceChildren();
  const values=exact?[['Tone','Exact'],['Inverse','Analytic'],['Table storage','0 bytes']]:
    [['Resolution',num(table.cells)+' cells'],['Storage',num(table.bytes)+' bytes'],['Table checks',table.passed?'Passed':'Failed']];
  for(const [label,value] of values){
    const item=add($('precision'),'div');
    add(item,'small',label);
    add(item,'strong',value,value==='Failed'?'bad':'');
  }
  function work(path,device){
    return Object.values(m.costs[path]).reduce((sum,item)=>sum+item[device],0);
  }
  $('inverse').textContent='Open inverse alone costs '+num(work('inverse','cpu'))+' CPU and '+
    num(work('inverse','gpu'))+' GPU weighted operations per pixel.';
  $('tableInfo').hidden=exact;
  if(exact)return;
  $('reads').replaceChildren();
  for(const [path,label] of Object.entries({display:'Display',open:'Open forward',inverse:'Open inverse'})){
    row('reads',[label,table.reads[path],table.packed_fetches[path],table.dependent_reads[path],
      num(work(path,'cpu')),num(work(path,'gpu'))]);
  }
  $('setup').textContent='Table construction costs '+num(table.setup.cpu)+' CPU and '+num(table.setup.gpu)+
    ' GPU weighted operations. Tested sizes in cells were '+table.tested_cells.join(', ')+'.';
  $('accuracy').textContent='FP32 error '+precise(table.fp32_error)+' · Elasticity error '+precise(table.elasticity_error)+
    '. Errors divide the absolute difference by the larger of 1 and the absolute reference value.';
  const q=table.quintic;
  $('quintic').textContent=q?(q.passed?'Passed':'Failed')+' · '+num(q.cells)+' cells · '+num(q.bytes)+' bytes · '+
    precise(q.forward)+' forward error. The remap alone costs '+num(q.cpu)+' CPU and '+num(q.gpu)+
    ' GPU weighted operations per pixel.':'No quintic comparison for this implementation.';
  $('penalty').replaceChildren();
  for(const part of valid?['holdout','validation']:['holdout']){
    const q=m.quality[part],prefix=part==='validation'?'validation_':'';
    const tr=row('penalty',[charts[part],signed(q.penalty,5)+'%',signed(q.worst_penalty,5)+'%',
      precise(m.lookup[prefix+'mean_delta_e']),precise(m.lookup[prefix+'max_delta_e'])]);
    tr.cells[1].className=ink(q.penalty);
    tr.cells[2].className=ink(q.worst_penalty);
  }
  $('breakEven').textContent=paired?'Open forward break-even against the formula · '+
    ['cpu','gpu'].map(device=>device.toUpperCase()+' '+(m.break_even_pixels[device]==null?'unavailable':
      num(m.break_even_pixels[device])+' pixels')).join(' · ')+'.':'';
}
const toneFamilies=['exact','integrated'];
// The two integrated rows share one fitted shape. Use analytic forward scores
// to sort the selector so a lookup's rounding error cannot break a tie.
const fitModels=new Map(fits.map(key=>[key,codes.filter(k=>models[k].design.fit_key===key)]));
function analytic(key){
  const group=fitModels.get(key);
  return group.find(k=>models[k].design.implementation!=='paired-table')||group[0];
}
function setupTone(){
  for(const family of toneFamilies){
    const select=$(family+'Fit');
    const order=key=>models[analytic(key)].quality.holdout.joint;
    const keys=fits.filter(key=>models[analytic(key)].design.tone_family===family).sort((a,b)=>order(a)-order(b));
    for(const key of keys){
      const k=analytic(key),design=models[k].design;
      const option=new Option([name(k),design.order,design.hue+' Hue',pct(order(key))+' joint'].join(' · '),key);
      option.title=key;
      select.add(option);
    }
    if(family==='exact')select.value=models[d.families.exact.balanced||ref].design.fit_key;
    select.onchange=()=>pick(analytic(select.value));
    if(!d.families[family].balanced){
      const rows=keys.flatMap(key=>fitModels.get(key)).map(k=>models[k]);
      const smallest=Math.min(...rows.map(m=>m.quality.holdout.worst));
      const failing=keys.filter(key=>fitModels.get(key).every(k=>gradeFailures(models[k]).length)).length;
      const budget=rows.filter(m=>Object.values(m.views).some(v=>v.within_budget===false)).length;
      const failed=rows.filter(m=>!m.passed).length;
      const limits=new Set(rows.map(lossLimit));
      const limit=limits.size===1?'+'+lossLimit(rows[0])+'% ':'';
      $('familyNote').textContent='No eligible '+family+' model. '+failing+' of '+keys.length+
        ' fits exceed the '+limit+'per-grade limit on the 256 holdout. The lowest worst-grade increase is '+
        pct(smallest)+'. Of '+rows.length+' implementations, '+budget+' exceed the work budget and '+failed+
        ' fail numerical checks.';
    }
  }
}
function fittedTone(){
  const problem=$('toneError');
  try{
    $('toneFigure').hidden=$('toneData').hidden=false;
    compareTone();
    problem.hidden=true;
  }catch(error){
    $('toneFigure').hidden=$('toneData').hidden=true;
    $('tonePlot').replaceChildren();
    $('toneKnots').replaceChildren();
    problem.textContent='Tone curves unavailable. '+error.message;
    problem.hidden=false;
  }
  // Keep the optional holdout links independent of the chart and landmarks.
  for(const family of toneFamilies){
    const note=$(family+'Note');
    try{
      holdoutNote(family,note);
    }catch(error){
      note.textContent='Holdout details unavailable. '+error.message;
    }
  }
}
function holdoutNote(family,note){
  const key=$(family+'Fit').value,group=fitModels.get(key);
  const k=group.includes(code)?code:analytic(key);
  const q=models[k].quality.holdout;
  const eligible=models[k].eligible;
  note.replaceChildren();
  add(note,'b',eligible?'Eligible':'Ineligible',eligible?'good':'bad');
  add(note,'span',' · Worst holdout ');
  const title=pct(q.worst)+' on '+gradeName(q.worst_grade)+' ('+q.weight+')';
  if(!grades.includes(q.worst_grade))return add(note,'span',title);
  const worst=add(note,'button',title);
  worst.onclick=()=>{
    $('grade').value=q.worst_grade;
    $('pair').value=q.weight+'-'+q.weight;
    $('part').value='holdout';
    pick(k);
    $('grade').focus({preventScroll:true});
  };
}
function compareTone(){
  const grade=$('grade').value,train=$('pair').value.split('-')[0];
  const responses=toneFamilies.map(family=>read(d.responses[$(family+'Fit').value][grade][train]));
  $('toneKnots').replaceChildren();
  ['Black','Shadow','Midtone','White','Peak'].forEach((label,i)=>{
    row('toneKnots',[label,...responses.flatMap(r=>{
      const [x,y,target]=r.knots[i];
      return [x,target,y].map(v=>v.toFixed(2));
    })]);
  });
  const ev=$('toneAxes').value==='ev',detail=$('toneRange').value==='white';
  $('toneCaption').textContent=gradeName(grade)+' · '+train+' training. '+
    (ev?'EV uses neutral-equivalent nits relative to 203 nits. The plot starts at −16 EV. ':
        'J_HK measures H–K brightness. White is 100. ')+
    'Each line shows the fitted Tone stage alone. Both table implementations share the original analytic curve.';
  drawTone(responses,ev,detail);
}
function drawTone(responses,ev,detail){
  const plot=$('tonePlot'),cursor=$('toneCursor');
  const svg=(...args)=>svgElement(plot,...args);
  plot.replaceChildren();
  const left=46,right=plot.clientWidth-17,top=24,bottom=plot.clientHeight-43;
  const colors=['#006655','#a23c21'],unit=ev?'EV':'J_HK';
  const start=ev?-16:0,white=ev?0:100,index=ev?2:0;
  const series=responses.map(({points,knots})=>{
    const inputs=new Set(knots.map(k=>k[0]));
    return points.filter(p=>p[index]!=null&&p[index]>=start&&(!detail||p[index]<=white+1e-9))
      .map(p=>({x:p[index],y:p[index+1],knot:inputs.has(p[0])}));
  });
  const end=detail?white:Math.max(...series.map(s=>s[s.length-1].x));
  const low=Math.min(start,...series.map(s=>s[0].y)),high=Math.max(white,...series.map(s=>s[s.length-1].y));
  const x=v=>left+(right-left)*(v-start)/(end-start);
  const y=v=>bottom-(bottom-top)*(v-low)/(high-low);
  const label=(px,py,text,align='middle')=>svg('text',{x:px,y:py,'text-anchor':align},text);
  function ticks(min,max,count){
    const interval=(max-min)/count,power=10**Math.floor(Math.log10(interval));
    const step=power*[1,2,2.5,5,10].find(n=>n*power>=interval);
    const values=[];
    for(let v=Math.ceil(min/step)*step;v<=max;v+=step)values.push(v);
    return values;
  }
  for(const v of ticks(start,end,Math.max(4,(right-left)/68))){
    svg('line',{x1:x(v),x2:x(v),y1:top,y2:bottom,stroke:'#d9e1e3'});
    label(x(v),bottom+17,v);
  }
  for(const v of ticks(low,high,7)){
    svg('line',{x1:left,x2:right,y1:y(v),y2:y(v),stroke:'#d9e1e3'});
    label(left-9,y(v)+4,v,'end');
  }
  label(left,14,'Output '+unit,'start');
  label((left+right)/2,bottom+36,'Input '+unit);
  const identityEnd=Math.min(end,high);
  svg('line',{x1:x(start),x2:x(identityEnd),y1:y(start),y2:y(identityEnd),stroke:'#718994','stroke-dasharray':'4 4'});
  const dots=series.map((samples,i)=>{
    const color=colors[i];
    const points=samples.map(p=>x(p.x).toFixed(3)+','+y(p.y).toFixed(3)).join(' ');
    svg('polyline',{points,stroke:color,'stroke-dasharray':i?'8 3':'none'});
    for(const p of samples.filter(p=>p.knot)){
      const px=x(p.x),py=y(p.y),style={stroke:color,'stroke-width':2,fill:'white',class:'landmark'};
      if(i)svg('rect',{...style,x:px-3.5,y:py-3.5,width:7,height:7,transform:'rotate(45 '+px+' '+py+')'});
      else svg('circle',{...style,cx:px,cy:py,r:4});
    }
    return svg('circle',{r:4.5,stroke:'white',fill:color});
  });
  const marker=svg('line',{y1:top,y2:bottom,stroke:'#142e36','stroke-dasharray':'2 3'});
  cursor.oninput=()=>{
    const v=cursor.valueAsNumber===Number(cursor.max)?end:start+(end-start)*cursor.valueAsNumber/cursor.max;
    marker.setAttribute('x1',x(v));
    marker.setAttribute('x2',x(v));
    $('toneInput').value=v.toFixed(2)+' '+unit;
    cursor.setAttribute('aria-valuetext',$('toneInput').value);
    series.forEach((samples,i)=>{
      const output=$(toneFamilies[i]+'Value');
      // Do not extend the shorter fit beyond its own highlight landmark.
      const j=samples.findIndex(p=>p.x>=v);
      dots[i].setAttribute('display',j<0?'none':'inline');
      if(j<0){output.value='—';return}
      const b=samples[j],a=samples[j-1];
      const value=j===0?b.y:a.y+(b.y-a.y)*(v-a.x)/(b.x-a.x);
      output.value=value.toFixed(2);
      dots[i].setAttribute('cx',x(v));
      dots[i].setAttribute('cy',y(value));
    });
  };
  plot.onpointermove=plot.onpointerdown=e=>{
    cursor.value=cursor.max*(e.clientX-plot.getBoundingClientRect().left-left)/(right-left);
    cursor.oninput();
  };
  cursor.oninput();
}
function gradeTable(){
  const [train,score]=$('pair').value.split('-'),part=$('part').value;
  $('errorPair').value=$('pair').value;
  $('warpGrade').value=$('grade').value;
  fittedTone();
  const historical=Object.keys(d.split).length>0;
  $('old').hidden=!historical;
  $('grades').replaceChildren();
  $('partNote').textContent=charts[part]+' · '+train+' → '+score+' · '+name(code)+' against F9-044'+
    (historical?' and the earlier split model.':' only.');
  for(const g of grades){
    const at=k=>models[k].grades[g][train][part][score];
    const [loss,mean,p95]=at(code),base=at(ref)[0],delta=100*(loss/base-1);
    const values=['',base.toFixed(4),loss.toFixed(4),pct(delta)];
    if(historical)values.push(pct(100*(loss/d.split[g][train][part][score][0]-1)));
    const tr=row('grades',[...values,mean.toFixed(3),p95.toFixed(3)],g===$('grade').value);
    tr.cells[3].className=ink(delta);
    action(tr,gradeName(g),()=>{$('grade').value=g;gradeTable()});
  }
  const grade=$('grade').value;
  const fit=k=>models[k].grades[grade][train];
  const current=fit(code),base=fit(ref);
  const caption=name(code)+' · '+method(code)+' · '+gradeName(grade)+' · '+train+' training';
  $('note').textContent=caption;
  const inverse=current.inverse;
  $('fitError').className=inverse.passed?'good':'bad';
  $('fitError').textContent=caption+'. Maximum relative round-trip error is '+precise(inverse.max_error)+
    ' against '+precise(inverse.tolerance)+' on the 256 chart.'+
    (current.lookup?' Maximum forward difference is '+precise(current.lookup.max_delta_e)+' ΔE on 256'+
      (valid?' and '+precise(current.lookup.validation_max_delta_e)+' ΔE on 512':'')+'.':'');
  $('settings').replaceChildren();
  $('controls').textContent=Object.keys(current.settings).length+' fitted controls';
  const value=x=>x===undefined?'—':Number(x.toPrecision(7)).toString();
  for(const k of new Set([...Object.keys(current.settings),...Object.keys(base.settings)])){
    row('settings',[k.replace(/_/g,' '),value(base.settings[k]),value(current.settings[k])]);
  }
  $('knots').replaceChildren();
  const labels=['Red','Yellow','Green','Cyan','Blue','Magenta'];
  for(const [a,j] of current.jumps){
    const i=((a+330)%360)/60,lower=Math.floor(i);
    const label=Number.isInteger(i)?labels[i]:labels[lower]+'–'+labels[(lower+1)%6];
    row('knots',[label,a+'°',j==null?'—':signed(j,4)]);
  }
  const jumps=current.jumps.map(([,j])=>j);
  $('jump').textContent=jumps.every(Number.isFinite)?'Largest absolute Hue slope change for this fit is '+
    Math.max(...jumps.map(Math.abs)).toFixed(4)+'.':'Hue slope change unavailable due to nonfinite samples.';
  try{
    draw(current,base);
    $('warpError').hidden=true;
  }catch(error){
    $('curves').hidden=true;
    $('plot').replaceChildren();
    $('warpError').textContent='Warp curves unavailable. '+error.message;
    $('warpError').hidden=false;
  }
  $('regionPanel').hidden=!valid;
  if(!valid)return;
  $('regionNote').textContent=caption+' · scored with '+train+' weights on the independent chart.';
  $('regions').replaceChildren();
  const loss=base.validation[train][0];
  const regions=Object.entries(current.regions).map(([k,r])=>[k,r,100*(r.contribution-base.regions[k].contribution)/loss]);
  const max=Math.max(...regions.map(r=>Math.abs(r[2])))||1;
  for(const [key,r,delta] of regions.sort((a,b)=>Math.abs(b[2])-Math.abs(a[2]))){
    const tr=row('regions',[key.replace(/_/g,' '),(100*r.mass).toFixed(2)+'%',r.contribution.toFixed(4),'',signed(delta)]);
    tr.title=num(r.pixels)+' pixels';
    tr.cells[3].className='bar';
    add(tr.cells[3],'i',undefined,ink(delta)).style.width=100*Math.abs(delta)/max+'%';
    tr.cells[4].className=ink(delta);
  }
  $('regionTotal').textContent='Full grade change is '+pct(100*(current.validation[train][0]/loss-1))+'.';
}
function draw(chosen,base){
  const key=$('curve').value;
  $('curves').hidden=!key;
  if(!key)return;
  const rate=key==='Hue rate',axis=d.axis;
  $('rateNote').hidden=!rate;
  const y=read(chosen.curves)[key],prior=read(base.curves)[key],all=[...y,...prior];
  if(rate)all.push(1);
  const plot=$('plot');
  plot.replaceChildren();
  const svg=(...args)=>svgElement(plot,...args);
  if(!all.every(Number.isFinite))throw Error('Nonfinite samples.');
  $('cursor').disabled=false;
  const min=Math.min(...all),max=Math.max(...all),span=max-min||1;
  const x=a=>54+440*(a-axis[0])/(axis[axis.length-1]-axis[0]);
  const py=v=>84-138*(v-(max+min)/2)/span;
  for(const v of new Set(rate?[min,max]:[min,max,(min+max)/2])){
    if(rate&&Math.abs(py(v)-py(1))<14)continue;
    svg('line',{x1:54,x2:494,y1:py(v),y2:py(v),stroke:'#d9e1e3'});
    svg('text',{x:48,y:py(v)+4,'text-anchor':'end'},Number(v.toPrecision(4)));
  }
  if(rate){
    svg('line',{id:'rateGuide',x1:54,x2:494,y1:py(1),y2:py(1),stroke:'#305baa','stroke-dasharray':'8 3'});
    svg('text',{x:48,y:py(1)+4,'text-anchor':'end'},'1');
  }
  [...'RYGCBM'].forEach((label,i)=>{
    const px=x(30+i*60);
    svg('line',{x1:px,x2:px,y1:8,y2:160,stroke:'#d9e1e3'});
    svg('text',{x:px,y:179,'text-anchor':'middle'},label);
  });
  // The centered gradient at a linear knot averages the two adjacent rates.
  // The 1° samples on either side lie inside constant-rate segments (30° or 60°).
  const knots=new Set(rate&&models[code].design.hue==='linear'?chosen.jumps.map(([a])=>a):[]);
  const samples=y.map((v,i)=>{
    if(!knots.has(axis[i]%360))return [v];
    const left=y[i===0?y.length-2:i-1],right=y[i===y.length-1?1:i+1];
    return left===right?[left]:[left,right];
  });
  const points=series=>series.flatMap((values,i)=>values.map(v=>
    x(axis[i]).toFixed(2)+','+py(v).toFixed(2))).join(' ');
  svg('polyline',{points:points(prior.map(v=>[v])),stroke:'#718994','stroke-dasharray':'4 4'});
  svg('polyline',{points:points(samples),stroke:'#006655'});
  const marker=svg('line',{y1:8,y2:160,stroke:'#142e36','stroke-dasharray':'2 3'});
  const dot=svg('circle',{r:4,fill:'#006655'});
  const after=svg('circle',{r:4,fill:'#006655'});
  const cursor=$('cursor');
  cursor.oninput=()=>{
    const i=cursor.valueAsNumber;
    $('angle').value=axis[i]+'°';
    const values=samples[i];
    $('value').value=values.map(v=>v.toFixed(4)).join(' → ')+' / '+prior[i].toFixed(4);
    marker.setAttribute('x1',x(axis[i]));
    marker.setAttribute('x2',x(axis[i]));
    dot.setAttribute('cx',x(axis[i]));
    dot.setAttribute('cy',py(values[0]));
    after.setAttribute('display',values.length===2?'inline':'none');
    if(values.length===2){
      after.setAttribute('cx',x(axis[i]));
      after.setAttribute('cy',py(values[1]));
    }
  };
  plot.onpointermove=e=>{
    if(cursor.disabled)return;
    const px=(e.clientX-plot.getBoundingClientRect().left)*510/plot.clientWidth;
    cursor.value=Math.round((px-54)/440*(axis.length-1));
    cursor.oninput();
  };
  cursor.oninput();
}
function render(){ranking();detail();tone();gradeTable()}
status.dataset.step='preparing comparison controls';
$('round').textContent=valid?'Finalists':'Candidates';
for(const [role,title] of [['best','Lowest eligible loss'],['balanced','Balanced choice'],['simplest','Simplest eligible'],
                           ['tone','Tone choice']]){
  const selectedTone=role==='tone',key=selectedTone?d.tone&&d.tone.code:d.recommendations[role];
  const button=add($('picks'),'button');
  add(button,'small',title+' · 256 holdout');
  if(!key){add(button,'strong','No eligible model');button.disabled=true;continue}
  const model=models[key];
  add(button,'strong',selectedTone?method(key):pct(model.quality.holdout.joint));
  add(button,'span',name(key)+' · '+(selectedTone?(d.tone.cells?num(d.tone.cells)+' cells':'Analytic inverse'):
    method(key)+' · '+controls(model)+' sliders'));
  button.dataset.code=key;
  button.onclick=()=>pick(key);
}
for(const [family,choice] of Object.entries(d.families)){
  const label=family==='exact'?'spline':'integrated';
  const button=add($('compare'),'button',choice.balanced?'Balanced '+label:'No eligible '+label);
  if(choice.balanced)button.onclick=()=>pick(choice.balanced);
  else button.disabled=true;
}
for(const item of $('filter').options){
  item.disabled=!!item.value&&!codes.some(k=>[models[k].design.implementation,models[k].design.tone_family].includes(item.value));
}
for(const [key,label] of Object.entries(costLabels))$('view').add(new Option(label,key));
for(const p of d.parts)$('part').add(new Option(charts[p],p));
for(const g of grades)$('grade').add(new Option(gradeName(g),g));
for(const [mirror,source] of [['errorPair','pair'],['warpGrade','grade']]){
  for(const item of $(source).options)$(mirror).add(item.cloneNode(true));
  $(mirror).onchange=()=>{$(source).value=$(mirror).value;gradeTable()};
}
for(const c of d.warp_series)$('curve').add(new Option(c,c));
if(d.axis){$('cursor').max=d.axis.length-1;$('cursor').value=Math.floor(d.axis.length/2)}
setupTone();
$('toneAxes').onchange=$('toneRange').onchange=fittedTone;
$('part').onchange=$('view').onchange=$('sort').onchange=render;
$('filter').onchange=()=>pick(show(code)?code:codes.find(show));
$('pair').onchange=$('grade').onchange=$('curve').onchange=gradeTable;
$('baseline').onclick=()=>pick(ref);
status.dataset.step='drawing the comparison';
// Lay out the SVG at its real width before swapping out the static view.
$('explorer').style.visibility='hidden';
$('explorer').hidden=false;
render();
if(window.ResizeObserver){
  let width=$('toneLayout').clientWidth;
  new ResizeObserver(()=>{
    if(width===$('toneLayout').clientWidth)return;
    width=$('toneLayout').clientWidth;
    fittedTone();
  }).observe($('toneLayout'));
}else window.addEventListener('resize',fittedTone);
$('explorer').style.visibility='';
$('preview').hidden=true;
status.hidden=true;
}catch(error){
  $('explorer').hidden=true;
  status.textContent='The interactive comparison stopped while '+status.dataset.step+'. '+error.message;
}
})();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--curves", type=Path, required=True)
    for tool in ("node", "npm", "browser", "libs", "fonts"):
        parser.add_argument("--" + tool, type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = html(json.loads(args.report.read_text(encoding="utf-8")),
                  json.loads(args.curves.read_text(encoding="utf-8")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    page = balance_snapshot.render(report, node=args.node, npm=args.npm, browser=args.browser,
                                   libs=args.libs, fonts=args.fonts)
    (args.output_dir / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
