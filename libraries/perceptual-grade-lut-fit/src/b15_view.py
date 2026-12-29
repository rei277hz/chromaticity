"""Generate a self-contained B15 Tone comparison from the placed curves and frozen fits."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, alt_tone, b13_model, b13_report, b15_model


# The first two numbers identify the edited derivative and the lowest movable knot.
CURVES = {
    "B13-T12": ("T12", "Shadows", 1, 1, "#ffbc7a"),
    "B15-T15": ("T15", "Black", 0, 1, "#67e1c5"),
    "B15-T16": ("T16", "Fixed Shadows", 1, 2, "#beabff"),
    "B15-T17": ("T17", "Low Midtones", 1, 1, "#ff8fb7"),
    "B15-T17-matched": ("T17 matched", "Low Midtones", 1, 1, "#7ac5ff"),
}
STEPS = np.arange(-24, 25) / 8.


def _geometry(row, fits):
    """Prepare physical control edits with the same bounds and knots as fitting."""
    baseline = row["code"] == "B13-T12"
    label, pivot, slope, low, color = CURVES[row["code"]]
    if baseline:
        d = b13_model.Design(**row["design"], variant=row["variant"],
                             shared_nits=tuple(map(tuple, row["shared_nits"])))
    else:
        d = b15_model.Design(**row["design"], variant=row["variant"], shadow_j=row.get("shadow_j"))
    target = alt_order_knots.knots(d.locations)[0]

    def prepare(theta):
        if baseline:
            return b13_model.prepare(theta, target, d.variant)
        return b15_model.prepare(theta, target, d.variant, d.shadow_j)

    # Isolate each horizontal edit. The other two sources stay fixed in nits,
    # including when the requested offset would cross a neighboring knot.
    names = [b13_report.name(d, i) for i in range(9, 12)]
    room = b13_report.travel(d, "xyz", d.origin, d.reset)
    lo, hi = d.ev_limits
    down, up = np.array([room[k]["room"] for k in names]).T * (hi - lo)
    offsets = np.clip(STEPS[None, :], -down[:, None], up[:, None])
    edits = (offsets[..., None] * np.eye(3)[:, None]).reshape(-1, 3)
    # The preview stores coefficients, never interpolated pixels or sampled paths.
    # Both contrast controls scale one derivative each, applied in the browser.
    slope_name = d.names()[alt_tone.SHADOW]
    winners = {
        (arm, pair["grade"], pair["weight"]): pair["grade_controls"]
        for arm in ("free", "fixed") for pair in row[arm]["pairs"]
    }
    controls = [winners[k] for k in fits]
    fitted_ev = np.array([[c[k] for k in names] for c in controls])
    theta = np.tile(d.reset, (len(edits) + len(controls), 1))
    theta[:, 9:12] *= np.exp2(np.vstack((edits, fitted_ev)))
    theta[len(edits):, alt_tone.SHADOW] = [c[slope_name] for c in controls]
    theta[len(edits):, alt_tone.FIT] = [c["midtone_contrast"] for c in controls]
    x, y, rates, slopes = map(np.asarray, jax.vmap(prepare)(jnp.asarray(theta)))
    if not all(np.isfinite(a).all() for a in (x, y, rates, slopes)) or np.any(rates <= 0.):
        raise ValueError(f"Invalid B15 curve geometry for {d.key}")
    return dict(label=label, pivot=pivot, slope=slope, low=low, color=color,
                x=x.tolist(), y=y[0].tolist(), rates=rates.tolist(), slopes=slopes.tolist(),
                offsets=offsets.tolist(), ev=fitted_ev.tolist(),
                contrast=[[c[slope_name], c["midtone_contrast"]] for c in controls])


def _data(models):
    base = models["B13-T12"]
    fits = [(arm, pair["grade"], pair["weight"])
            for arm in ("free", "fixed") for pair in base[arm]["pairs"]]
    rows = [_geometry(models[code], fits) for code in CURVES]
    # Keep the paired means and the absolute response measurements together.
    for code, data in zip(CURVES, rows, strict=True):
        model = models[code]
        data["nits"] = model["nits"]
        data["shadow"] = model.get("shadow_nits")
        data["response"] = {}
        for arm in ("free", "fixed"):
            summary = model[arm]["summary"]
            first = model["reset_response"]["low_input"]
            slope = model["reset_response"]["slope"]
            data["response"][arm] = dict(
                overlap=summary["absolute_cosine"][first]["mean"],
                slope=summary["slope_rms"]["mean"], low=summary["low_rms"]["mean"],
                unique=summary["residual_share"]["mean"], lowUnique=summary["low_residual_share"]["mean"],
                near=sum(summary["near"].get(k, 0) + summary["endpoints"].get(k, 0) for k in (first, slope)),
                bend=summary["peak_curvature"]["median"])
        if code != "B13-T12":
            deltas = {}
            for arm in ("free", "fixed"):
                comparison = models[code][arm]["vs_t12"]
                data[arm] = {key: comparison[key] for key in
                             ("holdout", "validation", "wins", "validation_wins", "count")}
                for pair in comparison["pairs"]:
                    deltas[arm, pair["grade"], pair["weight"]] = [pair["holdout"], pair["validation"]]
            data["deltas"] = [deltas[k] for k in fits]
    contrasts = {}
    for arm in ("free", "fixed"):
        matched = models["B15-T17-matched"][arm]["vs_t15"]
        refit = models["B15-T17"][arm]["vs_matched"]
        contrasts[arm] = [[r["holdout"], r["validation"]] for r in (matched, refit)]
    return dict(models=rows, fits=fits, steps=STEPS.tolist(), contrasts=contrasts)


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>B15 · Contrast in the shadows</title>
<style>
:root{color-scheme:dark;--bg:#101419;--panel:#181e25;--rule:#34404b;--fg:#edf3f6;--muted:#aebdca;--accent:#67e1c5}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1210px;margin:auto;padding:36px 24px 64px}
h1,h2,h3,p,figure{margin:0}
h1{font-size:clamp(28px,4vw,44px);letter-spacing:-.04em;line-height:1.15;margin:8px 0 12px}
h2{font-size:21px;letter-spacing:-.02em}
h3{font-size:16px;font-weight:620}
p,small,figcaption{color:var(--muted)}
small,figcaption{font-size:13px}
header p{max-width:78ch;font-size:16px}
.eyebrow{color:var(--accent);font-size:12px;letter-spacing:.12em;font-weight:700;text-transform:uppercase}
.line,.switches,.adjust{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.line{justify-content:space-between}
button,select{font:inherit;font-size:14px;padding:7px 11px;background:#242d36;color:var(--fg);
  border:1px solid var(--rule);border-radius:7px;cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:var(--muted)}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
button:disabled{color:#768594;cursor:default}
button[aria-pressed=true]{color:#10211f;background:var(--accent);border-color:transparent;font-weight:620}
.switches{margin:20px 0 12px}
.switches button[data-model]{color:var(--ink);padding:8px 12px;text-align:left;font-weight:650}
.switches button[data-model][aria-pressed=true]{background:var(--panel);border-color:var(--ink)}
.switches button[aria-pressed=false]{color:var(--muted);opacity:.65}
.switches small{display:block;font-weight:400}
#all{margin-left:auto}
.workbench{display:grid;grid-template-columns:minmax(282px, .82fr) 1fr 1fr;gap:12px}
.card{background:var(--panel);border:1px solid #2c3741;border-radius:12px;min-width:0;padding:16px}
.controls .line{margin-bottom:6px}
.controls #example{width:100%}
fieldset{border:0;padding:0;margin:0;min-width:0}
fieldset[disabled]{display:none}
.jump{margin-top:12px}
.jump button,.jump select{font-size:13px;padding:6px 9px}
#selected{font-size:14px;margin:10px 0;overflow-wrap:anywhere}
#current table{font-size:13px}
.adjust{margin:13px 0 0;gap:7px;flex-wrap:nowrap}
.adjust button{padding:2px 8px;font-size:18px}
.adjust output{font-weight:600;font-size:13px;white-space:nowrap;margin-left:auto}
.adjust label{font-size:14px}
input[type=range]{display:block;width:100%;margin:5px 0 0;accent-color:var(--accent);cursor:pointer}
#axis{font-size:13px;padding:5px 6px}
#example{font-size:13px}
#info{display:block;margin-top:13px}
figure svg{width:100%;display:block;touch-action:pan-y;cursor:crosshair}
svg text{fill:var(--muted);font:12px system-ui,sans-serif}
figure .line{min-height:34px}
figure select{padding:4px 7px;font-size:13px}
#difference{grid-column:2 / -1}
#probe{grid-column:1;grid-row:2}
#probe-value{font-weight:650;color:var(--fg)}
#probe small{display:block;margin-top:12px}
.scroll{overflow-x:auto}
table{width:100%;font-size:14px;text-align:right;white-space:nowrap;border-collapse:collapse}
td,th{padding:10px 9px;border-bottom:1px solid var(--rule)}
th{color:var(--muted);font-size:12px;font-weight:520}
th:first-child,td:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:0}
#probe table{font-size:13px}
#probe th,#probe td{padding-top:7px;padding-bottom:7px}
.fit,.detail{margin-top:26px}
.fit p,.detail p{margin:6px 0 10px}
#paired{margin:12px 0 0;color:var(--fg)}
#effective{font-size:13px;color:var(--muted)}
@media(max-width:1010px){
 .workbench{grid-template-columns:repeat(2,minmax(0,1fr))}
 .controls,#difference,#probe{grid-column:1 / -1;grid-row:auto}
 fieldset{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
 #all{margin-left:0}}
@media(max-width:840px){
 main{padding:20px 12px 40px}
 .workbench,fieldset{display:block}
 .card{margin:10px 0;padding:12px}
 #difference svg{min-height:165px}
 .switches button[data-model]{flex:1 0 30%;padding:6px}
 td,th{padding:8px 6px}}
</style>
</head>
<body><main>
<header>
<div class="eyebrow">Perceptual Grade · B15 · Tone</div>
<h1>Where does contrast change brightness?</h1>
<p>Raise the slope at Black, at Shadows or at Low Midtones. A positive edit can brighten one side
of a knot and darken the other. Compare T15 and the matched T17 to hold the landmarks fixed.</p>
</header>
<nav class="switches" id="models" aria-label="Show curves by control location">
<button id="all">Show all</button><button id="matched">T15 vs T17 matched</button>
</nav>
<section class="workbench">
<div class="card controls">
<div class="line"><h3>Tone edits</h3><button id="reset">Reset</button></div>
<select id="example" aria-label="Equal edits or fitted settings"><option value="-1">Equal edits</option></select>
<div class="jump">
<small id="jump-label">Holdout examples vs T12</small>
<div class="line"><select id="candidate" aria-label="Curve for best and worst examples"></select>
<button id="best">Best</button><button id="worst">Worst</button></div>
</div>
<div id="current" hidden><p id="selected"></p>
<div class="scroll"><table><thead><tr><th>vs T12</th><th>Holdout</th><th>Independent</th></tr></thead>
<tbody id="changes"></tbody></table></div></div>
<fieldset id="controls">
<div>
<div class="adjust"><label for="first">Low slope</label><output id="first-v" for="first"></output>
<button data-step="-1" aria-label="Decrease low slope">−</button><button data-step="1" aria-label="Increase low slope">+</button></div>
<input type="range" id="first" min="-3" max="3" step=".125" value="1">
</div>
<div>
<div class="adjust">
<select id="axis" aria-label="Input control"><option value="0">Low input</option>
<option value="1">Midtones</option><option value="2">Highlights</option></select>
<output id="shift-v" for="shift"></output>
<button data-step="-1" aria-label="Decrease input EV">−</button><button data-step="1" aria-label="Increase input EV">+</button></div>
<input type="range" id="shift" min="-3" max="3" step=".125" value="0" aria-label="Input EV">
</div>
<div>
<div class="adjust"><label for="middle">Midtone Contrast</label><output id="middle-v" for="middle"></output>
<button data-step="-1" aria-label="Decrease Midtone Contrast">−</button><button data-step="1" aria-label="Increase Midtone Contrast">+</button></div>
<input type="range" id="middle" min="-3" max="3" step=".125" value="0">
</div>
</fieldset>
<small id="info"></small>
</div>
<figure class="card">
<div class="line"><h3>Output · low range</h3>
<select id="zoom" aria-label="Low brightness range"><option>4</option><option>8</option>
<option selected>20</option><option>40</option><option>80</option></select></div>
<svg id="low" role="img" aria-label="Magnified Tone curve near Black"></svg>
<figcaption>Dots mark knots. Each diamond marks the slope control.</figcaption>
</figure>
<figure class="card">
<div class="line"><h3>Output · full curve</h3></div>
<svg id="full" role="img" aria-label="Output versus input H–K brightness"></svg>
<figcaption>The dashed diagonal preserves brightness. White stays at 100 (203 nits).</figcaption>
</figure>
<figure class="card" id="difference">
<div class="line"><h3>Brightness change</h3>
<select id="range" aria-label="Change plot range"><option value="low">Low range</option><option value="full">Full range</option></select></div>
<svg id="delta" role="img" aria-label="Output minus input H–K brightness"></svg>
<figcaption>Above zero is lighter. Below zero is darker. The vertical scale follows the visible curves.</figcaption>
</figure>
<div class="card" id="probe">
<div class="line"><h3>Input brightness</h3><output id="probe-value" for="cursor"></output></div>
<input type="range" min="0" max="100" step=".01" value="3" id="cursor" aria-label="Probe input brightness">
<div class="scroll"><table><thead><tr><th>Curve</th><th>Output</th><th>Change</th><th>Slope</th></tr></thead>
<tbody id="values"></tbody></table></div>
<small>Point at any plot or move the probe. All axes use H–K brightness in J units.
The slope is the local rate of change of output with input.</small>
</div>
</section>
<section class="detail">
<h2>Landmarks and edits</h2>
<p>Each input is measured in stops from its own destination. T16 has an additional fixed Shadows knot.
T17 matched uses the destinations fitted for T15.</p>
<div class="scroll"><table><thead><tr><th>Curve</th><th>Slope at</th><th>Slope edit</th>
<th>Low input → output</th><th>Midtones</th><th>Highlights</th><th>Low EV</th><th>Mid EV</th><th>High EV</th>
<th>Midtone Contrast</th></tr></thead><tbody id="landmarks"></tbody></table></div>
<p id="effective"></p>
</section>
<section class="fit">
<div class="line"><h2>Full Grade fits against T12</h2>
<select id="arm" aria-label="Output Transition"><option value="free">Free Transition</option>
<option value="fixed">Fixed Transition</option></select></div>
<p id="basis"></p>
<div class="scroll"><table><thead><tr><th>Curve</th><th>Holdout error</th><th>Independent error</th>
<th>Holdout wins</th><th>Independent wins</th></tr></thead><tbody id="results"></tbody></table></div>
<p id="paired"></p>
</section>
<section class="detail">
<h2>How distinct are the low controls?</h2>
<p id="response-arm"></p>
<div class="scroll"><table><thead><tr><th>Curve</th><th>Overlap</th><th>Slope RMS</th>
<th>Input RMS</th><th>Unique slope</th><th>Unique input</th><th>Within 5% of limit</th><th>Peak bend</th>
</tr></thead><tbody id="responses"></tbody></table></div>
<p>Overlap is the absolute cosine between the two responses. At 1 they have the same shape up to
scale and sign. RMS measures the brightness change per stop. Each unique fraction measures how
much of that control’s squared response remains after accounting for its partner, Midtone Contrast,
Input Midtones and Black Level. The count covers both low controls. Peak bend is the median of
each fitted Tone curve’s maximum sampled curvature below Midtones. Higher values mean tighter bends.</p>
<h2>Fitted destinations in nits</h2>
<p>White stays at 203 nits. Only T12 allows the Shadows input to move independently.</p>
<div class="scroll"><table><thead><tr><th>Curve</th><th>Shadows</th><th>Low Midtones</th>
<th>Midtones</th><th>Highlights</th></tr></thead><tbody id="positions"></tbody></table></div>
</section>
</main>
<script>
"use strict";
const data = {{data}};
const $ = id => document.getElementById(id);
const num = id => Number($(id).value);
const signed = (v,n=2) => (v > 0 ? "+" : "") + v.toFixed(n);
const pct = v => signed(v) + "%";
const fmt = v => Number(v.toPrecision(4)).toString();
const active = new Set(data.models);
const buttons = new Map();
for (const [i,m] of data.models.entries()){
  if (i) $("candidate").add(new Option(m.label,i));
  const b = document.createElement("button");
  b.dataset.model = i;
  b.style.setProperty("--ink",m.color);
  b.textContent = m.label;
  const detail = document.createElement("small");
  detail.textContent = m.pivot;
  b.append(detail);
  b.onclick = () => {
    if (active.has(m)) active.delete(m); else active.add(m);
    if (!active.size) active.add(m);
    draw();
  };
  $("models").insertBefore(b,$("all"));
  buttons.set(m,b);
}
for (const [i,[arm,look,weight]] of data.fits.entries()){
  $("example").add(new Option(look+" · "+weight+" · "+arm+" Transition", i));
}

// Evaluate the native rational quadratic and its derivative. Outside the final
// knot the fitted curve continues along its last tangent.
function sample(c,h){
  const {x,y,rates,slopes} = c;
  const end = x.length-1;
  if (h >= x[end]) return [y[end] + (h-x[end])*slopes[end], slopes[end]];
  let i = 0;
  while (h >= x[i+1]) i++;
  const t = (h-x[i])/(x[i+1]-x[i]), u = 1-t, cross = t*u;
  const s = rates[i], l = slopes[i], r = slopes[i+1];
  const d = s + (l+r-2*s)*cross;
  const out = y[i] + (y[i+1]-y[i]) * (s*t*t+l*cross)/d;
  return [out, s*s*(r*t*t + 2*s*cross + l*u*u)/(d*d)];
}
function curve(m){
  const fit = num("example"), axis = num("axis"), step = data.steps.indexOf(num("shift"));
  const id = fit < 0 ? axis*data.steps.length + step : 3*data.steps.length + fit;
  const x = m.x[id], slopes = m.slopes[id].slice();
  const ev = [0,0,0], contrast = [num("first"),num("middle")];
  if (fit < 0){
    ev[axis] = m.offsets[axis][step];
    slopes[m.slope] *= 2**contrast[0];
    slopes[x.length-3] *= 2**contrast[1];
  }
  return {...m, x, slopes, rates:m.rates[id], ev:fit < 0 ? ev : m.ev[fit],
          contrast:fit < 0 ? contrast : m.contrast[fit]};
}

let visible = [], plots = [];
function trace(c,limit){
  // Cluster samples at both ends of every interval, including very short ones.
  const end = [...c.x.filter(h => h < limit),limit];
  const points = [];
  for (let j=1;j<end.length;j++){
    const a = end[j-1], width = end[j]-a;
    for (let k=0;k<128;k++){
      const x = a + width*(.5-.5*Math.cos(Math.PI*k/128));
      points.push([x,sample(c,x)[0]]);
    }
  }
  return [...points,[limit,sample(c,limit)[0]]];
}
function plot(id,limit){
  const svg = $(id), delta = id === "delta";
  const w = delta ? Math.max(325,svg.clientWidth || 630) : 368;
  const h = delta ? 208 : 368;
  const left = delta ? 57 : 41, right = w-17, top = 12, bottom = h-46;
  const lines = visible.map(c => trace(c,limit));
  const span = delta ? Math.max(.001,...lines.flatMap(line => line.map(([a,b])=>Math.abs(b-a)))) : limit;
  const X = v => left + (right-left)*v/limit;
  const Y = v => bottom - (bottom-top)*(delta ? .5+.5*v/span : v/span);
  const clip = "window-"+id;
  svg.setAttribute("viewBox","0 0 "+w+" "+h);
  const defs = '<defs><clipPath id="'+clip+'"><rect x="'+left+'" y="'+top+'" width="'+(right-left)+
    '" height="'+(bottom-top)+'"/></clipPath></defs>';
  const output = [defs];
  for (let j=0;j<=4;j++){
    const a = limit*j/4, b = span*(delta ? j/2-1 : j/4);
    output.push('<path stroke="#34414c" d="M'+X(a)+' '+top+'V'+bottom+' M'+left+' '+Y(b)+'H'+right+'"/>',
      '<text x="'+X(a)+'" y="'+(bottom+19)+'" text-anchor="middle">'+fmt(a)+'</text>',
      '<text x="'+(left-7)+'" y="'+(Y(b)+4)+'" text-anchor="end">'+fmt(b)+'</text>');
  }
  output.push('<text x="'+(left+right)/2+'" y="'+(h-4)+'" text-anchor="middle">Input brightness</text>',
    '<path stroke="#92a2b0" stroke-dasharray="4 5" d="M'+left+' '+Y(0)+'L'+right+' '+Y(delta?0:limit)+'"/>',
    '<g clip-path="url(#'+clip+')">');
  for (const [i,c] of visible.entries()){
    const path = lines[i].map(([a,b]) => X(a).toFixed(2)+","+Y(delta?b-a:b).toFixed(2)).join(" ");
    output.push('<polyline fill="none" points="'+path+'" stroke="'+c.color+'" stroke-width="2.4" '+
      (c.slope===0 ? 'stroke-dasharray="8 3"' : '')+' stroke-linejoin="round"/>');
  }
  output.push('</g>');
  if (!delta){
    for (const c of visible) for (const [i,x] of c.x.entries()){
      if (x>limit || c.y[i]>limit) continue;
      const attrs = ' transform="translate('+X(x)+' '+Y(c.y[i])+')" fill="'+c.color+'" stroke="#13191f"';
      output.push(i===c.slope ? '<path'+attrs+' d="M0 -6L6 0L0 6L-6 0Z"/>' :
        '<circle'+attrs+' r="3.4"/>');
    }
  }
  output.push('<g id="probe-'+id+'" pointer-events="none"></g>');
  svg.innerHTML = output.join("");
  svg.onpointermove = svg.onpointerdown = event => {
    const p = new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    $("cursor").value = Math.max(0, Math.min(1,(p.x-left)/(right-left)))*limit;
    probe();
  };
  return {id,delta,limit,X,Y,span,top,bottom};
}
function label(c){
  return '<td style="color:'+c.color+'">'+c.label+'</td>';
}
function probe(){
  const x = num("cursor");
  $("probe-value").value = x.toFixed(2);
  const rows = visible.map(c=>[c,...sample(c,x)]);
  $("values").innerHTML = rows.map(([c,y,slope]) => '<tr>'+label(c)+'<td>'+y.toFixed(3)+
    '</td><td>'+signed(y-x,3)+'</td><td>'+slope.toFixed(3)+'</td></tr>').join("");
  for (const {id,limit,delta,X,Y,span,top,bottom} of plots){
    const px = X(x), target = $("probe-"+id);
    if (x>limit){ target.innerHTML=""; continue; }
    let content = '<path stroke="#c9d5df" stroke-opacity=".6" d="M'+px+' '+top+'V'+bottom+'"/>';
    for (const [c,y] of rows){
      const v = delta ? y-x : y;
      if (Math.abs(v)<=span) content += '<circle cx="'+px+'" cy="'+Y(v)+'" r="4" fill="'+c.color+'" stroke="#101419"/>';
    }
    target.innerHTML = content;
  }
}
function scores(){
  const arm = $("arm").value;
  $("jump-label").textContent = "Holdout vs T12 · "+arm+" Transition";
  $("basis").textContent = "Mean paired error changes against T12 refitted with the same two starting edits. Negative values favor the candidate. "+
    (arm==="free" ? "Nine looks, each with photo and uniform weights." :
    "Seven display looks, each with photo and uniform weights. Transition stays at one.")+
    " The controls above only edit the Tone preview.";
  $("results").innerHTML = data.models.slice(1).map(m => {
    const r = m[arm];
    return '<tr>'+label(m)+'<td>'+pct(r.holdout)+'</td><td>'+pct(r.validation)+'</td><td>'+
      r.wins+' / '+r.count+'</td><td>'+r.validation_wins+' / '+r.count+'</td></tr>';
  }).join("");
  const [same,placed] = data.contrasts[arm];
  $("paired").textContent = "Moving the slope from Black to Low Midtones at T15 landmarks changed holdout error by "+
    pct(same[0])+" and independent error by "+pct(same[1])+". Refitting T17’s landmarks changed those errors by "+
    pct(placed[0])+" and "+pct(placed[1])+" relative to matched T17.";
  $("response-arm").textContent = "Mean local responses on a neutral ramp after Tone and Black Level, "+
    (arm==="free" ? "18 fits with free Transition." : "14 fits with fixed Transition.");
  $("responses").innerHTML = data.models.map(m=>{
    const r=m.response[arm];
    return "<tr>"+label(m)+[r.overlap.toFixed(3),r.slope.toFixed(2),r.low.toFixed(2),
      (r.unique*100).toFixed(1)+"%",(r.lowUnique*100).toFixed(1)+"%",r.near,r.bend.toFixed(1)]
      .map(x=>"<td>"+x+"</td>").join("")+"</tr>";
  }).join("");
  $("positions").innerHTML = data.models.map((m,i)=>{
    const [first,mid,high] = m.nits;
    return "<tr>"+label(m)+[i===0?first:m.shadow,i===0?null:first,mid,high]
      .map(x=>"<td>"+(x===null?"—":fmt(x))+"</td>").join("")+"</tr>";
  }).join("");
}
function draw(){
  const fit = num("example"), axis = num("axis");
  for (const [m,b] of buttons) b.setAttribute("aria-pressed",active.has(m));
  $("controls").disabled = fit>=0;
  $("current").hidden = fit<0;
  if (fit>=0){
    $("selected").textContent = $("example").selectedOptions[0].text;
    $("changes").innerHTML = data.models.slice(1).map(m => '<tr>'+label(m)+
      m.deltas[fit].map(err=>'<td>'+pct(err)+'</td>').join("")+'</tr>').join("");
  }
  for (const name of ["first","shift","middle"]){
    const slider = $(name);
    $(name+"-v").value = fit>=0 ? "—" : signed(num(name),3).replace(/0$/,"") + (name==="shift" ? " EV" : "");
    for (const b of slider.parentElement.querySelectorAll("button")){
      b.disabled = Number(b.dataset.step)<0 ? num(name)<=Number(slider.min) : num(name)>=Number(slider.max);
    }
  }
  $("info").textContent = fit < 0 ?
    "Slope edits are in stops. Each +1 doubles the tangent. Choose one input to move. Low input moves Shadows on T12 and Low Midtones on B15." :
    "Each curve uses its own fitted Tone settings. Black Level and other Grade stages are excluded. Return to Equal edits to adjust the controls.";
  visible = data.models.filter(m=>active.has(m)).map(curve);
  const peak = Math.max(...visible.map(c=>Math.max(c.x.at(-1),c.y.at(-1))));
  const full = Math.ceil(peak/20)*20, zoom = num("zoom");
  $("cursor").max = full;
  plots = [plot("low",zoom),plot("full",full),plot("delta",$("range").value==="low" ? zoom : full)];
  $("landmarks").innerHTML = visible.map(c => {
    const pair = i => c.x[i].toFixed(2)+" → "+c.y[i].toFixed(2);
    return '<tr>'+label(c)+'<td>'+c.pivot+" · "+c.x[c.slope].toFixed(2)+'</td><td>'+signed(c.contrast[0])+
      '</td><td>'+pair(c.low)+'</td><td>'+pair(c.low+1)+'</td><td>'+pair(c.low+3)+'</td>'+
      c.ev.map(v=>'<td>'+signed(v,3)+'</td>').join("")+'<td>'+signed(c.contrast[1])+'</td></tr>';
  }).join("");
  const limited = visible.filter(c=>Math.abs(c.ev[axis]-num("shift"))>1e-8).map(c=>c.label);
  $("effective").textContent = fit<0 && limited.length ? "Reached the available input range for "+
    limited.join(", ")+". The table shows the applied offsets." : "";
  probe();
}
for (const slider of $("controls").querySelectorAll("input")){
  slider.oninput = draw;
  for (const b of slider.parentElement.querySelectorAll("button")){
    b.onclick = () => {slider.value = Number(slider.value)+Number(b.dataset.step)*.25; draw();};
  }
}
$("all").onclick = () => {data.models.forEach(m=>active.add(m));draw();};
$("matched").onclick = () => {
  active.clear();
  active.add(data.models[1]);
  active.add(data.models[4]);
  draw();
};
$("reset").onclick = () => {
  for (const id of ["first","shift","middle","axis"]) $(id).value = 0;
  $("example").value = -1;
  draw();
};
$("example").onchange = () => {
  if (num("example")>=0) $("arm").value = data.fits[num("example")][0];
  scores();
  draw();
};
function jump(direction){
  const m = data.models[num("candidate")];
  const fits = data.fits.map((_,i)=>i).filter(i=>data.fits[i][0]===$("arm").value);
  const index = fits.reduce((a,b)=>direction*m.deltas[a][0]<=direction*m.deltas[b][0] ? a : b);
  active.clear();
  active.add(data.models[0]);
  active.add(m);
  $("example").value = index;
  draw();
}
$("best").onclick = () => jump(1);
$("worst").onclick = () => jump(-1);
$("arm").onchange = () => {
  const fit = data.fits[num("example")];
  if (fit) $("example").value = data.fits.findIndex(([a,g,w])=>a===$("arm").value && g===fit[1] && w===fit[2]);
  scores();
  draw();
};
$("cursor").oninput = probe;
for (const id of ["zoom","range","axis"]) $(id).onchange = draw;
window.addEventListener("resize",draw);
scores();
draw();
</script>
</body>
</html>
"""


def page(models):
    payload = json.dumps(_data(models), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return _HTML.replace("{{data}}", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run.pin(0, 4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "index.html").write_text(page(run.read(args.study)["models"]), encoding="utf-8")


if __name__ == "__main__":
    main()
