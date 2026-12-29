"""Explore B18 shoulder controls and matched fits around the ACES input clamp."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import aces, ap1_guard, appearance, b16_capacity as cap, b16_view, b16_spec, chart


LABELS = {
    "original": "B16 Original", "power": "Power", "pivot": "Pivot", "tail": "Tail",
    "full": "Full Strength", "off": "Bypass",
}


def payload(study):
    order = [(p["grade"], p["weight"]) for p in study["models"]["original"]["pairs"]]
    if len(order) != 14 or len(set(order)) != len(order):
        raise ValueError("Expected 14 paired B18 examples")
    models = []
    for key, label in LABELS.items():
        model = study["models"][key]
        pairs = {(p["grade"], p["weight"]): p for p in model["pairs"]}
        if pairs.keys() != set(order) or len(model["pairs"]) != len(order):
            raise ValueError(f"Unmatched B18 examples for {key}")
        rows = [{field: pairs[p][field] for field in ("holdout", "validation", "output")} for p in order]
        item = dict(key=key, label=label, summary=model["summary"], diff=model["vs_baseline"], rows=rows)
        if "vs_neutral" in model:
            item.update(frozen=model["frozen_vs_baseline"], neutral=model["vs_neutral"])
        if key in study["zero_starts"]:
            trial = study["zero_starts"][key]
            item["zero"] = {k: trial[k] for k in ("enabled", "vs_off", "vs_zero_original")}
        models.append(item)

    # For each whole-degree hue the opened chart is affine in chroma.
    # Export the model's actual directions rather than a second eccentricity law.
    angle = np.deg2rad(np.arange(361))
    rays = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    direction = appearance.response_from_ja_ab(np.zeros_like(angle), rays, chart.AW)
    checks = []
    for hue, j, u in [(0, 100, .7), (32, 80, 1.9), (131, 2, 3.), (225, 300, 2.), (360, 100, 0.)]:
        radius = cap.capacity(hue, j) * u
        q = np.array([[j, *(rays[hue] * radius)]])
        rgb = ap1_guard.reference_decode(chart.reference_close(q))[0]
        checks.append([hue, j, u, rgb.tolist()])
    b = study["bypass"]
    bypass = dict(chosen=b["chosen_off"], negative=b["negative_contribution"],
                  fixed=b["fixed_vs_b16"], selected=b["selected_vs_off"])
    return dict(models=models, order=order, budget=study["budget"], penalty=study["penalty"], bypass=bypass,
                aw=chart.AW, fl=chart.FL, gamma=chart.GAMMA, anchor=b16_spec.LOCATIONS[5],
                curves=[cap.tables()[cap.GAMUTS.index("ap1")].tolist()], checks=checks,
                rays=direction.tolist(), matrix=chart.CONES_TO_AP1.tolist(), peak=float(aces._profile().input_peak))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    data = payload(json.loads(args.study.read_text()))
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "index.html").write_text(HTML.replace("__DATA__", encoded), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>B18 · Shoulder shape with adjustable Strength</title>
<style>
""" + b16_view.STYLES + r"""
:root{--original:#61dfbb;--power:#ffb476;--pivot:#b1afff;--tail:#ff95b3;--full:#b2c5d1;--off:#b2c5d1}
header{margin-bottom:17px}
h1{font-size:clamp(30px,4vw,42px)}
header p{max-width:92ch}
main{max-width:1290px}
#workbench{scroll-margin-top:10px}
.controls{display:grid;grid-template-columns:auto repeat(4,minmax(0,1fr));gap:14px 26px;align-items:center}
.controls>*{min-width:0}
.controls label,.probe label{font-weight:500;font-size:14px}
.controls output,.probe output{color:var(--original)}
.controls input,.probe input{display:block}
.controls .line,.probe .line{gap:2px}
.duo{grid-template-columns:minmax(0,1.18fr) minmax(0,1fr)}
.panel h3{margin:0}
.chart{display:flex;flex-direction:column;gap:8px}
.chart svg{touch-action:none;user-select:none;cursor:crosshair}
.chart .line{font-size:13px;color:var(--muted)}
.chart figcaption{margin-top:auto}
.chart .emph{font-weight:600}
#shoulder [data-handle]{cursor:grab}
#shoulder g text{paint-order:stroke;stroke:var(--panel);stroke-width:3px;fill:var(--fg)}
#shoulder g:hover circle:first-child{fill-opacity:.6}
#focus{display:flex;gap:6px;flex-wrap:wrap}
#focus button{padding:3px 7px;background:none;border-color:transparent}
#focus button[aria-pressed=true]{background:#ffffff0a;border-color:#50626e}
#focus button:focus-visible{outline-offset:1px}
.probe{display:grid;grid-template-columns:1fr 1fr 1.3fr;gap:15px;margin:10px 0}
.probe label{font-size:13px}
.probe output{font-size:13px}
#lightness{margin:12px 0 7px}
#lightness tr.selected{background:#ffffff09}
#lightness td:first-child,#lightness th:first-child,#channels td:first-child,#channels th:first-child{padding-left:6px}
#lightness td,#lightness th,#channels td,#channels th{padding-top:7px;padding-bottom:7px}
#channels{margin:7px 0}
#channels td{font-size:14px}
#channels .swatch{margin-right:3px}
#clip{margin-top:16px}
#clip small{font-size:12px}
#clip .line{gap:4px}
#clip h3 span{font-size:15px}
#clipNote{font-size:13px}
#shapeNote{min-height:2.9em}
.results>p{max-width:105ch}
.results td,.results th{padding:8px 9px}
.results td:first-child,.results th:first-child{padding-left:0}
.results td:last-child,.results th:last-child{padding-right:0}
.sub{font-size:13px;color:var(--muted)}
@media(max-width:1040px){
 .duo{grid-template-columns:1fr 1fr}
 .probe{gap:10px}
 .controls{gap:14px}
 .probe label,.probe output{font-size:12px}
 .duo td,.duo th{font-size:12px;padding:6px 4px}
}
@media(max-width:830px){
 .duo{grid-template-columns:1fr}
 .chart svg{max-width:575px;margin:0 auto}
 .controls{grid-template-columns:1fr 1fr}
 .controls>button{grid-column:1/-1;justify-self:start}
 .controls{gap:8px 20px}
 .duo td,.duo th{font-size:13px}
}
@media(max-width:460px){
 .probe{grid-template-columns:1fr 1fr}
 .probe>div:last-child{grid-column:1/-1}
 .duo td,.duo th,#channels td{font-size:12px}
 .chart svg text{font-size:15px}
 .controls label,.controls output{font-size:13px}
 #focus button{padding:3px 5px}
 #focus{gap:3px}
}
</style>
</head>
<body>
<main>
<header>
 <div class="tag">Perceptual Grade &nbsp; / &nbsp; T17 &nbsp; / &nbsp; B18</div>
 <h1>Shoulder shape with adjustable Strength</h1>
 <p>Compare three ways to shape the B16 shoulder. All four curves share the same Knee, Strength and Original
 Lightness response. At Shape zero, they coincide.</p>
</header>
<section id="workbench" aria-label="Interactive B18 shoulder comparison">
 <div class="panel controls">
   <button id="reset">Reset example</button>
   <div><div class="line"><label for="strength">Strength</label><output for="strength"></output></div>
     <input type="range" id="strength" min="0" max="1" step=".001" value=".72"></div>
   <div><div class="line"><label for="knee">Knee</label><output for="knee"></output></div>
     <input type="range" id="knee" min="0" max=".99999" step=".00001" value=".55"></div>
   <div><div class="line"><label for="shape">Shape</label><output for="shape"></output></div>
     <input type="range" id="shape" min="-1" max="1" step=".001" value=".75"></div>
   <div><div class="line"><label for="density">Density</label><output for="density"></output></div>
     <input type="range" id="density" min="-1" max="1" step=".001" value=".45"></div>
 </div>
 <div class="duo">
  <figure class="panel chart">
   <div class="line"><h3>Before ACES</h3><div id="focus" aria-label="Highlight a shoulder"></div></div>
   <svg id="shoulder" viewBox="0 0 550 246" role="img" aria-label="Output as a fraction of AP1 capacity, by input"></svg>
   <div class="line"><span>Difference from B16</span><span>Percentage points</span></div>
   <svg id="delta" viewBox="0 0 550 130" role="img" aria-label="Difference in percentage points relative to the B16 shoulder"></svg>
   <figcaption id="shapeNote"></figcaption>
  </figure>
  <div class="panel">
   <div class="line"><h3>One color through Output</h3><small>ACEScg · AP1</small></div>
   <div class="probe">
    <div><div class="line"><label for="hue">Hue</label><output for="hue"></output></div>
     <input type="range" id="hue" min="0" max="360" value="32"></div>
    <div><div class="line"><label for="light">J<sub>A</sub></label><output for="light"></output></div>
     <input type="range" id="light" min="1" max="300" value="100"></div>
    <div><div class="line"><label for="ratio">Gamut used</label><output for="ratio"></output></div>
     <input type="range" id="ratio" min="0" max="3" step=".001" value="1.65"></div>
   </div>
   <small>Drag across either plot to sample a color. Drag the knee marker to move the start of compression.</small>
   <div class="scroll"><table id="lightness"><thead><tr><th>Curve</th><th>Lightness</th><th>Chroma</th>
    <th>Gamut used</th></tr></thead><tbody id="samples"></tbody></table></div>
   <div id="clip">
    <div class="line"><h3>ACES input clamp &nbsp;<span id="selected"></span></h3><small>Linear AP1</small></div>
    <div class="scroll"><table id="channels"><thead><tr><th>Channel</th><th>Bypass</th><th>Clamped</th>
     <th>Shoulder</th><th>Clamped</th></tr></thead>
     <tbody id="rgb"></tbody></table></div>
    <p id="clipNote"></p>
   </div>
  </div>
 </div>
</section>
<section class="results">
 <div class="tag">Seven ACES looks &nbsp; / &nbsp; Two weightings</div>
 <h2>What changed in the short fits?</h2>
 <p id="method"></p>
 <div class="panel">
  <div class="scroll"><table><thead><tr><th>Shoulder</th><th>Photo holdout</th><th>Uniform holdout</th>
  <th>All holdouts</th><th>Independent</th><th>Holdout wins</th><th>Negative AP1</th><th>Shape RMS</th><th>Limit hits</th></tr></thead>
  <tbody id="scores"></tbody></table></div>
  <small>Loss changes are averages of paired percentages against B16 Original. Lower is better.
   Negative AP1 counts pixels with any negative channel before the ACES input clamp. Limit hits count active sliders at a non-default endpoint.</small>
  <small id="sensitivity"></small>
 </div>
 <h2>What if I switch compression off on an existing B16 grade?</h2>
 <p id="frozenGrade"></p>
 <p id="choice"></p>
 <h2>How much does Shape do on its own?</h2>
 <p>Freeze each B16 edit and choose just Shape from nine positions using training loss.
 The last two columns take the opposite approach. They compare each fully refitted edit with
 the same edit at Shape zero.</p>
 <div class="panel scroll"><table><thead><tr><th>Shoulder</th><th>Frozen holdout</th>
  <th>Frozen independent</th><th>Refit vs zero · holdout</th><th>Refit vs zero · independent</th></tr></thead>
  <tbody id="isolated"></tbody></table></div>
 <h2>What if Strength starts at zero?</h2>
 <p>Each fit can now turn compression on from bypass. The first comparison holds Strength at zero
 in the reference fit. The second gives B16 the same starting point and lets it adjust Strength.</p>
 <div class="panel scroll"><table><thead><tr><th>Shoulder</th><th>Enabled</th>
  <th>Holdout vs bypass</th><th>Independent vs bypass</th><th>Holdout vs B16</th><th>Independent vs B16</th></tr></thead>
  <tbody id="zero"></tbody></table></div>
</section>
<section class="results">
 <div class="line picker"><h2>Inspect a fitted shoulder</h2><select id="pair" aria-label="Look and weighting"></select></div>
 <p>Load the fitted Output sliders for one look. The plots compare those settings across all four curves.
 Scores below include each model’s own fitted Grade.</p>
 <p id="pairChange"></p>
 <div class="panel scroll"><table><thead><tr><th>Shoulder</th><th>Strength</th><th>Knee</th><th>Shape</th><th>Density</th>
 <th>Holdout loss</th><th>Independent loss</th><th>Output</th></tr></thead>
 <tbody id="example"></tbody></table></div>
</section>
<footer>Perceptual Grade &nbsp; / &nbsp; T17 Output &nbsp; · &nbsp; B18 &nbsp; · &nbsp; 203-nit reference white</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
""" + b16_view.COMMON + b16_view.BOUNDARY + b16_view.PLOT_HELPERS + r"""
const value=id=>+get(id).value, pct=(x,n=1)=>fmt(100*x,n)+'%';
const series=models.slice(0,4);
const notes={
 original:'B16 Original always uses the half-power shoulder. At full Strength the curve approaches 100% of capacity. Partial Strength leaves some excess chroma.',
 power:'Positive Shape raises the power, keeping more chroma above the knee. The effect extends to both sides of the 100% input line.',
 pivot:'Positive Shape keeps more chroma below 100% input and less above. The value at 100% input stays fixed.',
 tail:'Positive Shape lets extreme colors keep more chroma. The Tail curve follows B16 exactly through 100% input.'
};
let focusKey='power';
function output(u,key,{s,k,z}){
 if(!s || u<=k)return u;
 const x=(u-k)/(1-k), outside=x>1;
 let y=outside?1/x:x;
 if(key==='tail' && outside)y/=1+z*(.75-.15*z)*(1-y)**3;
 let p=key==='power'?.5*2**(2*z):.5, terms=y**p;
 if(key==='pivot'){
   p=1;
   terms=2*y**(.5+(outside?-.25:.25)*z)+y;
 }
 const retained=Math.min(u-k,1-k)*Math.exp(-Math.log1p(terms)/p);
 return (1-s)*u+s*(k+retained);
}
function sample(u,key,opts){
 const {j,h,d,k}=opts, a=data.anchor, v=output(u,key,opts);
 const axis=(j<a?2*a-a*a/j:j)+.9*d/Math.max(.45,k)*(v-u)*boundary(0,h,j);
 const level=!d||u===v?j:axis<a?a*a/(2*a-axis):axis;
 return {level,chroma:v*boundary(0,h,level),usage:v};
}
function ap1(h,{level,chroma}){
 const neutral=data.aw/3.05*(level/100)**(1/data.gamma);
 const [r,g,b]=data.rays[h].map(delta=>{
   const response=neutral+delta*chroma, x=Math.abs(response);
   const p=x>200?27.13*(x/100-1):27.13*x/(400-x);
   return Math.sign(response)*p**(1/.42)/data.fl;
 });
 return data.matrix.map(row=>g+(r-g)*row[0]+(b-g)*row[2]);
}
const X=u=>54+159*u;
function plots(opts){
 const {u,k,s}=opts;
 const samples=grid(360,t=>3*t).concat([k,u]).sort((a,b)=>a-b);
 const traces=series.map(m=>({...m,values:samples.map(v=>output(v,m.key,opts))}));
 const max=Math.max(1,...traces.map(m=>m.values.at(-1)));
 const top=Math.max(1.25,Math.ceil(max*4)/4);
 const differences=traces.map(m=>m.values.map((v,i)=>100*(v-traces[0].values[i])));
 const range=Math.max(.001,...differences.flat().map(Math.abs));
 const Y=v=>226-202*v/top, D=v=>46-37*v/range;
 let graph=text(5,12,'Gamut used at output','start');
 let detail=text(X(1.5),126,'Gamut used at input');
 for(let y=0;y<=top;y+=top>=2?.5:.25)
   graph+=line(X(0),Y(y),X(3),Y(y),y===1?'#889da7':'#303a41')+text(46,Y(y)+4,pct(y,0),'end');
 for(const y of [-range,0,range])
   detail+=line(X(0),D(y),X(3),D(y),y===0?'#889da7':'#303a41')+text(46,D(y)+4,y?signed(y,range<.1?3:range<1?2:1):'0','end');
 for(let x=0;x<=3;x+=.5){
   const stroke=x===1?'#889da7':'#303a41';
   graph+=line(X(x),Y(0),X(x),Y(top),stroke)+text(X(x),244,pct(x,0));
   detail+=line(X(x),D(-range),X(x),D(range),stroke)+text(X(x),103,pct(x,0));
 }
 graph+=line(X(0),Y(0),X(top),Y(top),'#adbac4','4 5')+line(X(u),Y(0),X(u),Y(top),'#cad3d6','4 4');
 detail+=line(X(u),D(-range),X(u),D(range),'#cad3d6','4 4');
 const focus=traces.findIndex(m=>m.key===focusKey);
 for(const i of [0,1,2,3].filter(i=>i!==focus).concat(focus)){
   const {key,values}=traces[i], color=ink(key), width=i===focus?3:1.6, dash=i?'':'5 4';
   graph+=drawPath(samples.map((v,n)=>[X(v),Y(values[n])]),color,width,dash);
   detail+=drawPath(samples.map((v,n)=>[X(v),D(differences[i][n])]),color,width,dash);
   const v=output(u,key,opts);
   graph+=dot(X(u),Y(v),key,i===focus?5.5:3.8);
   detail+=dot(X(u),D(100*(v-output(u,'original',opts))),key,i===focus?5.5:3.8);
 }
 graph+='<g transform="translate('+X(k)+','+Y(k)+')" data-handle="knee">'+
   '<circle r="13" fill="#fff" fill-opacity=".17"/><circle r="5.5" fill="#fff" stroke="#101417" stroke-width="2"/>'+
   text(-8,-13,'Knee',k<.3?'start':'end')+'</g>';
 get('shoulder').innerHTML=graph;
 get('delta').innerHTML=detail;
 get('shapeNote').textContent=s?notes[focusKey]:'Strength zero bypasses the shoulder and its Density response.';
}
function display(opts){
 const points=[{...input,s:sample(opts.u,'original',{...opts,s:0})},...series.map(m=>({...m,s:sample(opts.u,m.key,opts)}))];
 get('samples').innerHTML=points.map(m=>{
   const {level,chroma,usage}=m.s;
   return '<tr data-key="'+m.key+'" data-usage="'+usage+'" data-level="'+level+'" class="'+(m.key===focusKey?'selected':'')+
     '"><td>'+badge(m)+'</td><td>'+fmt(level,2)+'</td><td>'+fmt(chroma,2)+'</td><td class="'+(usage>1?'over':'')+'">'+pct(usage,2)+'</td></tr>';
 }).join('');
 const model=points.find(m=>m.key===focusKey);
 get('selected').innerHTML=badge(model);
 const clip=v=>Math.max(0,Math.min(data.peak,v));
 const bypass=ap1(opts.h,points[0].s), rgb=ap1(opts.h,model.s);
 const clipped=rgb.map(clip);
 const names=['Red','Green','Blue'];
 const cells=v=>'<td class="'+(v!==clip(v)?'over':'')+'">'+fmt(v,5)+'</td><td>'+fmt(clip(v),5)+'</td>';
 get('rgb').innerHTML=rgb.map((v,i)=>'<tr data-bypass="'+bypass[i]+'" data-raw="'+v+'" data-clipped="'+clipped[i]+'"><td>'+
   names[i]+'</td>'+cells(bypass[i])+cells(v)+'</tr>').join('');
 const changed=values=>values.filter(v=>v!==clip(v)).length;
 get('clipNote').textContent='Clipped channels at bypass '+changed(bypass)+'/3, with the selected shoulder '+changed(rgb)+
   '/3. The ACES view clips each AP1 channel to [0, '+data.peak+'] before rendering. Clipping can shift hue.';
 for(const btn of get('focus').children)btn.setAttribute('aria-pressed',btn.dataset.key===focusKey);
}
function paint(){
 const [s,k,z,d,h,j,u]=['strength','knee','shape','density','hue','light','ratio'].map(value);
 const labels={strength:fmt(s,3),knee:fmt(k,5),shape:signed(z,3),density:signed(d,3),hue:h+'°',light:j,ratio:pct(u)};
 for(const el of document.querySelectorAll('output'))el.value=labels[el.getAttribute('for')];
 plots({s,k,z,d,h,j,u});
 display({s,k,z,d,h,j,u});
}
get('focus').innerHTML=series.map(m=>'<button data-key="'+m.key+'">'+badge(m)+'</button>').join('');
get('focus').onclick=event=>{
 const button=event.target.closest('button');
 if(button){focusKey=button.dataset.key;paint();}
};
for(const el of document.querySelectorAll('input'))el.oninput=paint;
get('reset').onclick=()=>{
 for(const el of document.querySelectorAll('input'))el.value=el.defaultValue;
 focusKey='power';
 paint();
};
for(const plot of [get('shoulder'),get('delta')]){
 let id;
 const adjust=event=>{
   const {x}=new DOMPoint(event.clientX,event.clientY).matrixTransform(plot.getScreenCTM().inverse());
   get(id).value=(x-X(0))/159;
   paint();
 };
 plot.onpointerdown=event=>{
   id=event.target.closest('[data-handle]')?'knee':'ratio';
   plot.setPointerCapture(event.pointerId);
   if(id==='ratio')adjust(event);
 };
 plot.onpointermove=event=>{if(plot.hasPointerCapture(event.pointerId))adjust(event)};
}
function table(id,cell){
 get(id).innerHTML=models.map(m=>'<tr><td>'+badge(m)+'</td>'+
   cell(m).map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
}
const count=object=>Object.values(object).reduce((a,b)=>a+b,0);
const change=v=>signed(v)+'%';
get('method').textContent='Each refit uses '+data.budget[0]+' starts, up to '+data.budget[1]+' iterations per start and a '+
 data.penalty+' Grade travel penalty. Full Strength and Bypass refit B16 at Strength 1 and 0 respectively.';
table('scores',({key,summary:s,diff})=>[
 ...(key==='original'?['—','—','—','—','—']:[change(diff.photo.holdout),change(diff.uniform.holdout),
   '<b>'+change(diff.holdout)+'</b>',change(diff.validation),diff.wins+'/'+diff.count]),
 pct(s.negative/s.retained,3),s.shape_rms==null?'—':fmt(s.shape_rms,6),count(s.endpoints)]);
get('sensitivity').textContent='Shape RMS measures the perceptual response to a 0.10 move. These exploratory fits give a provisional comparison.';
const {fixed,selected,chosen,negative}=data.bypass;
get('frozenGrade').textContent='With all 60 Grade controls unchanged, setting Strength to zero changed holdout error by '+
 change(fixed.holdout)+' and independent error by '+change(fixed.validation)+' ('+fixed.validation_wins+'/14 independent wins). '+
 'Pixels with a negative AP1 channel at bypass contributed '+signed(negative)+' percentage points to the independent change. '+
 'The remaining pixels contributed '+signed(fixed.validation-negative)+' points.';
get('choice').textContent='Choosing between the two refits by penalized training loss picked bypass '+chosen+
 '/14 times. With twice the search budget, this changed holdout error by '+change(selected.holdout)+
 ' and independent error by '+change(selected.validation)+' compared with always fitting at bypass.';
get('isolated').innerHTML=models.filter(m=>m.frozen).map(m=>
  '<tr><td>'+badge(m)+'</td>'+[m.frozen,m.neutral].flatMap(c=>[c.holdout,c.validation])
    .map(x=>'<td>'+signed(x,4)+'%</td>').join('')+'</tr>').join('');
get('zero').innerHTML=models.filter(m=>m.zero).map(m=>
  '<tr><td>'+badge(m)+'</td><td>'+m.zero.enabled+'/14</td>'+[m.zero.vs_off,m.zero.vs_zero_original]
    .flatMap(c=>[c.holdout,c.validation]).map(x=>'<td>'+signed(x,3)+'%</td>').join('')+'</tr>').join('');
for(const [i,[grade,weight]] of order.entries())get('pair').add(new Option(grade+'  ·  '+weight,i));
function showPair(){
 const [grade,weight]=order[value('pair')];
 const match=p=>p.grade===grade&&p.weight===weight;
 const frozen=fixed.pairs.find(match), refit=models.find(m=>m.key==='off').diff.pairs.find(match);
 get('pairChange').textContent='For this look, bypass changes independent error by '+change(frozen.validation)+
   ' with the B16 Grade frozen and '+change(refit.validation)+' after refitting. Both comparisons use B16 Original as the reference.';
 table('example',({rows,key})=>{
   const {output:o,holdout,validation}=rows[value('pair')];
   return [fmt(o.compression_strength,3),key==='off'?'—':fmt(o.compression_knee,5),
     o.compression_shape==null?'—':signed(o.compression_shape,3),key==='off'?'—':signed(o.compression_density,3),
     holdout.toPrecision(5),validation.toPrecision(5),'<button data-key="'+key+'">Load</button>'];
 });
}
get('pair').onchange=showPair;
get('example').onclick=event=>{
 const {key}=event.target.dataset;
 if(!key)return;
 const o=models.find(m=>m.key===key).rows[value('pair')].output;
 get('strength').value=o.compression_strength;
 get('knee').value=o.compression_knee??.65;
 get('shape').value=o.compression_shape??0;
 get('density').value=o.compression_density??0;
 focusKey=notes[key]?key:'original';
 paint();
 get('workbench').scrollIntoView({block:'start'});
};
showPair();
paint();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
