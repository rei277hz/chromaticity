"""Build a self-contained B16 comparison using the compact Resolve gamut curves."""
import argparse
import json
from pathlib import Path

from . import b16_capacity as cap, b16_model, b16_report, chart


def payload(study, accuracy):
    tables = cap.tables()
    if accuracy["shape"] != list(tables.shape) or accuracy["bytes"] != tables.nbytes:
        raise ValueError("Inconsistent B16 curve dimensions")
    models = []
    order = [(p["grade"], p["weight"]) for p in study["models"]["baseline"]["pairs"]]
    if len(set(order)) != 14 or len(order) != 14:
        raise ValueError("Expected 14 matched T17 fits")
    for key, label in b16_report.LABELS.items():
        data = study["models"][key]
        pairs = {(p["grade"], p["weight"]): p for p in data["pairs"]}
        if set(order) != pairs.keys() or data["design"] != b16_model.design(key).fields():
            raise ValueError(f"Unmatched B16 model {key}")
        rows = [{k: pairs[p][k] for k in ("fit", "holdout", "validation", "output")} for p in order]
        models.append(dict(key=key, label=label, summary=data["summary"], diff=data["vs_baseline"], rows=rows))
    checks = [[i, h, j, float(cap.capacity(h, j, gamut))]
              for i, gamut in enumerate(cap.GAMUTS) for h, j in ((0, 2), (32, 100), (144, 180), (270, 300))]
    return dict(models=models, order=order, curves=tables.tolist(), checks=checks, gamuts=cap.GAMUTS,
                accuracy=accuracy, aw=chart.AW, gamma=chart.GAMMA, anchor=b16_model.design("original").locations[5],
                budget=study["budget"], penalty=study["penalty"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "accuracy", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    data = payload(json.loads(args.study.read_text()), json.loads(args.accuracy.read_text()))
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "index.html").write_text(HTML.replace("__DATA__", encoded), encoding="utf-8")


STYLES = r""":root{
  color-scheme:dark;--bg:#101417;--panel:#181e22;--rule:#303a41;--fg:#ecf1f3;--muted:#a8b6be;
  --baseline:#ffb476;--original:#61dfbb;--shared:#a7aeff;--input:#fbfeff;
}
*{box-sizing:border-box}
body{margin:0;font:15px/1.5 system-ui,sans-serif;color:var(--fg);background:var(--bg);font-variant-numeric:tabular-nums}
main{max-width:1260px;margin:0 auto;padding:34px 30px 52px}
header{margin-bottom:24px}
h1,h2,h3,p,figure{margin:0}
h1{font-size:clamp(30px,4vw,46px);line-height:1.12;letter-spacing:-.045em;font-weight:630;margin:9px 0}
h2{font-size:22px;letter-spacing:-.022em;font-weight:620}
h3{font-size:16px;letter-spacing:-.012em;font-weight:620}
h3 span{font-size:13px;color:var(--muted);font-weight:500}
p,small,figcaption{color:var(--muted)}
p{max-width:94ch}
figcaption,small{display:block;font-size:13px;line-height:1.45}
.tag{color:var(--original);font-size:12px;letter-spacing:.12em;text-transform:uppercase;font-weight:650}
.line{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.swatch{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;background:currentColor}
.button,button,select{color:var(--fg);border:1px solid #41505b;border-radius:6px;background:#222c32;
  padding:6px 10px;font:inherit;font-size:13px;cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:var(--original)}
:focus-visible{outline:2px solid var(--original);outline-offset:3px}
a{color:var(--original)}
.board{display:grid;grid-template-columns:minmax(220px,.84fr) minmax(400px,1.8fr) minmax(300px,1.15fr);gap:14px}
.panel{background:var(--panel);border:1px solid #29343b;border-radius:13px;padding:18px;min-width:0}
.config{display:flex;flex-direction:column;gap:14px}
.config label{font-size:14px;font-weight:500}
output{font-size:14px;font-weight:630;white-space:nowrap}
input[type=range]{margin:0;width:100%;height:23px;cursor:pointer;accent-color:var(--original)}
.rule{border:0;border-top:1px solid var(--rule);width:100%;margin:0}
#reset{padding:3px 9px}
.config small{margin-top:auto}
svg{display:block;width:100%;overflow:visible}
svg text{font:12px system-ui,sans-serif;fill:var(--muted)}
svg path,svg circle{vector-effect:non-scaling-stroke}
#slice{margin:6px 0 0}
.explain{margin-top:9px}
.bounds{display:flex;gap:12px;color:var(--muted);font-size:12px}
.bounds span:before{display:inline-block;vertical-align:middle;content:"";width:17px;border-top:2px solid #c3d1db;margin-right:5px}
.bounds span:last-child:before{border-top-style:dashed;border-color:#91a4b3}
.sweep{display:flex;flex-direction:column;justify-content:space-between;gap:12px}
.sweep h3{margin:0 0 5px}
.sweep svg{cursor:crosshair;touch-action:pan-y}
.sweep figcaption strong{font-weight:600}
.scroll{overflow-x:auto}
table{border-collapse:collapse;white-space:nowrap;width:100%;text-align:right;font-size:14px}
td,th{padding:10px 12px;border-bottom:1px solid var(--rule)}
th{font-size:12px;color:var(--muted);font-weight:550}
td:first-child,th:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:0}
tbody tr:last-child td{border-bottom:0}
tbody tr:hover{background:#ffffff04}
.mini{font-size:13px}
.mini td,.mini th{padding:6px}
.mini td:first-child,.mini th:first-child{padding-left:0}
.mini td:last-child,.mini th:last-child{padding-right:0}
.over{color:var(--baseline)}
section.results{margin-top:32px}
.results>p{margin:5px 0 13px}
.results h3{margin:20px 0 5px}
.results small{margin-top:8px}
.duo{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:14px;margin-top:14px}
.duo .panel h3{margin:0 0 8px}
.duo td,.duo th{padding:8px 6px;font-size:13px}
.duo th{font-size:12px}
#pair{max-width:100%;min-width:0}
.picker{margin-bottom:7px}
.highlight{font-weight:680;color:var(--original)}
#example button{padding:3px 8px}
footer{color:var(--muted);font-size:13px;padding-top:16px;margin-top:28px;border-top:1px solid var(--rule)}
@media(max-width:1050px){
  .board{grid-template-columns: minmax(214px,.7fr) minmax(400px,1.6fr)}
  .sweep{grid-column:1/-1;display:grid;grid-template-columns:1fr 1fr}
  .sweep>small{grid-column:1/-1}
  .sweep .rule{display:none}
  .duo{grid-template-columns: minmax(0,1fr)}
}
@media(max-width:740px){
  main{padding:22px 14px 40px}
  .board{display:flex;flex-direction:column}
  .config{display:grid;grid-template-columns:1fr 1fr;gap:12px 18px}
  .config .rule,.config h3:not(.line h3){display:none}
  .config>.line,.config small{grid-column:1/-1}
  .panel{padding:14px}
  .sweep{display:flex}
  .sweep .rule{display:block}
  .sweep svg{max-width:440px;margin:auto}
  .config label,.config output{font-size:13px}
  table,.mini{font-size:12px}
  #pair{width:100%}
  h2{font-size:20px}
}
"""

COMMON = r"""'use strict';
const get = id => document.getElementById(id);
const data = JSON.parse(get('data').textContent);
const {models, order, curves, accuracy} = data;
const fmt = (v,n=2) => Number(v).toFixed(n);
const signed = (v,n=2) => (v > 0 ? '+' : '') + fmt(v,n);
const num = v => v.toLocaleString('en-US');
const ink = path => 'var(--' + path + ')';
const badge = ({key,label}) => `<span style="color:${ink(key)}"><i class="swatch"></i>${label}</span>`;
const input = {key:'input',label:'Input'};
const grid = (n,f) => Array.from({length:n+1},(_,i)=>f(i/n));
const gamutName = i => get('gamut').options[i].text;
"""

BOUNDARY = r"""// Match the T17 compact response grid and interpolate the moving primary angles first.
function boundary(g,hue,level) {
  const rows=curves[g], r=data.aw/3.05*(level/100)**(1/data.gamma);
  const x=r/(r+200)-.5, a=Math.abs(x);
  const y=16+(a<=.0625?96*x:Math.sign(x)*Math.min(4+32*a,8+16*a));
  const j=Math.min(31,Math.floor(y));
  const at=k=>rows[j][k]+(y-j)*(rows[j+1][k]-rows[j][k]);
  const red=at(0), angles=[red,at(1),at(2),red+360];
  const h=(hue-red+360)%360+red;
  const arc=h<angles[1]?0:h<angles[2]?1:2;
  const t=32*(h-angles[arc])/(angles[arc+1]-angles[arc]);
  const i=Math.min(31,Math.floor(t)), k=32*arc+i;
  const left=at(3+k), right=at(3+(k+1)%96);
  return r/(left+(t-i)*(right-left));
}
"""

PLOT_HELPERS = r"""function drawPath(points,stroke,width=2,dash='',fill='none') {
  const d=points.map(([x,y],i)=>(i?'L':'M')+fmt(x)+' '+fmt(y)).join('');
  return `<path d="${d}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"
    stroke-dasharray="${dash}" stroke-linecap="round" stroke-linejoin="round"/>`;
}
function dot(x,y,key,r=4) {
  return `<circle cx="${x}" cy="${y}" r="${r}" fill="${ink(key)}" stroke="#141a20" stroke-width="1.4"/>`;
}
const line = (x,y,u,v,stroke='#354049',dash='')=> drawPath([[x,y],[u,v]],stroke,1,dash);
const text = (x,y,v,align='middle')=>`<text x="${x}" y="${y}" text-anchor="${align}">${v}</text>`;
function scale(limit,divisions) {
  const unit=limit/divisions, power=10**Math.floor(Math.log10(unit));
  const step=power*[1,1.25,1.5,2,2.5,3,4,5,6,8,10].find(s=>s>=unit/power);
  const top=Math.ceil(limit/step)*step;
  return {top,ticks:grid(Math.round(top/step),t=>t*top)};
}
const tick = v=>Number(v.toPrecision(4));
"""


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>B16 · How Density moves color</title>
<style>
""" + STYLES + r"""</style>
</head>
<body>
<main>
<header>
  <div class="tag">Perceptual Grade &nbsp; / &nbsp; B16 &nbsp; · &nbsp; T17 Output</div>
  <h1>How Density moves color</h1>
  <p>As a color darkens, the gamut usually narrows. Follow one color through three compression paths
    and compare how much of the new gamut each one uses.</p>
</header>
<section class="board" id="workbench" aria-label="Interactive density paths">
  <div class="config panel">
    <div class="line"><h3>Input color</h3><button type="button" id="reset">Reset example</button></div>
    <div class="line"><label for="gamut">Gamut</label>
      <select id="gamut"><option value="0">ACEScg AP1</option><option value="1">Rec.2020</option><option value="2">Rec.709</option></select></div>
    <div><div class="line"><label for="hue">Hue</label><output for="hue"></output></div>
      <input type="range" min="0" max="360" value="32" id="hue"></div>
    <div><div class="line"><label for="level">Lightness J<sub>A</sub></label><output for="level"></output></div>
      <input type="range" min="1" max="300" value="100" id="level"></div>
    <div><div class="line"><label for="ratio">Gamut used</label><output for="ratio"></output></div>
      <input type="range" min="0" max="3" step=".01" value="1.6" id="ratio"></div>
    <hr class="rule">
    <h3>Compression</h3>
    <div><div class="line"><label for="strength">Strength</label><output for="strength"></output></div>
      <input type="range" min="0" max="1" step=".001" value="1" id="strength"></div>
    <div><div class="line"><label for="knee">Knee</label><output for="knee"></output></div>
      <input type="range" min="0" max="0.99999" step=".00001" value=".65" id="knee"></div>
    <div><div class="line"><label for="density">Density</label><output for="density"></output></div>
      <input type="range" min="-1" max="1" step=".001" value=".65" id="density"></div>
    <small>The example starts outside the gamut at full Strength. The DCTL defaults to zero Strength and Density.</small>
  </div>
  <figure class="panel">
    <div class="line"><h3>Hue slice</h3><div class="bounds"><span>Gamut edge</span><span>Knee</span></div></div>
    <svg id="slice" viewBox="0 0 480 306" role="img" aria-label="Chroma and lightness as compression strength increases"></svg>
    <figcaption>Each path starts at the white dot and ends at the selected Strength. The shaded region lies inside the gamut.</figcaption>
    <div class="scroll explain"><table class="mini"><thead><tr><th>Path</th><th>Lightness</th><th>Chroma</th><th>Gamut used</th></tr></thead>
      <tbody id="values"></tbody></table></div>
  </figure>
  <div class="sweep panel">
    <figure><h3>Output lightness <span>· J<sub>A</sub></span></h3>
      <svg id="light" viewBox="0 0 316 154" role="img" aria-label="Output lightness versus Density"></svg>
      <figcaption><strong style="color:var(--original)">Original Lightness</strong> follows the baseline exactly. Shared Path uses a common slope in log lightness.</figcaption>
    </figure>
    <hr class="rule">
    <figure><h3>Gamut used <span>· % of capacity</span></h3>
      <svg id="usage" viewBox="0 0 316 154" role="img" aria-label="Gamut used versus Density"></svg>
      <figcaption>The two corrected paths overlap here. Both preserve the compressed fraction at the new lightness.</figcaption>
    </figure>
    <small>Drag across either chart to change Density. Positive values darken the color.</small>
  </div>
</section>
<section class="results">
  <div class="tag">Matched short fits</div>
  <h2>Accuracy across seven ACES looks</h2>
  <p id="method"></p>
  <div class="panel">
    <div class="scroll"><table><thead><tr><th>Density path</th><th>Training</th><th>Photo holdout</th><th>Uniform holdout</th>
      <th>All holdouts</th><th>Independent</th><th>Holdout wins</th></tr></thead><tbody id="scores"></tbody></table></div>
    <small>Each percentage is the mean paired change in squared perceptual error from incoming capacity.
      Lower is better. All holdouts and the independent chart include 14 grade and weighting pairs.</small>
  </div>
  <div class="duo">
    <div class="panel"><h3>Negative AP1 channels before clipping</h3>
      <div class="scroll"><table><thead><tr><th>Path</th><th>At fit</th><th>Strength 1</th><th>Both at 1</th></tr></thead>
        <tbody id="outside"></tbody></table></div>
      <small id="outsideNote"></small>
    </div>
    <div class="panel"><h3>Density response and slider travel</h3>
      <div class="scroll"><table><thead><tr><th>Path</th><th>RMS</th><th>Hits</th><th>Near</th><th>At 25 steps</th></tr></thead>
        <tbody id="travel"></tbody></table></div>
      <small>RMS measures the holdout response to a 0.10 Density change. Hits count active sliders at a non-default endpoint. Near counts additional sliders within 5%.</small>
    </div>
  </div>
</section>
<section class="results">
  <div class="line picker"><h2>Inspect one fit</h2><select id="pair" aria-label="Look and training weight"></select></div>
  <p>Load just the three fitted Output controls into the hue slice to compare the same sample under all paths.</p>
  <div class="panel scroll"><table><thead><tr><th>Path</th><th>Strength</th><th>Knee</th><th>Density</th>
    <th>Training loss</th><th>Holdout loss</th><th>Independent loss</th><th>Output</th></tr></thead>
    <tbody id="example"></tbody></table></div>
</section>
<section class="results">
  <h2>Gamut approximation</h2>
  <p id="geometry"></p>
  <div class="panel scroll"><table><thead><tr><th>Gamut</th><th>Grid P99</th><th>Random P99</th><th>Primaries P99</th>
    <th>Max error</th><th>Max overshoot</th></tr></thead><tbody id="accuracy"></tbody></table></div>
  <small>Relative chroma error against direct RGB boundary crossings. The maxima cover the calibration and test samples.
    Clip Negative remains available for a hard RGB floor.</small>
</section>
<footer>Perceptual Grade &nbsp; / &nbsp; T17 &nbsp; · &nbsp; B16 &nbsp; · &nbsp; Linear XYZ D65 &nbsp; · &nbsp; 203-nit reference white</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
""" + COMMON + r"""const table = (id,cell) => {get(id).innerHTML = models.map((m,i)=>`<tr><td>${badge(m)}</td>${
  cell(m,i).map(value=>`<td>${value}</td>`).join('')}</tr>`).join('')};

""" + BOUNDARY + r"""function mapping(g,h,j,ratio,knee) {
  const B=level=>boundary(g,h,level);
  const start=B(j), c=ratio*start;
  const point=(chroma,level)=>({chroma,level,usage:chroma/B(level)});
  const source=point(c,j), excess=Math.max(0,c-knee*start);
  const retained=1/(1+Math.sqrt(excess/((1-knee)*start)))**2;
  const a=data.anchor, F=j<a?2*a-a*a/j:j;
  function move(key,strength,density) {
    if(!strength || !excess) return source;
    const flat=c-strength*excess*(1-retained);
    const relative=flat/start;
    const axis=F+.9*density/Math.max(.45,knee)*(flat-c);
    const moved=key==='shared'
      ? j*2**(4*density*(relative/(1+relative)-ratio/(1+ratio)))
      : axis<a?a*a/(2*a-axis):axis;
    return point(key==='baseline'?flat:relative*B(moved),moved);
  }
  return {move,source,B};
}
""" + PLOT_HELPERS + r"""function drawSlice({move,source,B},strength,density,knee) {
  const traces=models.map(m=>grid(96,u=>move(m.key,u*strength,density)));
  const ys=scale(1.12*Math.max(...traces.flat().map(p=>p.level)),5);
  const edge=grid(200,t=>[B(ys.top*t),ys.top*t]);
  const xs=scale(1.06*Math.max(...traces.flat().map(p=>p.chroma),...edge.map(p=>p[0])),6);
  const X=c=>44+420*c/xs.top, Y=j=>264-242*j/ys.top;
  const xy=p=>[X(p.chroma),Y(p.level)];
  let html=text(10,12,'Lightness Jₐ','start')+text(254,304,'Chroma');
  for(const j of ys.ticks)html+=line(X(0),Y(j),464,Y(j))+text(36,Y(j)+4,tick(j),'end');
  for(const c of xs.ticks)html+=line(X(c),22,X(c),264)+text(X(c),283,tick(c));
  const contour=edge.map(([c,j])=>[X(c),Y(j)]);
  html+=drawPath([...contour,[X(0),Y(ys.top)]],'none',0,'','#a0c4dd14');
  html+=drawPath(contour,'#c3d1db',1.6);
  html+=drawPath(edge.map(([c,j])=>[X(c*knee),Y(j)]),'#91a4b3',1.25,'5 5');
  for(const [i,points] of traces.entries())html+=drawPath(points.map(xy),ink(models[i].key),2.6,i?'':'6 4');
  for(const [i,points] of traces.entries())html+=dot(...xy(points.at(-1)),models[i].key,5);
  html+=dot(...xy(source),'input',5);
  get('slice').innerHTML=html;
  const rows=[source,...traces.map(p=>p.at(-1))];
  get('values').innerHTML=rows.map(({level,chroma,usage},i)=>`<tr ${i?'':'id="sample"'}
    data-level="${level}" data-chroma="${chroma}" data-capacity="${B(level)}" data-usage="${usage}">
    <td>${badge([input,...models][i])}</td><td>${fmt(level,1)}</td><td>${fmt(chroma,1)}</td>
    <td class="${usage>1?'over':''}">${fmt(usage*100,1)}%</td></tr>`).join('');
}
function drawSweep(id,move,strength,density) {
  const usage=id==='usage', metric=p=>usage?100*p.usage:p.level;
  const paths=usage?['baseline','original']:['original','shared'];
  const value=(key,d)=>metric(move(key,strength,d));
  const X=d=>51+126*(d+1);
  const traces=paths.map(key=>grid(144,t=>value(key,2*t-1)));
  const {top,ticks}=scale(1.05*Math.max(usage?100:1,...traces.flat()),3);
  const Y=v=>125-112*v/top;
  let html='';
  for(const v of ticks)html+=line(51,Y(v),303,Y(v))+text(44,Y(v)+4,tick(v),'end');
  for(const v of [-1,0,1])html+=line(X(v),13,X(v),125)+text(X(v),144,v===1?'+1':v);
  html+=text(X(.5),144,'Density');
  if(usage)html+=line(51,Y(100),303,Y(100),'#a9bac7','4 4');
  html+=line(X(density),13,X(density),125,'#e0edf3aa');
  for(const [i,values] of traces.entries()){
    const key=paths[i], points=values.map((v,k)=>[X(2*k/(values.length-1)-1),Y(v)]);
    html+=drawPath(points,ink(key),2.15,key==='baseline'?'5 4':'');
    if(usage && i===1)html+=drawPath(points,ink('shared'),2.15,'7 7');
    html+=dot(X(density),Y(value(key,density)),key);
  }
  get(id).innerHTML=html;
}
function paint(){
  const [g,h,j,r,s,k,d]=['gamut','hue','level','ratio','strength','knee','density'].map(id=>+get(id).value);
  const labels={hue:h+'°',level:j,ratio:fmt(r*100,0)+'%',strength:fmt(s,3),knee:fmt(k,5),density:signed(d,3)};
  for(const el of document.querySelectorAll('output'))el.value=labels[el.getAttribute('for')];
  const map=mapping(g,h,j,r,k);
  drawSlice(map,s,d,k);
  drawSweep('light',map.move,s,d);
  drawSweep('usage',map.move,s,d);
}
for(const el of document.querySelectorAll('.config input'))el.oninput=paint;
get('gamut').onchange=paint;
get('reset').onclick=()=>{
  get('gamut').value=0;
  for(const el of document.querySelectorAll('.config input'))el.value=el.defaultValue;
  paint();
};
for(const svg of [get('light'),get('usage')]){
  const adjust=event=>{
    const x=new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse()).x;
    get('density').value=(x-51)/126-1;
    paint();
  };
  svg.onpointerdown=event=>{svg.setPointerCapture(event.pointerId);adjust(event)};
  svg.onpointermove=event=>{if(svg.hasPointerCapture(event.pointerId))adjust(event)};
}

const change=(i,x)=>i===0?'—':signed(x)+'%';
const sumCounts=obj=>Object.values(obj).reduce((a,b)=>a+b,0);
const count=(n,total)=>`${num(n)} <small style="display:inline;font-size:11px">${fmt(100*n/total)}%</small>`;
get('method').textContent=`Each path uses the same T17 landmarks, ${data.budget[0]} matched starts, up to ${data.budget[1]} iterations and a ${data.penalty} Grade travel penalty. Only training scores determine the fitted settings.`;
table('scores',({diff},i)=>[
  change(i,diff.fit),change(i,diff.photo.holdout),change(i,diff.uniform.holdout),
  `<b>${change(i,diff.holdout)}</b>`,change(i,diff.validation),i?diff.wins+'/'+diff.count:'—']);
table('outside',({summary:s})=>[
  count(s.negative,s.retained),count(s.full_negative,s.full_eligible),count(s.darkest_negative,s.full_eligible)]);
get('outsideNote').textContent='Counts include pixels with any negative channel. The two full Strength probes use only positive input lightness. The last also forces Density to +1.';
table('travel',({summary:s})=>[
  fmt(s.density_rms,4),sumCounts(s.endpoints),sumCounts(s.near),s.iteration_limits+'/'+(order.length*data.budget[0])]);
for(const [i,[grade,weight]] of order.entries()){
  get('pair').add(new Option(grade+'  ·  '+weight,i));
}
function showPair(){
  const i=+get('pair').value;
  table('example',({rows,key})=>{
    const row=rows[i], opts=row.output;
    return [fmt(opts.compression_strength,3),fmt(opts.compression_knee,5),signed(opts.compression_density,3),
      ...['fit','holdout','validation'].map(field=>row[field].toPrecision(5)),
      `<button type="button" data-key="${key}">Load</button>`];
  });
}
get('pair').onchange=showPair;
get('example').onclick=event=>{
  const key=event.target.dataset.key;
  if(!key)return;
  const {output}=models.find(m=>m.key===key).rows[+get('pair').value];
  get('gamut').value=0;
  for(const id of ['strength','knee','density'])get(id).value=output['compression_'+id];
  paint();
  get('workbench').scrollIntoView({block:'start'});
};
const pct=x=>fmt(100*x,3)+'%';
get('geometry').textContent=`All three gamuts share a ${fmt(accuracy.bytes/1024,1)} KiB set of curves. At each hue, the plot follows the same interpolated boundary as the DCTL.`;
get('accuracy').innerHTML=data.gamuts.map((name,i)=>{
  const g=accuracy.gamuts[name], groups=Object.values(g);
  const stats=[g.grid.p99_relative,g.random.p99_relative,g.primaries.p99_relative,
               Math.max(...groups.map(s=>s.max_relative)),Math.max(...groups.map(s=>s.max_overestimate))];
  return `<tr><td>${gamutName(i)}</td>${stats.map(x=>`<td>${pct(x)}</td>`).join('')}</tr>`;
}).join('');
showPair();
paint();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
