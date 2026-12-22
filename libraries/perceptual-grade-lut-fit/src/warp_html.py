"""Offline explorer for the paired Warp quality and arithmetic study."""
import argparse
import json
from pathlib import Path


def _payload(data):
    # Embed only the quantities needed to redraw the charts. In particular,
    # omit the solver state, individual pixel probes and source paths.
    parts = ["holdout", "fit"]
    if data["refined"]:
        parts.append("validation")
    objectives = ("photo", "uniform")
    hue = None

    def fit(record):
        nonlocal hue
        curves = {}
        for name, (x, y) in record["curves"].items():
            if hue is None:
                hue = x
            if x != hue or len(y) != len(hue) or len(x) < 2:
                raise ValueError(f"Inconsistent Warp hue axis for {name}")
            # Only plotted ordinates are rounded. Scores and costs retain
            # their original precision for comparisons near the guard.
            curves[name] = [round(v, 7) if v is not None else None for v in y]
        fields = ("loss", "mean_delta_e", "p95_delta_e")
        scores = {p: {w: [record[p][w][k] for k in fields] for w in objectives} for p in parts}
        return {"curves": curves, **scores}

    models = {}
    for row in data["ranking"]:
        code = row["code"]
        design = data["designs"][code]
        h = row["holdout"]
        worst = max(objectives, key=lambda w: h[w][w]["worst_change_pct"])
        models[code] = {
            "order": design["order"], "label": design["label"], "controls": design["controls"],
            "parent": design["parent"], "passed": row["passed"], "failures": row["failures"],
            "joint": h["joint_change_pct"], "worst": h["worst_diagonal_grade_pct"],
            "worst_grade": h[worst][worst]["worst_grade"], "objective": worst,
            "work": {p: {"pixel": cost["counts"], "setup": cost["setup"]["counts"]}
                     for p, cost in data["costs"][code].items()},
            "grades": {grade: {w: fit(t["orders"][code][w]) for w in objectives}
                       for grade, t in data["targets"].items()},
        }
    return {"models": models, "axis": hue, "weights": data["weights"], "reference": data["reference"],
            "pareto": data["pareto"], "parts": parts,
            "grades": {name: t["mode"] for name, t in data["targets"].items()}}


def html(data):
    encoded = json.dumps(_payload(data), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return _PAGE.replace("<!--study-->", encoded)


_PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Warp · Quality and cost</title>
<style>
:root{--ink:#152b36;--soft:#526473;--line:#d5dfdf;--green:#006955;--blue:#2458ac;--rust:#99401e;
  color:var(--ink);background:#f3f6f5;font:14px/1.42 system-ui,sans-serif;font-variant-numeric:tabular-nums}
*{box-sizing:border-box;min-width:0}
body{margin:auto;max-width:1320px;padding:20px clamp(10px,2vw,30px)}
p,h1,h2,h3{margin:0} h1{font-size:clamp(24px,3vw,34px);letter-spacing:-.045em}
h2{font-size:18px;letter-spacing:-.025em}h3,summary{font-size:14px;font-weight:650}
header,.row,nav,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:8px 14px}
header,.spread{justify-content:space-between}
header{margin-bottom:16px}
.row+*,p+*,*+p,details,.legend,.scroll{margin-top:10px}
p,small,.legend,output{color:var(--soft);font-size:13px}
button,select{max-width:100%;padding:6px 9px;font:inherit;background:white;border:1px solid #b0c3c6;
  color:var(--ink);border-radius:6px}
button,select,summary,[data-code]{cursor:pointer}
button:hover,select:hover{border-color:var(--green)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #61b4ee}
label{display:flex;align-items:center;gap:7px;font-size:13px}
input{accent-color:var(--green);margin:0}
.layout{display:grid;grid-template-columns:1.1fr 1fr;gap:14px;align-items:start}
section{padding:16px;background:white;border:1px solid var(--line);border-radius:12px}
.wide{grid-column:1/-1}
strong,#status,.good{color:var(--green)}.bad,#status.bad{color:var(--rust)}
.blue{color:var(--blue)}#status{font-weight:650}
#law,#reason,#tip{overflow-wrap:anywhere}
#tip{display:block;min-height:2.9em}
#weights,.plots,.metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}
#weights{margin:14px 0}#weights label{display:grid;grid-template-columns:1fr auto}
#weights input{width:100%;grid-column:1/-1}
.metrics{grid-template-columns:repeat(3,1fr);padding:12px 0;border-block:1px solid var(--line);margin-block:12px}
.metrics b{display:block;font-size:clamp(17px,2vw,24px);letter-spacing:-.03em}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:13px}
td,th{padding:6px;border-bottom:1px solid #e3e9e9}
td:first-child,th:first-child{text-align:left}
th{color:var(--soft);font-weight:550}
.scroll{overflow:auto}
td button{padding:0;border:0;color:var(--blue);background:none;font-weight:550}
td button:hover{text-decoration:underline}
tr.active{background:#e9f2ff}
svg{display:block;width:100%;height:auto}
svg text{font-family:inherit;fill:var(--soft);font-size:12px}
.tick{stroke:#d9e3e4}.base{stroke:#5b6778;stroke-dasharray:4 4}
polyline{fill:none;stroke-width:2;stroke-linejoin:round}
#scatter{height:300px}
#scatter [data-code]:hover{stroke:#162733;stroke-width:3}
.plots{margin:12px 0}
.plots article{border-top:1px solid var(--line);padding-top:7px}
#cursor{flex:1}
@media(max-width:980px){.layout{grid-template-columns:1fr}}
@media(max-width:570px){
  body{padding:12px 8px}section{padding:12px}#scatter{height:240px}
  .plots{grid-template-columns:1fr}.row,nav,.legend{gap:6px 10px}
  th,td{padding:6px 4px}.metrics{gap:6px}.metrics small{font-size:11px}
}
</style>
<header>
<div><h1>Warp quality and cost</h1><small id="subtitle"></small></div>
<nav aria-label="Cost model">
<label>Processor <select id="device"><option value="cpu">CPU</option><option value="gpu">GPU</option></select></label>
<label>Path <select id="path"><option value="display">Display forward</option><option value="open">Open round trip</option></select></label>
</nav>
</header>
<main class="layout">
<section>
<div class="row spread"><h2>256 holdout</h2><small id="count"></small></div>
<p>Lower left means better fit and less work. Select a point to inspect its grade errors and curves.</p>
<svg id="scatter" role="img" aria-label="Joint holdout change versus estimated per-pixel work"></svg>
<div class="legend"><strong>◆ Pareto</strong><span class="blue">● Eligible</span><span class="bad">× Excluded</span>
<span>┄ Baseline</span><b>◯ Selected</b></div>
<output id="tip"></output>
<details id="tune"><summary id="tuneLabel">Adjust operation weights</summary>
<p>The cost estimate sums weighted operations on one pixel. Setup runs separately. Hardware timings may differ.</p>
<div id="weights"></div>
<div class="row"><button id="half">½× special costs</button><button id="double">2× special costs</button>
<button id="reset">Reset weights</button></div>
<p>The presets scale every default weight above one. Each processor keeps separate weights.</p>
</details>
</section>
<section>
<div class="row spread"><label>Model <select id="model"></select></label><button id="baseline">Baseline</button></div>
<p id="law"></p>
<div class="metrics">
<div><small>Joint loss change</small><b id="quality"></b></div>
<div><small>Work saved</small><b id="savings"></b></div>
<div><small>Worst matched</small><b id="worst"></b></div>
</div>
<h2 id="status"></h2>
<p id="reason"></p>
<div class="scroll"><table><thead><tr><th>Path</th><th>Baseline</th><th>Work</th><th>Setup</th><th>Saved</th><th>Status</th></tr></thead>
<tbody id="totals"></tbody></table></div>
<p>Open sums forward and inverse. A model needs numerical success and at most +5% loss on every matched grade. The limit rises to +10% only when work falls by more than 20%.</p>
</section>
<section class="wide">
<div class="row spread"><h2>Grade errors</h2><nav aria-label="Scoring">
<label>Chart <select id="part"></select></label>
<label>Train → score <select id="pair">
<option value="photo-photo">Photo → photo</option><option value="uniform-uniform">Uniform → uniform</option>
<option value="photo-uniform">Photo → uniform</option><option value="uniform-photo">Uniform → photo</option>
</select></label></nav></div>
<p>Loss is mean squared modCAM16 UCS ΔE. Photo uses the 26-image profile. Uniform counts every eligible pixel equally. Joint averages the two matched changes across all grades. The selection above always uses the 256 holdout.</p>
<div class="scroll"><table><thead><tr><th>Grade</th><th>Baseline loss</th><th>Model loss</th><th>Change</th><th>Mean ΔE</th><th>P95 ΔE</th></tr></thead>
<tbody id="grades"></tbody></table></div>
<p id="average"></p>
</section>
<section class="wide">
<div class="row spread"><h2>Fitted Warp curves</h2><label>Grade <select id="grade"></select></label></div>
<p id="fitted"></p>
<div id="curves" class="plots"></div>
<label>Input hue <input type="range" id="cursor" min="0" step="1"><output id="angle"></output></label>
<p>Each curve uses its own stage’s input hue. Exposure precedes neutral protection. R, Y, G, C, B and M mark the six primary anchors.</p>
</section>
<section class="wide">
<h2>All models in holdout order</h2>
<div class="scroll"><table><thead><tr><th>Model</th><th>Order</th><th>Joint</th><th>Worst matched</th>
<th>Work</th><th>Saved</th><th>Status</th></tr></thead><tbody id="ranking"></tbody></table></div>
</section>
</main>
<script type="application/json" id="study"><!--study--></script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('study').textContent);
const codes = Object.keys(data.models), grades = Object.keys(data.grades);
const ref = data.reference, weights = structuredClone(data.weights);
const keys = Object.keys(data.pareto);
const view = () => $('device').value+'_'+$('path').value;
const pct = n => (n>0?'+':'') + n.toFixed(2) + '%';
const number = n => n.toLocaleString('en-US',{maximumFractionDigits:1});
const price = (counts,device) => Object.entries(weights[device]).reduce((n,[op,w])=>n+counts[op]*w,0);
const state = r => r.front ? 'Pareto' : r.eligible ? 'Eligible' : r.passed ? 'Over limit' : 'Check failed';
const paths = {display:['display'],open:['open','inverse']};
let views;

function gradeName(g) {
  if(g==='ev0-2383fix') return 'Direct 2383';
  const stock = g.includes('5219') ? 'Kodak' : g.includes('8547') ? 'Fuji' : null;
  if(!stock) return g;
  return stock+(data.grades[g]==='xyz' ? ' · open' : ' · EV'+g.split('-')[0].slice(2).replace('m','−'));
}
function element(tag, parent, text) {
  const node = document.createElement(tag);
  if(text!==undefined) node.textContent=text;
  parent.append(node);
  return node;
}
function svg(parent,tag,attrs,text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
  if(text!==undefined) node.textContent=text;
  parent.append(node);
  return node;
}
function line(plot,x1,y1,x2,y2,cls) {
  return svg(plot,'line',{x1,y1,x2,y2,class:cls});
}
function label(plot,x,y,text,anchor='middle') {
  return svg(plot,'text',{x,y,'text-anchor':anchor},text);
}
function tableRow(id,active,name,click,values) {
  const tr=element('tr',$(id));
  if(active) tr.className='active';
  const button=element('button',element('td',tr),name);
  button.onclick=click;
  for(const value of values) element('td',tr,value);
  return tr;
}

function assess(key) {
  const [device,path]=key.split('_');
  const work=(code,type)=>paths[path].reduce((n,p)=>n+price(data.models[code].work[p][type],device),0);
  const base=work(ref,'pixel');
  const rows=codes.map(code=>{
    const {joint,worst,passed}=data.models[code];
    const cost=work(code,'pixel'),limit=5*cost<4*base ? 10 : 5;
    return {code,cost,limit,joint,passed,setup:work(code,'setup'),saved:100*(base-cost)/base,
            eligible:passed && worst<=limit+1e-12};
  });
  for(const r of rows) r.front=r.eligible && !rows.some(o=>o.eligible &&
    o.cost<=r.cost && o.joint<=r.joint && (o.cost<r.cost || o.joint<r.joint));
  return Object.fromEntries(rows.map(r=>[r.code,r]));
}

function describe(r) {
  const m=data.models[r.code];
  const grade=gradeName(m.worst_grade)+' under '+m.objective+' weights';
  let reason='Matched limit +'+r.limit+'%. ';
  if(!r.passed) reason+='Failed numerical checks on '+m.failures.map(f=>
    gradeName(f.grade)+' ('+f.training+', '+(f.stages.join(', ') || 'unspecified stage')+')').join(' · ')+'. ';
  if(r.code===ref) return reason+'This model is the loss and work baseline in every view.';
  return reason+'Worst matched result on '+grade+' ('+pct(m.worst)+').';
}
function scatter() {
  const plot=$('scatter'),w=plot.clientWidth,h=plot.clientHeight;
  plot.setAttribute('viewBox','0 0 '+w+' '+h);
  plot.replaceChildren();
  const rows=Object.values(views[view()]),base=views[view()][ref];
  const eligible=rows.filter(r=>r.eligible),front=eligible.filter(r=>r.front).sort((a,b)=>a.cost-b.cost);
  $('count').textContent=eligible.length+' eligible · '+front.length+' Pareto';
  const xs=rows.map(r=>r.cost),ys=rows.map(r=>r.joint);
  const a=Math.min(...xs),b=Math.max(...xs),c=Math.min(...ys),d=Math.max(...ys);
  const dx=(b-a || 1)*.08,dy=(d-c || 1)*.12;
  const x=v=>68+(w-86)*(v-a+dx)/(b-a+2*dx);
  const y=v=>28+(h-74)*(d-v+dy)/(d-c+2*dy);
  label(plot,0,13,'Joint loss change', 'start');
  label(plot,w/2,h-3,'Estimated work per pixel');
  for(let i=0;i<5;i++) {
    const value=d===c ? d+dy*(1-i/2) : d+(c-d)*i/4;
    line(plot,68,y(value),w-18,y(value),'tick');
    label(plot,62,y(value)+4,value.toFixed(Math.abs(d-c)<1?2:1)+'%','end');
  }
  const n=w<450?2:4;
  for(let i=0;i<=n;i++) {
    if(a===b && i) break;
    const value=a+(b-a)*i/n;
    line(plot,x(value),28,x(value),h-46,'tick');
    label(plot,x(value),h-26,number(value));
  }
  line(plot,x(base.cost),28,x(base.cost),h-46,'base');
  line(plot,68,y(0),w-18,y(0),'base');
  label(plot,Math.max(95,Math.min(w-35,x(base.cost))),22,ref);
  if(front.length) svg(plot,'polyline',{points:front.map(r=>x(r.cost)+','+y(r.joint)).join(' '),stroke:'#006955'});
  const tip=r=>r.code+' · '+pct(r.joint)+' joint · '+number(r.cost)+' work · '+state(r);
  const current=views[view()][$('model').value];
  $('tip').textContent=tip(current);
  for(const r of [...rows].sort((u,v)=>Number(u.eligible)-Number(v.eligible) || Number(u.front)-Number(v.front))) {
    const group=svg(plot,'g',{'data-code':r.code,transform:'translate('+x(r.cost)+' '+y(r.joint)+')'});
    svg(group,'title',{},tip(r)+' · '+describe(r));
    svg(group,'circle',{r:8,fill:'transparent',stroke:'none'});
    if(r.front) svg(group,'path',{d:'M0 -7 L7 0 0 7 -7 0Z',fill:'#006955'});
    else if(r.eligible) svg(group,'circle',{r:4.5,fill:'#2458ac'});
    else svg(group,'path',{d:'M-4 -4 L4 4 M-4 4 L4 -4',stroke:'#99401e','stroke-width':2});
    group.onpointerenter=()=>$('tip').textContent=tip(r);
    group.onpointerleave=()=>$('tip').textContent=tip(current);
    group.onclick=()=>pick(r.code);
  }
  svg(plot,'circle',{cx:x(current.cost),cy:y(current.joint),r:10,fill:'none',stroke:'#152b36',
                     'stroke-width':2,'pointer-events':'none'});
}

function renderCosts() {
  views=Object.fromEntries(keys.map(k=>[k,assess(k)]));
  const currentView=views[view()];
  if(!$('model').value) $('model').value=codes.find(k=>currentView[k].front) || ref;
  const code=$('model').value,m=data.models[code],r=currentView[code];
  const dev=$('device').value;
  const changed=Object.keys(weights[dev]).some(k=>weights[dev][k]!==data.weights[dev][k]);
  $('tuneLabel').textContent='Adjust '+dev.toUpperCase()+' operation weights'+(changed?' · edited':'');
  $('law').textContent=m.order+' · '+m.controls.xyz+' open / '+m.controls.aces+' display controls · '+
    m.label.replace(code+' ','')+(m.parent?' · parent '+m.parent:'');
  $('quality').textContent=pct(m.joint);
  $('savings').textContent=pct(r.saved);
  $('worst').textContent=pct(m.worst);
  $('status').className=r.eligible ? '' : 'bad';
  $('status').textContent=state(r)+(r.front?' frontier':'');
  $('reason').textContent=describe(r);
  $('totals').replaceChildren();
  for(const key of keys) {
    const [device,path]=key.split('_');
    const v=views[key][code];
    const name=device.toUpperCase()+' '+path;
    tableRow('totals',key===view(),name,()=>{
      $('device').value=device;
      $('path').value=path;
      controls();
    },[number(views[key][ref].cost),number(v.cost),number(v.setup),pct(v.saved),state(v)]);
  }
  $('ranking').replaceChildren();
  for(const row of Object.values(currentView)) {
    const model=data.models[row.code];
    const tr=tableRow('ranking',row.code===code,row.code,()=>{
      pick(row.code);
      $('model').focus();
    },[model.order,pct(row.joint),pct(model.worst),number(row.cost),pct(row.saved),state(row)]);
    tr.dataset.front=String(row.front);
    tr.lastElementChild.className=row.eligible?'good':'bad';
  }
  scatter();
}

function controls(scale) {
  const device=$('device').value;
  $('weights').replaceChildren();
  for(const [key,base] of Object.entries(data.weights[device])) {
    if(scale!==undefined) weights[device][key]=base===1?1:scale*base;
    const field=element('label',$('weights'),key.replaceAll('_',' '));
    const out=element('output',field,weights[device][key]);
    const slider=element('input',field);
    slider.type='range';
    slider.dataset.weight=key;
    slider.min=.5;
    slider.max=4*base;
    slider.step=.5;
    slider.value=weights[device][key];
    slider.oninput=()=>{
      out.value=slider.value;
      weights[device][key]=slider.valueAsNumber;
      renderCosts();
    };
  }
  renderCosts();
}
function curves(code,grade,train) {
  const chosen=data.models[code].grades[grade][train].curves;
  const base=data.models[ref].grades[grade][train].curves;
  const plotArea=$('curves'), updates=[];
  plotArea.replaceChildren();
  $('fitted').textContent=gradeName(grade)+' · '+train+' training · solid '+code+' / dashed '+ref;
  for(const [name,model] of Object.entries(chosen)) {
    const panel=element('article',plotArea);
    const header=element('div',panel);
    header.className='row spread';
    element('h3',header,name);
    const prior=base[name], values=model.concat(prior);
    if(!values.every(Number.isFinite)) {
      element('p',panel,'Curve unavailable due to nonfinite samples.');
      continue;
    }
    const out=element('output',header);
    const plot=svg(panel,'svg',{viewBox:'0 0 420 138',role:'img','aria-label':name});
    const min=Math.min(...values),max=Math.max(...values);
    const pad=(max-min || 1)*.06;
    const lo=min-pad,hi=max+pad;
    const x=v=>55+355*(v-data.axis[0])/(data.axis.at(-1)-data.axis[0]);
    const y=v=>8+103*(hi-v)/(hi-lo);
    for(const v of [min,(min+max)/2,max]) {
      line(plot,55,y(v),410,y(v),'tick');
      label(plot,50,y(v)+4,Number(v.toPrecision(3)).toString(),'end');
      if(min===max) break;
    }
    for(const [i,anchor] of [...'RYGCBM'].entries()) {
      const px=x(30+60*i);
      line(plot,px,6,px,111,'tick');
      label(plot,px,132,anchor);
    }
    const points=ys=>ys.map((v,i)=>x(data.axis[i]).toFixed(2)+','+y(v).toFixed(2)).join(' ');
    svg(plot,'polyline',{points:points(prior),class:'base'});
    svg(plot,'polyline',{points:points(model),stroke:'#006955'});
    const marker=line(plot,0,6,0,112,'base');
    const dot=svg(plot,'circle',{r:4,fill:'#006955'});
    updates.push(i=>{
      const px=x(data.axis[i]);
      marker.setAttribute('x1',px);
      marker.setAttribute('x2',px);
      dot.setAttribute('cx',px);
      dot.setAttribute('cy',y(model[i]));
      out.value=model[i].toFixed(4)+' / '+prior[i].toFixed(4);
    });
    plot.onpointermove=e=>{
      const bounds=plot.getBoundingClientRect();
      const fraction=((e.clientX-bounds.left)*420/bounds.width-55)/355;
      $('cursor').value=Math.round(fraction*(data.axis.length-1));
      $('cursor').oninput();
    };
  }
  $('cursor').oninput=()=>{
    const i=$('cursor').valueAsNumber;
    $('angle').value=number(data.axis[i])+'°';
    updates.forEach(draw=>draw(i));
  };
  $('cursor').oninput();
}

function renderGrades() {
  const [train,score]=$('pair').value.split('-');
  const code=$('model').value,part=$('part').value;
  $('grades').replaceChildren();
  let average=0;
  for(const grade of grades) {
    const stats=k=>data.models[k].grades[grade][train][part][score];
    const [loss,mean,p95]=stats(code), baseline=stats(ref)[0];
    const delta=100*(loss/baseline-1);
    average+=delta/grades.length;
    const row=tableRow('grades',grade===$('grade').value,gradeName(grade),()=>{
      $('grade').value=grade;
      renderGrades();
      $('grade').focus();
    },[baseline.toFixed(4),loss.toFixed(4),pct(delta),mean.toFixed(3),p95.toFixed(3)]);
    row.title=grade;
    row.cells[3].className=delta>0?'bad':delta<0?'good':'';
  }
  $('average').textContent='Mean loss change for '+code+' across all grades is '+pct(average)+'.'+
    (part==='validation'?' The independent 512 chart uses frozen fits.':'');
  curves(code,$('grade').value,train);
}
function pick(code) {
  $('model').value=code;
  renderCosts();
  renderGrades();
}

$('subtitle').textContent=codes.length+' models · '+grades.length+' grades · baseline '+ref+' ('+data.models[ref].order+')';
for(const code of codes) $('model').add(new Option(code,code));
$('model').selectedIndex=-1;
for(const g of grades) $('grade').add(new Option(gradeName(g),g));
const charts={holdout:'256 holdout',fit:'256 training',validation:'512 validation'};
for(const p of data.parts) $('part').add(new Option(charts[p],p));
$('cursor').max=data.axis.length-1;
$('cursor').value=Math.floor(data.axis.length/2);
$('model').onchange=()=>pick($('model').value);
$('baseline').onclick=()=>pick(ref);
$('device').onchange=()=>controls();
$('path').onchange=renderCosts;
$('half').onclick=()=>controls(.5);
$('double').onclick=()=>controls(2);
$('reset').onclick=()=>controls(1);
$('grade').onchange=$('part').onchange=$('pair').onchange=renderGrades;
controls();
renderGrades();
new ResizeObserver(scatter).observe($('scatter'));
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = html(json.loads(args.report.read_text(encoding="utf-8")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "index.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
