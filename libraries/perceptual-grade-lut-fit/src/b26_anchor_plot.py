"""Offline comparison of the fitted Tone anchors, signed travel and highlight errors."""
import argparse
import json
import math
from pathlib import Path

from . import a02_spec


def _grade(g, audit, entry, confirmation):
    curve = g["curve"]
    dual = entry["dual"]
    x, y, slopes = (curve[k] for k in ("source", "target", "slopes"))
    if (audit["grade"] != g["grade"] or len(x) != 5 + dual or len(y) != len(x) or len(slopes) != len(x)
            or any(t[0] != 0. or any(a >= b for a, b in zip(t, t[1:])) for t in (x, y))
            or min(slopes) <= 0. or not math.isclose(slopes[-1], curve["terminal_slope"])):
        raise ValueError("Invalid fitted Tone curve or travel order")
    keys = ["input_highlights_ev"] + (["input_peak_ev"] if dual else [])
    if entry.get("white"):
        if dual or not all(math.isclose(t[3], 100.) for t in (x, y)):
            raise ValueError("White Contrast must preserve the 203-nit White point")
        keys.append("white_contrast")
    controls = [audit["travel"][k] for k in keys]
    rms = curve["rms_per_ev"]
    if len(rms) != len(controls) or any(not 0. <= v < math.inf for v in rms):
        raise ValueError("Expected one finite RMS response per highlight input")
    metrics = ["fit", "holdout", "uniform_holdout", "highlights"]
    if confirmation:
        metrics.extend(["validation", "uniform_validation", "validation_highlights"])
    return dict(curve=curve, controls=controls, **{k: g[k] for k in metrics})


def _models(record, confirmation):
    entries = {}
    for key, model in record["models"].items():
        entry = model["entry"]
        if (key != str(model["index"]) or model["index"] != entry["index"] or model["inputs"] != record["inputs"]
                or tuple(model["budget"]) != ((4, 500) if confirmation else (2, 100))):
            raise ValueError("Mismatched anchor layout or fitting budget")
        rows = []
        audit = model["audit"]
        for g, a, info in zip(model["grades"], audit["grades"], record["inputs"], strict=True):
            if (g["grade"], g["mode"]) != (info["grade"], info["mode"]):
                raise ValueError("Mismatched anchor grade")
            rows.append(_grade(g, a, entry, confirmation))
        entries[key] = dict(label=entry["label"], grades=rows, dual=entry["dual"], low=entry["low_ev"],
                            white=entry.get("white", False),
                            tone=entry["tone_nits"], toning=entry["toning_nits"], failures=model["failures"],
                            inverse=model.get("validation_inverse_failures", []),
                            near=audit["grade_near"], hits=audit["output_endpoints"])
    return entries


def html(study, screen):
    models = study["models"]
    white = {str(i) for i in range(24, 30)}
    added = models.keys() - screen["models"].keys()
    best_white = study.get("best_white")
    if (study["stage"] != "validation" or screen["stage"] != "screen" or study["view"] != screen["view"]
            or study["inputs"] != screen["inputs"] or len(study["inputs"]) != 9
            or set(screen["models"]) != set(map(str, range(24))) or "1" not in models
            or (study["selected"] is not None and study["selected"] not in models)
            or (added and added != white) or (best_white is not None and best_white not in added)
            or any(row["entry"] != screen["models"][k]["entry"] for k, row in models.items() if k not in added)):
        raise ValueError("Expected matched screening and confirmed B26 anchor results")
    for k in added:
        entry = models[k]["entry"]
        single = models.get(str(int(k) - 12), {}).get("entry")
        if (not single or not entry.get("white") or entry["tone_nits"] != 1000.
                or any(entry[field] != single[field] for field in ("low_ev", "tone_nits", "toning_nits"))):
            raise ValueError("Missing matched single for White Contrast")
    data = dict(grades=[(g["grade"], g["mode"]) for g in study["inputs"]],
                confirm=_models(study, True), screen=_models(screen, False),
                selected=study["selected"], blocked=study["export_blocked"], bestWhite=best_white,
                gamma=a02_spec.GAMMA, fl=a02_spec.FL, white=a02_spec.REFERENCE,
                j1000=a02_spec.neutral(1000.), j10000=a02_spec.neutral(10000.))
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return _PAGE.replace("{{data}}", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "screen", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    text = html(json.loads(args.study.read_text()), json.loads(args.screen.read_text()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.html").write_text(text, encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>B26 Precision · Highlight anchors</title>
<style>
:root{color-scheme:dark;--panel:#172229;--rule:#314149;--sub:#aec0c8;--gold:#ffbe72;--blue:#8cc9ff}
*{box-sizing:border-box}
body{margin:auto;max-width:1380px;padding:26px clamp(12px,3vw,44px) 60px;background:#0e151a;color:#ecf0f3;
 font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,figure,p{margin:0}h1{font-size:clamp(26px,4vw,36px);letter-spacing:-.03em}h2{font-size:20px;margin-top:24px}
p,label{color:var(--sub);font-size:14px}p{margin:5px 0 12px;max-width:108ch}
header,.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header{justify-content:space-between}
header div{font:600 12px/1.8 ui-monospace,monospace;letter-spacing:.13em;color:var(--gold)}
select,button{font:inherit;color:#ecf0f3;background:var(--panel);border-radius:6px;border:1px solid #53656e;
 padding:6px 9px;max-width:100%;cursor:pointer}select:hover,button:hover{border-color:var(--gold)}
label{min-width:0}label select{display:block;width:100%;margin-top:4px}#tools label{flex:1 1 175px}
#tools label:nth-child(-n+2){flex:2 1 275px}#status{overflow-wrap:anywhere}
#plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:12px 0}
figure,.wrap{border:1px solid var(--rule);border-radius:9px;overflow:auto}
figure{padding:10px;background:var(--panel)}figcaption{font-weight:600;margin:0 6px}
svg{display:block;width:100%;cursor:crosshair;touch-action:pan-y}svg text{font:12px ui-monospace,monospace;fill:var(--sub)}
svg .grid{stroke:var(--rule)}svg .unity{stroke:#86969f;stroke-dasharray:3 5}
.trace{fill:none;stroke-width:2;stroke-linejoin:round;vector-effect:non-scaling-stroke}
.tail{stroke-dasharray:5 4}.probe{stroke:#fff;opacity:.5}
.track{display:flex;gap:12px;align-items:center;color:inherit}input{flex:1;min-width:40px;accent-color:var(--gold)}
#legend{font-size:14px;font-weight:600}#legend span{overflow-wrap:anywhere}
.wrap{margin:9px 0}table{width:100%;border-collapse:collapse;font-size:14px;text-align:right;white-space:nowrap}
td,th{padding:7px 12px;border-bottom:1px solid var(--rule)}tr:last-child td{border-bottom:0}
th{color:var(--sub);font-weight:500;background:var(--panel)}
td:first-child,th:first-child{text-align:left}td button{background:none;border:0;padding:0;text-align:left}
td button:hover{text-decoration:underline}tr:hover,.chosen{background:#1b2b34}.chosen td:first-child{box-shadow:inset 3px 0 var(--gold)}
.gain{color:#78dbbf}.loss{color:#ffac93}.muted{color:var(--sub)}
@media(max-width:800px){#plots{grid-template-columns:1fr}td,th{padding:6px 9px}figure{padding:6px}
 .track{flex-wrap:wrap}.track input{flex-basis:100%}svg text{font-size:15px}body{padding-top:12px}}
</style></head>
<body>
<header><div>B26 PRECISION / TONE</div>
<select id="stage" aria-label="Fit budget"><option value="confirm">Confirmation · 4 × 500</option>
<option value="screen">Screen · 2 × 100</option></select></header>
<h1>Highlight anchors</h1>
<p id="verdict"></p>
<div class="bar" id="tools">
<label>Inspect <select id="model"></select></label>
<label>Compare with <select id="match"></select></label>
<label>Grade <select id="grade"></select></label>
<label>Input range <select id="zoom"><option value="full">All knots + tail</option>
<option value="white">Around White</option><option value="high">203–1,000 nits</option>
<option value="extended">203–10,000 nits</option><option value="low">Black to White</option></select></label>
</div>
<p id="status"></p><div id="legend" class="bar"></div>
<div id="plots"></div>
<label class="track">Inspect input <input id="inspect" type="range" min="0" max="2000" step="1" value="1000">
<output id="reading" for="inspect"></output></label>
<p>Dots mark fitted knots. Dashed tails continue at the last tangent. The gray guide shows identity.
Axes use H–K brightness before Black Level, in J<sub>A</sub> units. Nits describe an equivalent neutral.</p>
<div class="wrap"><table id="readout"></table></div>
<p>Move over either plot or use the slider. Peak curvature is measured on the highlight side of White.
Independence measures how much of the Highlights response remains after removing the part shared with
the second control. It ranges from 0% for proportional responses to 100% for orthogonal responses,
using squared changes in Tone output above White.</p>
<h2>Control travel</h2>
<div class="wrap"><table id="travel"></table></div>
<p id="contrast" hidden>White Contrast changes the existing tangent at White while keeping 203 nits fixed.
Its range is −3 to +3 stops. Each additional stop doubles that slope. Independence compares this edit with Highlights.</p>
<p>Input EV is relative to each destination. Room shows the fraction of the full range still available in each direction.
RMS measures how strongly each control changes Tone output per stop with the other controls fixed.
RMS and independence use 2,049 neutral samples spaced evenly in J<sub>A</sub> from White to 10,000 nits.</p>
<h2>Highlight errors</h2>
<p>Source luminance is scene XYZ Y × 203 nits. The two thresholds overlap. Count and photographic weight
describe support on that chart. A dash means no supported score or no defined percentage change.</p>
<div class="wrap"><table id="highlights"></table></div>
<h2>All nine grades</h2>
<p id="comparison"></p>
<div class="wrap"><table id="grades"></table></div>
<h2 id="overview"></h2>
<p>Choose any layout to inspect its curves. Each grade contributes equally to the mean percentage change
from B26-003 in this round. Negative values mean lower perceptual MSE. Near counts Grade controls with
at most 5% travel on one side. Hits count active Output endpoints.</p>
<div class="wrap"><table id="models"></table></div>
<noscript>Enable JavaScript to inspect the embedded fits.</noscript>
<script id="data" type="application/json">{{data}}</script>
<script type="module">
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent);
const colors=['#ffbe72','#8cc9ff','#c6a8ff'], base='1', label=i=>i===base?'B26-003':'#'+i;
const name=i=>label(i)+' · '+models[i].label;
const fmt=x=>x==null?'—':Number(x.toPrecision(5)).toString();
const pct=x=>x==null?'—':(100*x).toFixed(2)+'%';
const delta=(a,b)=>a==null||!(b>0)?null:100*(a/b-1);
const mean=values=>values.some(v=>v==null)?null:values.reduce((a,b)=>a+b,0)/values.length;
const whiteResponse=data.fl**.42/(27.13+data.fl**.42);
function nits(j){
  const r=(j/100)**(1/data.gamma)*whiteResponse;
  return r>=1?'out of range':fmt(data.white/data.fl*(27.13*r/(1-r))**(1/.42));
}
function table(id,columns){
  const t=$(id);
  t.replaceChildren();
  const head=t.createTHead().insertRow();
  for(const name of columns){
    const th=document.createElement('th');th.textContent=name;head.append(th);
  }
  const body=t.createTBody();
  return (cells,chosen=false)=>{
    const row=body.insertRow();
    if(chosen) row.className='chosen';
    for(const text of cells) row.insertCell().append(String(text));
    return row;
  };
}
function link(row,action){
  const cell=row.cells[0], b=document.createElement('button');
  b.textContent=cell.textContent;
  b.onclick=()=>{action();$('tools').scrollIntoView({block:'start'});$('model').focus({preventScroll:true})};
  cell.replaceChildren(b);
}
function diff(row,v){
  const cell=row.insertCell();
  cell.className=v==null?'muted':v<0?'gain':v>0?'loss':'';
  cell.textContent=v==null?'—':(v>0?'+':'')+v.toFixed(2)+'%';
}
function options(id,choices,selected){
  $(id).replaceChildren(...choices.map(([i,text])=>new Option(text,i)));
  $(id).value=selected;
}
const initial=data.bestWhite??data.selected??base;
const selection={confirm:initial,screen:initial in data.screen?initial:base};
let models,confirmed,selected,grade=0,lines,range;
function changeStage(){
  confirmed=$('stage').value==='confirm';models=data[$('stage').value];
  selected=selection[$('stage').value];
  options('model',Object.keys(models).map(i=>[i,name(i)]),selected);
  $('verdict').textContent=confirmed?(data.blocked||'Confirmed choice · '+name(data.selected)):
    'Short fits only. All 24 layouts use the 256 chart. Switch to confirmation for the longer refits and independent 512 replay.';
  choose(selected);
}
function choose(i){
  selected=selection[$('stage').value]=$('model').value=i;
  const m=models[i];
  // Match exactly two choices among Toning Low Midtones, upper Tone layout and Toning Highlights.
  const peers=Object.keys(models).filter(k=>{
    const n=models[k];
    if(n.white!==m.white&&n.tone!==m.tone)return false;
    return (n.low!==m.low)+(n.white!==m.white||n.dual!==m.dual||n.tone!==m.tone)+(n.toning!==m.toning)===1;
  });
  // Prefer a comparison with a different upper Tone destination, even when
  // confirmation only retained 1,000-nit cases with shared Toning Highlights.
  const adjacent=i===base?[13,19,10,7,4]:+i<12?[+i-3,+i+3]:
    m.white?[+i-12]:[+i+12,+i+(m.dual?-6:6),+i-3,+i+3];
  const preferred=adjacent.map(String).find(k=>peers.includes(k)&&k!==base&&models[k].low===m.low);
  const choices=peers.filter(k=>k!==base).map(k=>[k,name(k)]);
  if(i===base&&!preferred&&models['16'])choices.unshift(['16',name('16')]);
  options('match',[['','B26-003 only'],...choices],preferred??choices[0]?.[0]??'');
  refresh();
}
function response(curve,x){
  const {source:a,target:b,slopes:s}=curve;
  if(x>=a.at(-1))return [b.at(-1)+(x-a.at(-1))*s.at(-1),s.at(-1)];
  let k=0;
  while(x>a[k+1])++k;
  const width=a[k+1]-a[k],height=b[k+1]-b[k],rate=height/width,t=(x-a[k])/width,u=1-t;
  // F9 monotone rational quadratic and its analytic derivative in native units.
  const den=rate+(s[k]+s[k+1]-2*rate)*t*u;
  return [b[k]+height*(rate*t*t+s[k]*t*u)/den,
    rate*rate*(s[k+1]*t*t+2*rate*t*u+s[k]*u*u)/(den*den)];
}
function plot(metric,title){
  const [lo,hi]=range, sampled=lines.map(({g:{curve}})=>{
    const knots=[lo,...curve.source.filter(x=>x>lo&&x<hi),hi], values=[];
    for(let i=1;i<knots.length;i++){
      const a=knots[i-1], b=knots[i];
      for(let j=0;j<160;j++){
        const x=a+(b-a)*j/160;values.push([x,response(curve,x)[metric]]);
      }
    }
    return [...values,[hi,response(curve,hi)[metric]]];
  });
  const ys=sampled.flatMap(row=>row.map(p=>p[1]));
  const min=metric?0:Math.min(lo,...ys),max=Math.max(metric?1:hi,...ys),pad=(max-min)*.05;
  const X=x=>54+484*(x-lo)/(hi-lo),Y=y=>254-228*(y-min)/(max+pad-min);
  let body='';
  for(let i=0;i<5;i++){
    const x=lo+(hi-lo)*i/4,y=min+(max-min)*i/4;
    body+='<path class="grid" d="M'+X(x)+' 20V254M54 '+Y(y)+'H538"/>'+
      '<text x="'+X(x)+'" y="275" text-anchor="middle">'+Number(x.toPrecision(4))+'</text>'+
      '<text x="46" y="'+(Y(y)+4)+'" text-anchor="end">'+Number(y.toPrecision(3))+'</text>';
  }
  body+='<path class="unity" d="M54 '+Y(metric?1:lo)+'L538 '+Y(metric?1:hi)+'"/>';
  for(let i=lines.length-1;i>=0;i--){
    const {g:{curve:c},color}=lines[i], end=c.source.at(-1);
    for(const tail of [false,true]){
      const points=sampled[i].filter(([x])=>tail?x>=end:x<=end);
      if(points.length<2)continue;
      const xy=points.map(([x,y])=>X(x).toFixed(2)+','+Y(y).toFixed(2)).join(' ');
      body+='<polyline class="trace '+(tail?'tail':'segment')+'" stroke="'+color+'" points="'+xy+'"/>';
    }
    c.source.forEach((x,k)=>{
      if(x>=lo&&x<=hi)body+='<circle cx="'+X(x)+'" cy="'+Y((metric?c.slopes:c.target)[k])+
        '" r="'+(3+i)+'" stroke-width="1.7" fill="#172229" stroke="'+color+'"/>';
    });
  }
  const fig=document.createElement('figure');
  fig.innerHTML='<figcaption>'+title+'</figcaption><svg viewBox="0 0 568 288" role="img" aria-label="'+title+'">'+
    body+'<path class="probe" d="M0 20V254"/></svg>';
  const svg=fig.querySelector('svg');
  svg.onpointermove=e=>{
    const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    $('inspect').value=2000*(p.x-54)/484;inspect();
  };
  return fig;
}
function inspect(){
  const t=$('inspect').value/2000,x=range[0]+t*(range[1]-range[0]);
  $('reading').textContent=fmt(x)+' J_A · '+nits(x)+' nits';
  for(const p of document.querySelectorAll('.probe'))p.setAttribute('transform','translate('+(54+484*t)+' 0)');
  const add=table('readout',['Layout','Output J_A','Output nits','Slope','Tail slope','Peak curvature','Independence']);
  for(const {i,g:{curve:c},color} of lines){
    const [y,s]=response(c,x);
    add([label(i),fmt(y),nits(y),fmt(s),fmt(c.terminal_slope),fmt(c.peak_curvature),pct(c.independence)])
      .cells[0].style.color=color;
  }
}
function draw(){
  const top=Math.max(...lines.map(l=>l.g.curve.source.at(-1)));
  range={full:[0,1.15*top],white:[90,130],high:[100,data.j1000],extended:[100,data.j10000],low:[0,100]}[$('zoom').value];
  $('plots').replaceChildren(plot(0,'Tone · Output vs input'),plot(1,'Slope · d output / d input'));
  inspect();
}
function details(){
  const white=lines.some(l=>models[l.i].white);
  $('contrast').hidden=!white;
  const travel=table('travel',['Layout','Control','Source nits','Target nits',white?'Edit':'EV',
    white?'RMS J_A/stop':'RMS J_A/EV','Slope','Room ↓','Room ↑','Status']);
  for(const {i,g,color} of lines)g.controls.forEach((c,j)=>{
    const contrast=models[i].white&&j===1,k=contrast?3:4+j;
    const edit=contrast?fmt(c.value)+(Math.abs(c.value)===1?' stop':' stops'):fmt(c.value)+(white?' EV':'');
    travel([label(i),contrast?'White Contrast':j?'Peak':'Highlights',nits(g.curve.source[k]),nits(g.curve.target[k]),
      edit,fmt(g.curve.rms_per_ev[j]),fmt(g.curve.slopes[k]),...c.room.map(pct),c.status]).cells[0].style.color=color;
  });
  const highlights=table('highlights',['Chart','Above','Pixels','Weight',...lines.map(l=>label(l.i)+' MSE'),
    ...lines.slice(1).map(l=>'Δ vs '+label(l.i))]);
  const charts=confirmed?['highlights','validation_highlights']:['highlights'];
  for(const chart of charts)for(const level of ['203','1000']){
    const cells=lines.map(l=>l.g[chart][level]), first=cells[0];
    const tr=highlights([chart==='highlights'?'256 holdout':'512',level+' nits',first.count,pct(first.mass),
      ...cells.map(c=>fmt(c.mse))]);
    for(const c of cells.slice(1))diff(tr,delta(first.mse,c.mse));
  }
}
function grades(){
  const ref=$('match').value||base;
  $('comparison').textContent='Raw photographic holdout error and changes for '+label(selected)+' against '+label(ref)+
    '. Select a grade to inspect its Tone and slope. Display uses OpenDRT v1.1.0 Standard. Open XYZ bypasses the display transform.';
  const fields=['fit','holdout','uniform_holdout'], headings=['Δ fit','Δ holdout','Δ uniform'];
  if(confirmed){fields.push('validation','uniform_validation');headings.push('Δ 512','Δ uniform 512')}
  const add=table('grades',['Grade','View',label(selected),label(ref),...headings]);
  data.grades.forEach(([g,mode],j)=>{
    const a=models[selected].grades[j],b=models[ref].grades[j];
    const tr=add([g,mode==='xyz'?'Open XYZ':'Display',fmt(a.holdout),fmt(b.holdout)],j===grade);
    for(const k of fields)diff(tr,delta(a[k],b[k]));
    link(tr,()=>{$('grade').value=j;refresh()});
  });
}
function overview(){
  $('overview').textContent=Object.keys(models).length+(confirmed?' layouts in confirmation':' layouts in screening');
  const add=table('models',['Layout','Toning Low EV','Tone nits','Toning nits','Near','Hits','Δ fit','Δ holdout','Worst',
    ...(confirmed?['Δ 512']:[]),'Checks']);
  for(const [i,m] of Object.entries(models)){
    const changes=k=>m.grades.map((g,j)=>delta(g[k],models[base].grades[j][k]));
    const tr=add([label(i)+(m.white?' · White Contrast':''),m.low,(m.dual?'287.09 + ':'')+fmt(m.tone),
      fmt(m.toning),m.near,m.hits],i===selected);
    link(tr,()=>choose(i));
    const holdout=changes('holdout');
    diff(tr,mean(changes('fit')));diff(tr,mean(holdout));diff(tr,holdout.includes(null)?null:Math.max(...holdout));
    if(confirmed)diff(tr,mean(changes('validation')));
    tr.insertCell().textContent=m.inverse.length?'512 inverse':m.failures.length?'See flags':confirmed?'Passed':'Screened';
  }
}
function refresh(){
  const m=models[selected];grade=+$('grade').value;
  const flags=[...m.failures,...m.inverse.map(g=>'512 inverse failed on '+g)];
  const status=flags.join(' · ')||(confirmed?'Passed the 256 checks.':'No screening flags.');
  $('status').textContent=status+(selected===base&&$('match').value==='16'?
    ' This comparison changes both Tone and Toning Highlights to 1,000 nits.':'');
  lines=[...new Set([selected,base,$('match').value].filter(Boolean))].map(i=>({
    i,g:models[i].grades[grade],color:i===selected?colors[0]:i===base?colors[1]:colors[2]
  }));
  $('legend').replaceChildren(...lines.map(({i,color})=>{
    const s=document.createElement('span');s.textContent='● '+name(i);s.style.color=color;return s;
  }));
  draw();details();grades();overview();
}
options('grade',data.grades.map(([g],j)=>[j,g]),0);
if(data.confirm[initial].white){
  $('zoom').value='white';
  $('inspect').value=500;
}
$('stage').onchange=changeStage;$('model').onchange=()=>choose($('model').value);
$('grade').onchange=$('match').onchange=refresh;
$('zoom').onchange=draw;$('inspect').oninput=inspect;
changeStage();
</script></body></html>"""


if __name__ == "__main__":
    main()
