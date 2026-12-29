"""Self-contained comparison of B26 open Grade fits."""
import json


def protection(model, row):
    """Tabulate the fitted half-response and the solver coordinate that produced it."""
    p = row["controls"]["grade"]["warp_neutral_protection"]
    law = model["design"].get("law", "original")
    def decode(u):
        if model["name"] == "A02_1000":
            return .05 + .95 * u
        if law.startswith("linear"):
            return .008 + 1.492 * u
        return .008 * (1.5 / .008)**(u**2 if law.startswith("precision") else u)

    if abs(decode(row["unit"][44]) - p) > 1.e-9:
        raise ValueError("Neutral Protection differs from the fitted Warp coordinate")
    u = [i / 1000. for i in range(1001)]
    ratios = [.5 * v for v in u]
    return dict(unit=u, protection=[decode(v) for v in u], fitted=p, ratio=ratios,
                weight=[r**2 / (r**2 + p**2) for r in ratios])


def html(study):
    """Ship only the measured curves, scores and model dispositions to the viewer."""
    fields = ("fit", "holdout", "validation", "uniform_holdout", "uniform_validation", "curves")
    models = []
    for model in study["models"]:
        info = {key: model[key] for key in ("name", "count", "eligible", "failures")}
        grades = {name: {key: row[key] for key in fields} for name, row in model["grades"].items()}
        for name, row in model["grades"].items():
            grades[name]["curves"] = dict(row["curves"], **protection(model, row))
        models.append(dict(info, grades=grades))
    data = json.dumps(dict(models=models, winner=study["winner"]), allow_nan=False, separators=(",", ":"))
    return _PAGE.replace("{{study}}", data.replace("<", "\\u003c"))


_PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>B26 · Open XYZ comparisons</title>
<style>
:root{color-scheme:dark;--panel:#172028;--grid:#35424a;--dim:#b3c2ca;--mint:#76e3ca;--peach:#ffb48c}
*{box-sizing:border-box}
body{margin:auto;padding:28px clamp(12px,3vw,40px) 60px;max-width:1320px;background:#0e151b;color:#f3f5f6;
 font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p,figure{margin:0}h1{font-size:clamp(26px,4vw,36px);line-height:1.2;letter-spacing:-.03em}
h2{font-size:21px}section{margin-top:28px}p,label,small{font-size:14px;color:var(--dim)}
p{margin:6px 0 12px;max-width:98ch}
.tag{font:600 12px/2 ui-monospace,monospace;letter-spacing:.1em;color:var(--mint)}
.bar,.group{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center}
.bar{justify-content:space-between}.group>*{max-width:100%}
button,select{font:inherit;background:var(--panel);color:inherit;border:1px solid #495862;max-width:100%;
 padding:5px 10px;cursor:pointer;border-radius:6px}
button[aria-pressed=true]{background:var(--mint);border-color:var(--mint);color:#0e241f}
button:hover,select:hover{border-color:var(--mint)}
input{accent-color:currentColor;cursor:pointer;vertical-align:middle}
#legend{margin:14px 0 10px}#legend label{cursor:pointer;font-weight:600;overflow-wrap:anywhere}
#charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
figure{background:var(--panel);border-radius:8px;padding:12px}figcaption{font-weight:600}
svg{display:block;width:100%;cursor:crosshair;touch-action:pan-y}
svg text{font:12px ui-monospace,monospace;fill:var(--dim)}
.grid{stroke:var(--grid)}.ref{stroke:#94a3aa;stroke-dasharray:3 5}
.series{stroke-width:2;fill:none;stroke-linejoin:round;vector-effect:non-scaling-stroke}
.cursor{stroke:#f3f5f6;opacity:.65}.slider{display:flex;gap:8px;align-items:center;margin:4px 0}
.slider input{flex:1;min-width:50px;accent-color:var(--mint)}
.values{font:14px/1.6 ui-monospace,monospace}
.wrap{overflow:auto;border:1px solid var(--grid);border-radius:8px;margin:12px 0}
table{width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap;text-align:right}
th,td{padding:7px 12px;border-bottom:1px solid var(--grid)}
th{font-weight:500;color:var(--dim)}tbody tr:last-child td{border-bottom:0}
th:first-child,td:first-child{text-align:left}
tbody tr:hover,.selected{background:#1c2a33}.selected td:first-child{box-shadow:inset 3px 0 var(--mint)}
td button{background:none;border:0;padding:0;text-align:left}td button:hover{text-decoration:underline}
.better{color:var(--mint)}.worse{color:var(--peach)}td span{display:inline-block;min-width:76px;font-size:12px}
#winner,#status{overflow-wrap:anywhere}
@media(max-width:800px){#charts{grid-template-columns:1fr}td,th{padding:6px 9px}figure{padding:9px}
 body{padding-top:14px}svg text{font-size:14px}}
</style></head><body>
<div class="tag">B26 / OPEN XYZ</div>
<h1>Grade comparisons</h1>
<p id="winner"></p>
<div class="bar"><h2>Fitted responses</h2><div id="grades" class="group" role="group" aria-label="Grade"></div></div>
<div class="group" style="margin-top:12px">
<label>Inspect <select id="model"></select></label>
<label>Gain at J<sub>A</sub> <select id="level"><option>20</option><option selected>50</option><option>100</option></select></label>
</div>
<p id="status"></p>
<div id="legend" class="group"></div>
<div id="charts"></div>
<p>Chroma gain includes the global saturation stage and any shoulder. Tone maps HK brightness before Black.
The gray guides show unity gain and unchanged brightness. Move over a curve or use its slider to read the nearest samples.</p>
<p>Warp applies half of the sector exposure at the fitted Neutral Protection value, marked by a dot.
The left curve shows the fraction of exposure applied near neutral. The right curve maps the optimizer coordinate
to physical protection. The B25 response penalty increases below 0.31 on this axis.</p>
<section><h2>Selected grade</h2>
<p id="details"></p>
<div class="wrap"><table><thead><tr><th>Model</th><th>Train</th><th>Holdout</th><th>Validation</th>
<th>Uniform holdout</th><th>Uniform validation</th></tr></thead><tbody id="metrics"></tbody></table></div>
</section>
<section>
<div class="bar"><h2>All models</h2>
<label>Show <select id="format"><option value="percent">Change vs A02_1000</option><option value="raw">Raw MSE</option></select></label></div>
<p>Select a model name to inspect its responses above. Both grades use photographic weights.
<span class="better">Negative changes mean lower error.</span></p>
<div class="wrap"><table><thead id="head"></thead><tbody id="scores"></tbody></table></div>
</section>
<noscript>Enable JavaScript to compare the embedded scores and curves.</noscript>
<script id="data" type="application/json">{{study}}</script>
<script type="module">
const $=id=>document.getElementById(id);
const {models,winner}=JSON.parse($('data').textContent);
const grades=Object.keys(models[0].grades), keys=['fit','holdout','validation','uniform_holdout','uniform_validation'];
const colors=['#ffc071','#8bc1ff','#76e3ca'], saved={gain:.2,tone:50,warp:.05,solver:.31}, hidden=new Set();
let grade=grades[0], selected=winner===null?Math.min(2,models.length-1):models.findIndex(m=>m.name===winner);
const score=(model,g,k)=>model.grades[g][k];
const fmt=v=>Number(v.toPrecision(6));
function cell(row,model,g,k,mode){
  const value=score(model,g,k), base=score(models[0],g,k), td=row.insertCell();
  if(mode!=='percent') td.append(String(fmt(value)));
  if(mode==='raw'||model===models[0]&&mode==='detail') return;
  const span=document.createElement('span'), delta=100*(value/base-1);
  span.className=delta<0?'better':delta>0?'worse':'';
  span.textContent=base===0?'—':(delta>0?'+':'')+delta.toFixed(2)+'%';
  td.append(span);
}
function scores(){
  $('scores').replaceChildren();
  models.forEach((m,i)=>{
    const row=$('scores').insertRow(), button=document.createElement('button');
    if(i===selected) row.className='selected';
    button.textContent=m.name;
    button.onclick=()=>{select(i);$('model').focus();$('model').scrollIntoView({block:'center'})};
    row.insertCell().append(button);
    row.insertCell().textContent=m.count;
    row.insertCell().textContent=i<2?'Reference':m.name===winner?'Winner':m.eligible?'Eligible':'Excluded';
    for(const g of grades) for(const key of ['holdout','validation']) cell(row,m,g,key,$('format').value);
  });
}
function select(index){
  selected=index;
  $('model').value=String(index);
  const model=models[index], ids=[...new Set([0,1,index])];
  const status=index<2?'Reference':model.name===winner?'Winner':model.eligible?'Eligible':'Excluded';
  $('status').textContent=[status,model.count+' controls',...model.failures].join(' · ');
  $('details').textContent=grade+' · Mean squared errors and changes from A02_1000. Holdout uses the 256 chart. Validation uses the separate 512 chart. Only the last two columns use uniform weights.';
  for(const button of $('grades').children) button.setAttribute('aria-pressed',grade===button.textContent);
  hidden.clear();
  $('metrics').replaceChildren();
  $('legend').replaceChildren(...ids.map(i=>{
    const row=$('metrics').insertRow(), item=document.createElement('label'), box=document.createElement('input');
    const name=row.insertCell();name.textContent=models[i].name;
    name.style.color=item.style.color=colors[Math.min(i,2)];
    for(const k of keys) cell(row,models[i],grade,k,'detail');
    box.type='checkbox';box.checked=true;
    box.onchange=()=>{
      if(!box.checked && hidden.size===ids.length-1){box.checked=true;return}
      if(box.checked) hidden.delete(i); else hidden.add(i);
      draw();
    };
    item.append(box,' '+models[i].name);
    return item;
  }));
  scores();draw();
}
function draw(){
  const lines=[...new Set([0,1,selected])].filter(i=>!hidden.has(i)).map(i=>({
    color:colors[Math.min(i,2)], curves:models[i].grades[grade].curves, name:models[i].name, index:i
  }));
  $('charts').replaceChildren(plot('gain','Chroma gain · C′ / C','Input q','q','gain'+$('level').value,lines),
    plot('tone','Tone · Output HK','Input HK','tone_x','tone_y',lines),
    plot('warp','Warp · Fraction of exposure applied','C / |J_A|','ratio','weight',lines),
    plot('solver','Neutral Protection · Physical value','Solver unit','unit','protection',lines));
}
function plot(id,title,label,xKey,yKey,lines){
  const gain=id==='gain', samples=lines[0].curves[xKey], fig=document.createElement('figure');
  const xmax=Math.max(gain?1:0,...lines.map(s=>s.curves[xKey].at(-1)));
  const ymax=Math.max(id==='tone'?xmax:1,...lines.map(s=>Math.max(...s.curves[yKey])))*1.04;
  const X=x=>54+470*x/xmax, Y=y=>221-200*y/ymax;
  let svg='<svg role="img" aria-label="'+title+'" viewBox="0 0 558 256">';
  for(let i=0;i<5;i++){
    const x=xmax*i/4,y=ymax*i/4;
    svg+='<path class="grid" d="M'+X(x)+' 21v200M54 '+Y(y)+'h470"/>'+
      '<text text-anchor="middle" x="'+X(x)+'" y="244">'+Number(x.toPrecision(3))+'</text>'+
      '<text text-anchor="end" x="46" y="'+(Y(y)+4)+'">'+Number(y.toPrecision(3))+'</text>';
  }
  if(id==='solver') svg+='<path class="ref" d="M'+X(.31)+' 21v200"/>';
  else {
    const ref=gain?1:id==='warp'?.5:0;
    svg+='<path class="ref" d="M54 '+Y(ref)+'L524 '+Y(ref||xmax)+'"/>';
  }
  for(const s of lines){
    const points=s.curves[xKey].map((x,i)=>X(x).toFixed(2)+','+Y(s.curves[yKey][i]).toFixed(2)).join(' ');
    svg+='<polyline class="series" stroke="'+s.color+'" stroke-dasharray="'+(s.index===0?'8 3':s.index===1?'3 2':'none')+'" points="'+points+'"/>';
    if(id==='warp'&&s.curves.fitted<=xmax)
      svg+='<circle cx="'+X(s.curves.fitted)+'" cy="'+Y(.5)+'" r="4" fill="'+s.color+'"/>';
  }
  fig.id=id;
  fig.innerHTML='<figcaption>'+title+'</figcaption>'+svg+'<path class="cursor" d="M0 21v200"/></svg>'+
    '<label class="slider">'+label+'<input type="range" min="0" step="1" max="'+(samples.length-1)+'"><output></output></label>'+
    '<div class="group values"></div>';
  const chart=fig.querySelector('svg'), slider=fig.querySelector('input');
  function nearest(values,x){
    return values.reduce((best,v,i)=>Math.abs(v-x)<Math.abs(values[best]-x)?i:best,0);
  }
  function inspect(i){
    const x=saved[id]=samples[i];slider.value=i;
    fig.querySelector('output').textContent=x.toFixed(id==='tone'?2:4);
    fig.querySelector('.cursor').setAttribute('transform','translate('+X(x)+' 0)');
    fig.querySelector('.values').replaceChildren(...lines.map(s=>{
      const value=document.createElement('span'), j=nearest(s.curves[xKey],x);
      value.textContent=s.curves[yKey][j].toFixed(4);value.style.color=s.color;
      value.title=s.name;value.setAttribute('aria-label',s.name+' '+value.textContent);
      return value;
    }));
  }
  slider.oninput=()=>inspect(+slider.value);
  chart.onpointerdown=chart.onpointermove=e=>{
    const point=new DOMPoint(e.clientX,e.clientY).matrixTransform(chart.getScreenCTM().inverse());
    inspect(nearest(samples,(point.x-54)*xmax/470));
  };
  inspect(nearest(samples,saved[id]));
  return fig;
}
$('winner').textContent=winner===null?'No winner was selected.':'Selected model · '+winner;
$('model').replaceChildren(...models.map((m,i)=>new Option(m.name,i)));
$('model').onchange=()=>select(+$('model').value);
$('level').onchange=draw;$('format').onchange=scores;
const header=$('head').insertRow();
for(const name of ['Model','Controls','Status',...grades.flatMap(g=>[g+' · Holdout',g+' · Validation'])]){
  const th=document.createElement('th');th.textContent=name;header.append(th);
}
for(const g of grades){
  const button=document.createElement('button');button.textContent=g;
  button.onclick=()=>{grade=g;select(selected)};$('grades').append(button);
}
select(selected);
</script></body></html>"""
