"""Offline comparison of A02's effective saturation curves and frozen XYZ replays."""
import json


def html(result):
    """Embed the measured samples, without training knots or per-pixel records."""
    grades = {}
    for name, grade in result["grades"].items():
        data = {key: grade[key] for key in ("controls", "onset", "curves")}
        for split in ("holdout", "validation"):
            data[split] = {key: grade[split][key] for key in ("total", "bins", "histogram")}
        grades[name] = data
    payload = json.dumps(grades, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return _PAGE.replace("{{grades}}", payload)


_PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>A02_1000 · Effective saturation</title>
<style>
:root{color-scheme:dark;--bg:#101418;--panel:#181e24;--grid:#354047;--text:#f1f4f5;--dim:#adbbc5;
 --mint:#72dec7;--amber:#ffbb68;--sky:#8ac9ff;--lilac:#c7a6ff}
*{box-sizing:border-box}
body{margin:auto;padding:32px clamp(12px,3vw,44px) 64px;max-width:1340px;background:var(--bg);
 color:var(--text);font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(26px,4vw,40px);line-height:1.2;letter-spacing:-.03em}
h2{font-size:22px}h3,figcaption{font-size:15px;font-weight:600}
header,.toolbar,.group{display:flex;flex-wrap:wrap;align-items:center;gap:12px}
header,.toolbar{justify-content:space-between}section{margin-top:32px}
small,p,.note{color:var(--dim);font-size:14px}p{max-width:92ch;margin:8px 0 14px}
.tag{color:var(--mint);font:600 12px/2 ui-monospace,monospace;letter-spacing:.1em}
button,select{font:inherit;border:1px solid #47545c;background:var(--panel);color:var(--text);
 border-radius:6px;padding:6px 9px;cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:var(--mint)}button[aria-pressed=true]{background:var(--mint);color:#102521;border-color:var(--mint)}
label{color:var(--dim);font-size:14px}input{accent-color:var(--mint);cursor:pointer}
#settings{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:1px;
 background:var(--grid);border:1px solid var(--grid);border-radius:10px;overflow:hidden;margin-top:18px}
#settings div{background:var(--panel);padding:10px 14px}#settings b{display:block;font:500 20px ui-monospace,monospace}
#settings div:last-child b{color:var(--amber)}
#legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin:12px 0}
#legend label{cursor:pointer;font-weight:600}#legend input{accent-color:currentColor;vertical-align:middle}
#charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
figure{background:var(--panel);border-radius:9px;padding:12px 12px 6px}
figcaption{padding:2px 6px 6px;display:flex;justify-content:space-between;gap:10px;align-items:center}
figcaption small{font-size:12px;font-weight:400}
svg{display:block;width:100%;overflow:visible;cursor:crosshair;touch-action:pan-y}
svg text{fill:var(--dim);font:12px ui-monospace,monospace}
.grid{stroke:var(--grid)}.neutral{stroke:#9aabb6;stroke-dasharray:5 4}.knee{stroke:var(--amber);stroke-dasharray:3 4}
.line{fill:none;stroke-width:2;stroke-linejoin:round}.probe{stroke:#eff6fb;opacity:.75}
.density{fill:#455664}.probe,.line,.knee{vector-effect:non-scaling-stroke}
#cursor{flex:1;min-width:110px}#readout{margin-top:14px}
.wrap{overflow:auto;border:1px solid var(--grid);border-radius:8px;margin-top:10px}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}
td,th{padding:7px 12px;border-bottom:1px solid var(--grid)}th{color:var(--dim);font-weight:500}
td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:0}
tbody tr:hover,tr.selected{background:#202b32}td button{border:0;background:none;padding:0;color:inherit;font-size:inherit}
td button:hover{text-decoration:underline}tr.selected td:first-child{color:var(--sky)}
.pos{color:var(--amber)}.neg{color:var(--mint)}
.bar{min-width:104px;position:relative;background:linear-gradient(90deg,transparent 49.6%,#71808b 49.6% 50.4%,transparent 50.4%)}
.bar i{position:absolute;top:35%;height:30%;border-radius:2px;background:currentColor}
@media(max-width:760px){body{padding-top:16px}#charts{grid-template-columns:1fr}figure{padding:9px 5px}
 #settings{grid-template-columns:repeat(2,minmax(0,1fr))}td,th{padding:6px 9px}svg text{font-size:14px}}
</style></head><body>
<header><div><div class="tag">A02_1000 / OPEN XYZ</div><h1>Effective saturation</h1></div>
<div class="group" id="grades" role="group" aria-label="Grade"></div></header>
<p>Frozen fits for the two open grades, scored with the 100-scene photographic weights. The last value below
shows where compression begins on the input axis, before Contrast and Gain.</p>
<div id="settings"></div>
<p id="coverage"></p>
<section>
<div class="toolbar"><h2>From incoming color to output</h2>
<div class="group">
<label>Compare <select id="mode"><option value="models">Models</option><option value="stages" selected>A02 stages</option>
<option value="sweep">A02 across lightness</option></select></label>
<label>J<sub>A</sub> <select id="level"></select></label>
<label>Input range <select id="zoom"><option value="1">0 – 1</option><option value=".5">0 – 0.5</option>
<option value=".2">0 – 0.2</option></select></label>
</div></div>
<p id="explanation"></p>
<div id="legend"></div>
<div id="charts"></div>
<div class="toolbar" style="margin-top:10px">
<small>Strips show A02 input weight across all lightnesses. The amber guide marks compression onset.</small>
<label>Weights <select id="split"><option value="holdout">256 holdout</option>
<option value="validation">512 replay</option></select></label></div>
<div id="readout" class="group"><label for="cursor">Input saturation q</label>
<input id="cursor" type="range" min="0" value="0" step="1"><output id="q" for="cursor"></output></div>
<div class="wrap"><table><thead><tr><th>Curve</th><th>Output q</th><th>Chroma gain</th><th>dq′ / dq</th>
<th>ΔJ<sub>A</sub></th></tr></thead><tbody id="samples"></tbody></table></div>
<p>Move over any curve to read the same input across all panels. Local slope is estimated from adjacent
samples through q = 0.999. Deselect a curve to rescale the plots.</p>
</section>
<section>
<h2>Frozen replays</h2>
<p>Errors are photo-weighted mean squared distances. Changes are relative to A02_1000 on each chart.
<span class="neg">Negative values improve the fit.</span> <span class="pos">Positive values increase error.</span>
Each bypass keeps the other settings fixed. These changes can interact and cannot be added together.</p>
<div class="wrap"><table><thead><tr><th>Replay</th><th>256 error</th><th>Δ vs A02</th>
<th>512 error</th><th>Δ vs A02</th></tr></thead><tbody id="scores"></tbody></table></div>
<p>The projection approximates A02 output saturation from input saturation on the training split.
It can have flat stretches and sharp slope changes. “A02 lightness” keeps compression’s original
J<sub>A</sub> change. “Fixed lightness” holds incoming J<sub>A</sub> throughout the global stage.
At zero lightness the projection retains A02 chroma because q alone cannot recover it.</p>
</section>
<section>
<div class="toolbar"><h2>Where the differences appear</h2>
<div class="group"><select id="comparison" aria-label="Replay"></select>
<select id="axis" aria-label="Group by"><option value="saturation">Saturation</option>
<option value="onset">A02 compression onset</option>
<option value="lightness">Lightness</option><option value="hue">Hue</option></select>
<select id="component" aria-label="Error component"><option value="delta">Total error</option>
<option value="delta_lightness">Lightness error</option>
<option value="delta_chromatic">Chromatic error</option></select></div></div>
<p>Each row contributes percentage points to the change in total A02 error. Both columns share a scale.
Bins use A02’s incoming colors so each replay is compared on the same samples.</p>
<div class="wrap"><table><thead><tr><th>Bin</th><th>256 weight</th><th colspan="2">256 contribution</th>
<th>512 weight</th><th colspan="2">512 contribution</th></tr></thead>
<tbody id="breakdown"></tbody></table></div>
</section>
<noscript>Enable JavaScript to inspect the embedded curve samples and error tables.</noscript>
<script type="application/json" id="study">{{grades}}</script>
<script type="module">
'use strict';
const $ = id => document.getElementById(id);
const study = JSON.parse($('study').textContent);
const names = {a02:'A02_1000', b25:'Original B25', lgg:'B25 LGG',
 exact_fixed:'Exact saturation · Fixed lightness', projected:'Projection · A02 lightness',
 projected_fixed:'Projection · Fixed lightness', no_contrast:'Contrast off', no_gain:'Gain off',
 no_compression:'Compression off', no_slope:'Compression slope zero', no_follow:'Follow off',
 no_global:'Global stage off'};
const panels = [['output','Output saturation','q′'],['gain','Chroma gain','C′ / C'],
 ['derivative','Local slope','dq′ / dq'],['delta_ja','Lightness change','ΔJₐ']];
const colors = ['#ffbb68','#8ac9ff','#c7a6ff','#72dec7','#fa8999','#b4d786','#ebaeff'];
const fmt = (v,n=3) => v == null ? '—' : v.toFixed(n);
const pct = v => (v>0?'+':'') + fmt(v,2) + '%';
const sign = v => v>0 ? 'pos' : v<0 ? 'neg' : '';
const cell = (v,delta=false) => '<td class="'+(delta?sign(v):'')+'">'+(delta?pct(v):fmt(v,4))+'</td>';
const dimensions = {left:56,top:12,w:500,h:190};
const {left,top,w,h} = dimensions;
let grade, lines, selectedQ=.15, samples=[], hidden=new Set();
const splitKeys = ['holdout','validation'];
function gradeAt(name) {
  grade=study[name];
  for (const button of $('grades').children) button.setAttribute('aria-pressed',button.dataset.name===name);
  const c=grade.controls;
  const settings=[['Contrast',c.saturation_contrast],['Gain (stops)',c.saturation_stops],
    ['√Strength',c.sqrt_chroma_compression_strength],['Knee',c.saturation_knee],
    ['Slope',c.compression_slope],['Follow',c.color_follows_contrast],['Input onset',grade.onset]];
  $('settings').innerHTML=settings.map(([label,v])=>'<div><small>'+label+'</small><b>'+fmt(v,4)+'</b></div>').join('');
  const [below,above]=grade.holdout.bins.onset;
  $('coverage').textContent='On the 256 holdout, A02 compresses '+fmt(100*above.mass,2)+'% of the photographic weight. '
    +'The colors below or at onset contribute '+fmt(below.scores.b25.percent,2)
    +' percentage points to original B25’s '+pct(grade.holdout.total.b25.percent)+' change in error.';
  const level=+$('level').value || 50;
  $('level').replaceChildren(...grade.curves.map(c=>new Option(c.ja,c.ja)));
  if (grade.curves.some(c=>c.ja===level)) $('level').value=String(level);
  draw();
  scores();
}
function series() {
  const mode=$('mode').value, current=grade.curves.find(c=>c.ja===+$('level').value);
  $('level').disabled=mode==='sweep';
  const line=(label,key,curve=current)=>({label,x:curve.input,...curve.series[key]});
  if(mode==='stages') {
    $('explanation').textContent='The three traces show cumulative changes after Contrast, then Gain, then Compression. Color Follows Contrast and Toning occur earlier.';
    return [line('A02 complete','a02'),line('Contrast only','contrast'),line('Contrast + Gain','saturation')];
  }
  if(mode==='sweep') {
    $('explanation').textContent='The same incoming saturation at different Jₐ values can produce different outputs. Each trace uses the complete A02 global stage.';
    return grade.curves.map(c=>line('Jₐ '+c.ja,'a02',c));
  }
  $('explanation').textContent='Each global stage sees the same rays at the chosen lightness. The projection uses a single curve with fixed Jₐ. Earlier and later stages only enter the replay scores.';
  return [line('A02_1000','a02'),line('Original B25','b25'),line('B25 LGG','lgg'),line('Projection','projected_fixed')];
}
function draw() {
  lines=series().map((s,i)=>({...s,color:colors[i]}));
  $('legend').replaceChildren(...lines.map(s=>{
    const item=document.createElement('label'), box=document.createElement('input');
    box.type='checkbox'; box.checked=!hidden.has(s.label); item.style.color=s.color;
    box.onchange=()=>{
      if (!box.checked && hidden.size===lines.length-1) {box.checked=true;return}
      if (box.checked) hidden.delete(s.label); else hidden.add(s.label);
      charts();
    };
    item.append(box,' '+s.label); return item;
  }));
  charts();
}
function charts() {
  const visible=lines.filter(l=>!hidden.has(l.label));
  const xmax=+$('zoom').value, X=q=>left+w*q/xmax;
  samples=visible[0].x.filter(q=>q<=xmax);
  $('cursor').max=samples.length-1;
  const hist=grade[$('split').value].histogram, high=Math.max(...hist.mass,1e-15);
  const density=hist.mass.map((v,i)=>{
    const l=hist.edges[i], r=Math.min(hist.edges[i+1],xmax), height=30*v/high;
    if(l>=xmax) return '';
    return '<rect class="density" x="'+X(l)+'" width="'+Math.max(0,X(r)-X(l)-.6)+'" y="'+(top+h+34-height)+'" height="'+height+'"><title>'+fmt(l,2)+' – '+fmt(r,2)+' · '+fmt(100*v,2)+'%</title></rect>';
  }).join('');
  $('charts').replaceChildren(...panels.map(([key,title,unit])=>{
    const values=visible.flatMap(s=>s[key].slice(0,samples.length)).filter(Number.isFinite);
    const lo=Math.min(0,...values), hi=Math.max(key==='delta_ja'?0:1,...values);
    const Y=y=>top+h*(hi-y)/(hi-lo||1);
    let svg='<svg viewBox="0 0 570 268" role="img" aria-label="'+title+'">';
    for(let i=0;i<=4;i++){
      const value=lo+(hi-lo||1)*i/4, y=Y(value), q=xmax*i/4, x=X(q);
      if(hi>lo||i===0) svg+='<path class="grid" d="M'+left+' '+y+'h'+w+'"/><text text-anchor="end" x="'+(left-7)+'" y="'+(y+4)+'">'+Number(value.toPrecision(3))+'</text>';
      svg+='<path class="grid" d="M'+x+' '+top+'v'+h+'"/><text text-anchor="middle" x="'+x+'" y="257">'+Number(q.toFixed(3))+'</text>';
    }
    svg+=density;
    const base=(key==='output'?0:key==='delta_ja'?0:1);
    svg+='<path class="neutral" d="M'+left+' '+Y(base)+'L'+X(xmax)+' '+Y(key==='output'?xmax:base)+'"/>';
    if(grade.onset<=xmax) svg+='<path class="knee" d="M'+X(grade.onset)+' '+top+'v'+(h+34)+'"><title>Compression begins at '+fmt(grade.onset,4)+'</title></path>';
    for(const s of [...visible].reverse()) {
      const points=samples.map((q,i)=>[X(q),Y(s[key][i])].map(v=>v.toFixed(3)).join(',')).join(' ');
      svg+='<polyline class="line" stroke="'+s.color+'" points="'+points+'"><title>'+s.label+'</title></polyline>';
    }
    svg+='<path class="probe" d="M0 '+top+'v'+(h+34)+'"/></svg>';
    const fig=document.createElement('figure');
    fig.innerHTML='<figcaption>'+title+'<small>'+unit+'</small></figcaption>'+svg;
    const node=fig.querySelector('svg');
    node.onpointermove=node.onpointerdown=e=>{
      const point=new DOMPoint(e.clientX,e.clientY).matrixTransform(node.getScreenCTM().inverse());
      inspect((point.x-left)*xmax/w);
    };
    return fig;
  }));
  inspect(selectedQ);
}
function inspect(q) {
  let i=0;
  for(let j=1;j<samples.length;j++) if(Math.abs(samples[j]-q)<Math.abs(samples[i]-q)) i=j;
  selectedQ=samples[i]; $('cursor').value=i; $('q').textContent=fmt(selectedQ,4);
  const x=left+w*selectedQ/+$('zoom').value;
  for (const path of document.querySelectorAll('.probe')) path.setAttribute('transform','translate('+x+' 0)');
  $('samples').innerHTML=lines.filter(s=>!hidden.has(s.label)).map(s=>'<tr><td style="color:'+s.color+'">'+s.label+'</td>'+
    panels.map(([key])=>cell(s[key][i])).join('')+'</tr>').join('');
}
function scores() {
  const current=$('comparison').value;
  $('scores').replaceChildren(...Object.entries(names).map(([key,label])=>{
    const row=document.createElement('tr');
    if(current===key) row.className='selected';
    row.innerHTML='<td></td>'+splitKeys.map(split=>{
      const v=grade[split].total[key];return cell(v.mse)+cell(v.percent,true);
    }).join('');
    if(key==='a02') row.cells[0].textContent=label;
    else {
      const btn=document.createElement('button');btn.textContent=label;
      btn.onclick=()=>{$('comparison').value=key;scores()};
      row.cells[0].append(btn);
    }
    return row;
  }));
  breakdown();
}
function breakdown() {
  const key=$('comparison').value, field=$('component').value;
  const rows=splitKeys.map(split=>{
    const data=grade[split];
    return data.bins[$('axis').value].map(bin=>({label:bin.label,mass:bin.mass,
      diff:100*bin.scores[key][field]/data.total.a02.mse}));
  });
  const peak=Math.max(1e-9,...rows.flat().map(x=>Math.abs(x.diff)));
  $('breakdown').replaceChildren(...rows[0].map((entry,i)=>{
    const tr=document.createElement('tr');
    tr.innerHTML='<td></td>'+rows.map(r=>{
      const b=r[i], width=50*Math.abs(b.diff)/peak, start=b.diff<0?50-width:50;
      return '<td>'+fmt(100*b.mass,2)+'%</td><td class="bar"><i class="'+sign(b.diff)+'" style="left:'+start+'%;width:'+width+'%"></i></td>'+cell(b.diff,true);
    }).join('');
    tr.cells[0].textContent=entry.label;
    return tr;
  }));
}
for(const name of Object.keys(study)){
  const button=document.createElement('button');button.dataset.name=name;button.textContent=name;
  button.onclick=()=>gradeAt(name);$('grades').append(button);
}
for(const [key,label] of Object.entries(names)) if(key!=='a02') $('comparison').add(new Option(label,key));
$('cursor').oninput=()=>inspect(samples[+$('cursor').value]);
$('mode').onchange=()=>{hidden.clear();draw()};
$('level').onchange=draw; $('split').onchange=charts; $('zoom').onchange=charts;
$('comparison').onchange=scores; $('component').onchange=breakdown; $('axis').onchange=breakdown;
gradeAt('ev0-rgc-8547');
</script></body></html>"""
