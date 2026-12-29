"""Build the standalone B17 shoulder and Density comparison."""
import argparse
import json
from pathlib import Path

from . import b16_capacity, b16_model, b16_view, b17_capacity, chart


def payload(study, accuracy):
    curves = b16_capacity.tables()
    if accuracy["shape"] != list(curves.shape) or accuracy["bytes"] != curves.nbytes:
        raise ValueError("Gamut table mismatch")
    order = [(p["grade"], p["weight"]) for p in study["models"]["A-original"]["pairs"]]
    if len(set(order)) != 14 or len(order) != 14:
        raise ValueError("Expected 14 paired B17 fits")
    models = []
    for path in b17_capacity.PATHS:
        for family in ("B16", "A", "C", "D"):
            name = f"{family}-{path}"
            item = study["models"][name]
            pairs = {(p["grade"], p["weight"]): p for p in item["pairs"]}
            if pairs.keys() != set(order) or len(item["pairs"]) != len(order):
                raise ValueError(f"Unpaired B17 examples for {name}")
            keys = ["holdout", "validation", "output"]
            if family == "A":
                keys.append("output_b")
            rows = [{k: pairs[p][k] for k in keys} for p in order]
            comparisons = {}
            for reference in ("original", "baseline", "simple"):
                key = "vs_" + reference
                if key in item:
                    diff = item[key]
                    comparisons[reference] = dict(holdout=diff["holdout"], validation=diff["validation"],
                                                  fit=diff["fit"], photo=diff["photo"]["holdout"],
                                                  uniform=diff["uniform"]["holdout"], wins=diff["wins"])
            models.append(dict(family=family, path=path, summary=item["summary"], comparisons=comparisons, rows=rows))
    checks = [[i, h, j, float(b16_capacity.capacity(h, j, gamut))]
              for i, gamut in enumerate(b16_capacity.GAMUTS) for h, j in ((0, 2), (32, 100), (144, 180), (270, 300))]
    conversions = [[k, r, *map(float, b17_capacity.from_b(k, r))] for k in (0., .25, .65, .97, .99999)
                   for r in (.125, .2, .25, .7, .98999, .99)]
    return dict(models=models, order=order, curves=curves.tolist(), checks=checks, conversions=conversions,
                aw=chart.AW, gamma=chart.GAMMA, anchor=b16_model.design("original").locations[5],
                budget=study["budget"], penalty=study["penalty"], winner=study["winner"], simple=study["simple"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "accuracy", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    data = payload(json.loads(args.study.read_text()), json.loads(args.accuracy.read_text()))
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "index.html").write_text(HTML.replace("__DATA__", encoded), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>B17 · Gamut compression</title>
<style>
""" + b16_view.STYLES + r"""
:root{--active:var(--original)}
[hidden]{display:none!important}
body.shared{--active:var(--shared)}
main{max-width:1320px}
main input{accent-color:var(--active)}
input[type=range]{accent-color:var(--active);display:block}
input[type=checkbox]{margin:0 5px 0 0;vertical-align:middle}
header{margin-bottom:20px}
header p{max-width:90ch}
.board{grid-template-columns:minmax(220px,.67fr) repeat(2,minmax(0,1.25fr))}
.config{gap:12px}
.config label{cursor:pointer}
.config select{width:100%}
.config output{color:var(--active)}
.config>label{font-size:12px;color:var(--muted)}
.config small{font-size:12px}
.plot{display:flex;flex-direction:column;gap:9px}
.plot svg{margin:0 auto}
.plot figcaption{margin-top:auto}
.plot .line{font-size:12px;color:var(--muted)}
.plot strong{color:var(--active)}
.legend{font-size:12px;color:var(--muted);display:flex;gap:10px;flex-wrap:wrap}
.legend span:before{display:inline-block;content:"";width:15px;border-top:2px solid;vertical-align:middle;margin-right:5px}
.legend span:first-child{color:var(--active)}
.legend span:last-child{color:var(--baseline)}
.legend span:last-child:before{border-top-style:dashed}
#shoulder{touch-action:none;user-select:none;cursor:crosshair}
#shoulder [data-handle]{cursor:grab}
#shoulder [data-handle=edge]{cursor:ns-resize}
#shoulder g:hover circle:first-child{fill-opacity:.5}
#shoulder g text{fill:var(--fg);font-weight:600;paint-order:stroke;stroke:var(--panel);stroke-width:3px}
#slice{margin-top:0}
.probe{display:grid;grid-template-columns:1fr .9fr .9fr .9fr 1fr;gap:18px;margin-top:14px;align-items:center}
.probe>div,.probe label{font-size:14px;min-width:0}
.probe select{width:100%}
.probe .line{gap:3px}
#reset{margin-left:auto}
#basis{font-size:12px;padding:5px}
#workbench{scroll-margin-top:10px}
.results h2{margin-bottom:4px}
.compact td{padding:7px 10px}
#convert{font-size:12px;padding:3px 7px}
@media(max-width:1040px){
 .board{grid-template-columns:1fr 1fr}
 .config{grid-column:1/-1;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));align-items:center}
 .config .line:first-child,.config small{grid-column:span 2}
 .config .rule{display:none}
 .config>div .line{gap:3px}
 .config small{margin:0}
 .probe{grid-template-columns:repeat(3,minmax(0,1fr))}
}
@media(max-width:740px){
 .config,.probe{grid-template-columns:repeat(2,minmax(0,1fr))}
 .probe h3{grid-column:1/-1}
 .plot svg{max-width:490px}
 .config .line:first-child{grid-column:1/-1}
 .plot h3{font-size:15px}
 .config>div .line{font-size:13px}
 .mini{font-size:11px}
 .mini td,.mini th{padding:5px 3px}
 .mini th{font-size:11px}
}
</style>
</head>
<body>
<main>
<header>
  <div class="tag">Perceptual Grade &nbsp; / &nbsp; T17 Output &nbsp; / &nbsp; B17</div>
  <h1>Gamut compression</h1>
  <p>Drag the knee to set where compression starts. Move the edge marker up or down to see how much
    color survives at the gamut boundary. Then change Density to follow the color through the hue slice.</p>
</header>
<section class="board" id="workbench" aria-label="Compression explorer">
  <div class="config panel">
    <div class="line"><label><input type="checkbox" id="enabled" checked>Compression</label><button id="reset">Reset</button></div>
    <label>Shoulder
      <select id="layout">
        <option value="A">A · Knee + Softness</option>
        <option value="B">B · Edge + Protection</option>
        <option value="C">C · Knee + Edge + Shape</option>
        <option value="D">D · Knee + Edge + Tail</option>
      </select></label>
    <label>Density path
      <select id="path">
        <option value="original">Original Lightness</option>
        <option value="shared">Shared Path</option>
      </select></label>
    <hr class="rule">
    <div><div class="line"><label for="knee" id="kName">Knee</label><output for="knee"></output></div>
      <input type="range" min="0" max=".99999" step=".00001" value=".65" id="knee"></div>
    <div><div class="line"><label for="edge">Edge Retention</label><output for="edge"></output></div>
      <input type="range" min=".125" max=".99" step=".00001" value=".25" id="edge"></div>
    <div id="third"><div class="line"><label for="shape" id="zName">Shape</label><output for="shape"></output></div>
      <input type="range" min="-1" max="1" step=".001" value="0" id="shape"></div>
    <div><div class="line"><label for="density">Density</label><output for="density"></output></div>
      <input type="range" min="-1" max="1" step=".001" value=".65" id="density"></div>
    <small>Layout changes keep every slider in place. The example starts enabled at +0.65 Density. Resolve starts with compression off and Density at zero.</small>
  </div>
  <figure class="plot panel">
    <div class="line"><h3>Shoulder</h3><div class="legend"><span id="activeLabel"></span><span>B16</span></div></div>
    <svg id="shoulder" viewBox="0 0 430 268" role="img" aria-label="Output versus input as percentages of gamut capacity"></svg>
    <div class="line"><span id="kRead"></span><span id="eRead"></span></div>
    <hr class="rule">
    <figcaption id="description"></figcaption>
    <div class="line" id="swap"><small id="conversion"></small><button id="convert"></button></div>
  </figure>
  <figure class="plot panel">
    <div class="line"><h3>Hue slice</h3>
      <label>Compare <select id="basis"><option value="full">B16 at full Strength</option>
        <option value="fit">B16 fitted Output</option></select></label></div>
    <svg id="slice" viewBox="0 0 430 268" role="img" aria-label="Chroma and lightness along the selected Density path"></svg>
    <div class="scroll"><table class="mini">
      <thead><tr><th>Sample</th><th>Lightness</th><th>Chroma</th><th>Gamut used</th></tr></thead>
      <tbody id="values"></tbody></table></div>
    <figcaption id="pathNote"></figcaption>
  </figure>
</section>
<section class="probe panel" aria-label="Input color">
  <h3>Input color</h3>
  <select id="gamut" aria-label="Target gamut"><option value="0">ACEScg AP1</option><option value="1">Rec.2020</option><option value="2">Rec.709</option></select>
  <div><div class="line"><label for="hue">Hue</label><output for="hue"></output></div>
    <input type="range" min="0" max="360" value="32" id="hue"></div>
  <div><div class="line"><label for="level">Lightness J<sub>A</sub></label><output for="level"></output></div>
    <input type="range" min="1" max="300" value="100" id="level"></div>
  <div><div class="line"><label for="ratio">Gamut used</label><output for="ratio"></output></div>
    <input type="range" min="0" max="3" step=".001" value="1.6" id="ratio"></div>
</section>
<section class="results">
  <div class="line picker"><h2>Try a fitted shoulder</h2><select id="pair" aria-label="Look and weighting"></select></div>
  <p>Load the fitted Output settings for one look. The orange line follows the matching B16 fit.
    A and B describe the same curve in different coordinates. Both use A’s fitted results.</p>
  <div class="panel scroll"><table class="compact"><thead><tr><th>Model and path</th><th>Knee</th>
    <th>Edge Retention</th><th>Strength</th><th>Shape / Tail</th><th>Density</th>
    <th>Holdout</th><th>Independent</th><th>Load Output</th></tr></thead><tbody id="example"></tbody></table></div>
</section>
<section class="results">
  <div class="tag">Matched short fits</div>
  <div class="line picker"><h2>How the shoulders compare</h2>
    <label>Reference <select id="reference"><option value="original">B16 · Original Lightness</option>
      <option value="baseline">B16 · Same Density path</option>
      <option value="simple">A/B · Same Density path</option></select></label>
  </div>
  <p id="method"></p><p id="leaders"></p>
  <div class="panel">
    <div class="scroll"><table class="compact"><thead><tr><th>Model and path</th><th>Training</th><th>Photo holdout</th><th>Uniform holdout</th>
      <th>All holdouts</th><th>Independent</th><th>Holdout wins</th></tr></thead><tbody id="scores"></tbody></table></div>
    <small>Each percentage is the mean paired change in squared perceptual error against the selected reference.
      Lower is better. Each look has both a photo and a uniform weighting.</small>
  </div>
  <div class="duo">
    <div class="panel"><h3>Negative AP1 channels before clipping</h3>
      <div class="scroll"><table><thead><tr><th>Model and path</th><th>At fit</th><th>Enabled</th><th>−1</th><th>+1</th></tr></thead>
        <tbody id="outside"></tbody></table></div>
      <small>Share of pixels with any negative channel. Enabled includes only positive input lightness and forces B16 Strength to 1. The last two columns also set Density to its extremes. B16 lacks the −1 probe.</small>
    </div>
    <div class="panel"><h3>Slider response and travel</h3>
      <div class="scroll"><table><thead><tr><th>Model and path</th><th>Density</th><th>Shape / Tail</th><th>Hits</th><th>Near</th></tr></thead>
        <tbody id="travel"></tbody></table></div>
      <small>RMS perceptual change on holdout pixels for a 0.10 slider move. Hits count non-default endpoints on active sliders. Near counts additional sliders within 5%.</small>
    </div>
  </div>
</section>
<footer>Perceptual Grade &nbsp; / &nbsp; T17 &nbsp; · &nbsp; B17 &nbsp; · &nbsp; Linear XYZ D65 &nbsp; · &nbsp; 203-nit reference white</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
""" + b16_view.COMMON + b16_view.BOUNDARY + b16_view.PLOT_HELPERS + r"""

const clamp=(x,min,max)=>Math.min(max,Math.max(min,x));
const value=id=>+get(id).value;
const pct=(x,n=1)=>fmt(100*x,n)+'%';
const headroom=r=>r<=.25 ? .2625+(.25-r)*.6125/.125 : 1e-7+(.99-r)*(.2625-1e-7)/.74;
const rawEdge=h=>h>=.2625 ? .25-(h-.2625)*.125/.6125 : .99-(h-1e-7)*.74/(.2625-1e-7);
const spanBounds=h=>[Math.max(1e-5,h/.875),Math.min(1,h/.01)];
function fromB(k,r) {
  const h=headroom(r), [low,high]=spanBounds(h);
  const t=k<=.65?1-13/14*k/.65:(.99999-k)/(14*(.99999-.65));
  const span=low+(high-low)*t;
  return [1-span,1-h/span];
}
function toB(k,r) {
  const span=1-k, h=clamp(span*(1-r),1e-7,.875), [low,high]=spanBounds(h);
  const t=high>low?(span-low)/(high-low):1/14;
  const protection=t>=1/14?(1-t)*.65*14/13:.99999-t*14*(.99999-.65);
  return [clamp(protection,0,.99999),clamp(rawEdge(h),.125,.99)];
}
function shoulder(u,{layout,k,r,z,strength=1}) {
  if(!strength || u<=k)return u;
  const x=(u-k)/(1-k), outside=x>1;
  let y=outside?1/x:x, p=-Math.LN2/Math.log(r);
  if(layout==='D' && outside)y/=1+z*(.75-.15*z)*(1-y)**3;
  let terms=y**p;
  if(layout==='C'){
    const q=.5+(outside?-.25:.25)*z;
    p*=2;
    terms=2*y**(p*q)+y**p;
  }
  const v=k+Math.min(1-k,u-k)*Math.exp(-Math.log1p(terms)/p);
  return (1-strength)*u+strength*v;
}
function settings(){
  const layout=get('layout').value, raw=[value('knee'),value('edge')];
  const [k,r]=layout==='B'?fromB(...raw):raw;
  const path=get('path').value, density=value('density');
  const selected={key:path,label:'B17 · '+layout,layout,k,r,z:value('shape'),density,strength:+get('enabled').checked};
  const baseline={key:'baseline',label:'B16',k,r:.25,density,strength:1};
  if(get('basis').value==='fit'){
    const fit=models.find(m=>m.family==='B16' && m.path===path).rows[value('pair')].output;
    baseline.k=fit.compression_knee;
    baseline.strength=fit.compression_strength;
    baseline.density=fit.compression_density;
  }
  return [selected,baseline];
}
const X=u=>48+122*u;
function drawShoulder([model,baseline],u) {
  const {k,r,key,strength}=model, edge=k+(1-k)*r;
  const top=Math.max(1,Math.ceil(4*Math.max(shoulder(3,model),shoulder(3,baseline)))/4);
  const Y=v=>224-198*v/top;
  const step=top>=2 ? .5 : .25;
  let html=text(7,12,'Output gamut used','start')+text(230,264,'Input gamut used');
  for(let y=0;y<=top;y+=step)html+=line(X(0),Y(y),X(3),Y(y))+text(40,Y(y)+4,pct(y,0),'end');
  for(let x=0;x<=3;x+=.5)html+=line(X(x),Y(0),X(x),Y(top))+text(X(x),243,pct(x,0));
  html+=line(X(0),Y(0),X(top),Y(top),'#adbac4','3 5');
  html+=line(X(1),Y(0),X(1),Y(top),'#c3d1db')+line(X(0),Y(1),X(3),Y(1),'#c3d1db');
  for(const m of [model,baseline]){
    const points=grid(360,t=>[X(3*t),Y(shoulder(3*t,m))]);
    html+=drawPath(points,ink(m.key),m===model?3:1.8,m===model?'':'5 5');
  }
  html+=line(X(u),Y(0),X(u),Y(shoulder(u,model)),'#c6d6de','4 3');
  html+=dot(X(u),Y(shoulder(u,model)),'input',5);
  function handle(id,x,y,dx,dy,align){
    const name=id==='knee'?'Knee':'Edge';
    return `<g data-handle="${id}" transform="translate(${x},${y})">
      <circle r="13" fill="${ink(key)}" fill-opacity=".17"/>
      <circle r="6.5" fill="${ink(key)}" stroke="#101417" stroke-width="2"/>
      ${text(dx,dy,name,align)}</g>`;
  }
  if(strength){
    html+=handle('knee',X(k),Y(k),k<.36?12:-12,k<.36?-12:18,k<.36?'start':'end');
    html+=handle('edge',X(1),Y(edge),15,-11,'start');
  }
  get('shoulder').innerHTML=html;
  get('shoulder').dataset.top=top;
  get('kRead').innerHTML='Knee <strong>'+pct(k,3)+'</strong>';
  get('eRead').innerHTML='At 100% input <strong>'+pct(strength?edge:1,3)+'</strong>';
}
function drawSlice(pair,g,h,j,u) {
  const B=level=>boundary(g,h,level), start=B(j), a=data.anchor, F=j<a?2*a-a*a/j:j;
  const point=(level,usage)=>({level,usage,chroma:usage*B(level)});
  const source=point(j,u);
  const traces=pair.map(model=>{
    const target=shoulder(u,model);
    return grid(96,t=>{
      const v=u+(target-u)*t;
      if(!model.density||v===u)return point(j,v);
      const axis=F+.9*model.density/Math.max(.45,model.k)*(v-u)*start;
      const moved=pair[0].key==='shared'
        ?j*2**(4*model.density*(v/(1+v)-u/(1+u)))
        :axis<a?a*a/(2*a-axis):axis;
      return point(moved,v);
    });
  });
  const ys=scale(1.1*Math.max(...traces.flat().map(p=>p.level)),4);
  const edge=grid(180,t=>[B(ys.top*t),ys.top*t]);
  const xs=scale(1.05*Math.max(...traces.flat().map(p=>p.chroma),...edge.map(p=>p[0])),5);
  const X=c=>46+366*c/xs.top, Y=l=>224-198*l/ys.top, xy=p=>[X(p.chroma),Y(p.level)];
  let html=text(7,12,'Lightness Jₐ','start')+text(230,264,'Chroma');
  for(const y of ys.ticks)html+=line(X(0),Y(y),412,Y(y))+text(38,Y(y)+4,tick(y),'end');
  for(const c of xs.ticks)html+=line(X(c),26,X(c),224)+text(X(c),243,tick(c));
  const contour=edge.map(([c,j])=>[X(c),Y(j)]);
  html+=drawPath([...contour,[X(0),Y(ys.top)]],'none',0,'','#a0c4dd16');
  html+=drawPath(contour,'#c3d1db',1.6);
  html+=drawPath(edge.map(([c,j])=>[X(c*pair[0].k),Y(j)]),'#91a4b3',1.25,'4 5');
  for(const [i,points] of traces.entries())html+=drawPath(points.map(xy),ink(pair[i].key),i?2:3,i?'5 5':'');
  for(const [i,points] of traces.entries())html+=dot(...xy(points.at(-1)),pair[i].key,i?4:7);
  html+=dot(...xy(source),'input',5);
  get('slice').innerHTML=html;
  const rows=[source,...traces.map(points=>points.at(-1))];
  get('values').innerHTML=rows.map(({level,chroma,usage},i)=>`<tr
    data-level="${level}" data-chroma="${chroma}" data-capacity="${B(level)}" data-usage="${usage}">
    <td>${badge([input,...pair][i])}</td><td>${fmt(level,2)}</td><td>${fmt(chroma,2)}</td>
    <td class="${usage>1?'over':''}">${pct(usage,2)}</td></tr>`).join('');
  const label=get('pair').selectedOptions[0].text;
  get('pathNote').textContent='The white dot is the input. Shading shows the gamut at this hue. The dashed gray line marks the knee. '+
    (get('basis').value==='fit'?'B16 uses '+label+'.':'B16 uses the same knee and Density.');
}
const descriptions={
  A:'Edge Retention sets the fraction of the distance from knee to edge that remains at 100% input. A higher value keeps more color.',
  B:'Edge Retention fixes the output at 100% input. Raise Protection to leave more of the lower range untouched while holding that target.',
  C:'Shape redistributes compression around the edge. Positive values retain more color below 100% and less above. The edge stays fixed.',
  D:'Tail affects only colors beyond the gamut. Raise it to let far-out colors reach the boundary sooner. The inner curve stays fixed.'
};
function paint(){
  const pair=settings(), {layout,key,k,r,strength}=pair[0], b=layout==='B';
  const [g,h,j,u]=['gamut','hue','level','ratio'].map(value);
  document.body.classList.toggle('shared',key==='shared');
  get('activeLabel').textContent=strength?'B17 · '+layout:'Bypass';
  get('kName').textContent=b?'Protection':'Knee';
  get('third').hidden=layout==='A'||b;
  get('zName').textContent=layout==='C'?'Shape':'Tail';
  get('description').textContent=strength?descriptions[layout]:'Compression is off. The selected shoulder and Density settings take effect when enabled.';
  get('swap').hidden=!get('third').hidden;
  const converted=b?[k,r]:toB(k,r);
  get('conversion').textContent=(b?'A · Knee ':'B · Protection ')+fmt(converted[0],5)+'  /  Edge '+fmt(converted[1],5);
  get('convert').textContent=b?'Convert to A':'Convert to B';
  const labels={hue:h+'°',level:j,ratio:pct(u),knee:fmt(value('knee'),5),edge:fmt(value('edge'),5),
    shape:signed(value('shape'),3),density:signed(value('density'),3)};
  for(const el of document.querySelectorAll('output'))el.value=labels[el.getAttribute('for')];
  drawShoulder(pair,u);
  drawSlice(pair,g,h,j,u);
}
function setRaw([k,r]){
  get('knee').value=k;
  get('edge').value=r;
}
get('convert').onclick=()=>{
  const {k,r,layout}=settings()[0], b=layout==='B';
  get('layout').value=b?'A':'B';
  setRaw(b?[k,r]:toB(k,r));
  paint();
};
for(const el of document.querySelectorAll('input'))el.oninput=paint;
for(const id of ['layout','path','basis','gamut'])get(id).onchange=paint;
get('reset').onclick=()=>{
  for(const el of document.querySelectorAll('input[type=range]'))el.value=el.defaultValue;
  get('enabled').checked=true;
  for(const id of ['layout','path','basis','gamut'])get(id).selectedIndex=0;
  paint();
};

const plot=get('shoulder');
let drag;
plot.onpointerdown=event=>{
  const handle=event.target.closest('[data-handle]')?.dataset.handle;
  const {k,r,layout}=settings()[0];
  drag={handle,k,r,layout,top:+plot.dataset.top};
  plot.setPointerCapture(event.pointerId);
  if(!handle)adjust(event);
};
function adjust(event){
  if(!plot.hasPointerCapture(event.pointerId))return;
  const {x,y}=new DOMPoint(event.clientX,event.clientY).matrixTransform(plot.getScreenCTM().inverse());
  const {handle,k,r,layout,top}=drag, u=(x-X(0))/122, v=(224-y)*top/198;
  if(!handle)get('ratio').value=u;
  else if(handle==='edge'){
    get('edge').value=layout==='B'?rawEdge(1-v):(v-k)/(1-k);
  }else if(layout==='B'){
    const h=(1-k)*(1-r);
    const span=clamp(1-u,...spanBounds(h));
    setRaw(toB(1-span,1-h/span));
  }else get('knee').value=u;
  paint();
}
plot.onpointermove=adjust;

const label=m=>(m.family==='A'?'A/B':m.family)+' · '+(m.path==='original'?'Original Lightness':'Shared Path');
function table(id,rows,cell){
  get(id).innerHTML=rows.map(m=>`<tr><td>${badge({key:m.path,label:label(m)})}</td>${
    cell(m).map(v=>`<td>${v}</td>`).join('')}</tr>`).join('');
}
const change=x=>signed(x)+'%';
const totals=obj=>Object.values(obj).reduce((a,b)=>a+b,0);
const percentage=(n,total)=>`<span title="${num(n)} / ${num(total)}">${pct(n/total,3)}</span>`;
get('method').textContent=`Seven ACES looks use fixed T17 landmarks, ${data.budget[0]} matched starts, up to ${data.budget[1]} iterations and a ${data.penalty} Grade travel penalty. Training scores determine fitted settings.`;
const ranked=key=>label(models.find(m=>m.family+'-'+m.path===key));
get('leaders').textContent=`Relative to B16 Original Lightness, ${ranked(data.winner)} leads on holdout. The best three-slider layout is ${ranked(data.simple)}. These short fits give a provisional ranking.`;
function showScores(){
  const ref=get('reference').value;
  const compared=models.filter(m=>ref==='original' ? m.family!=='B16'||m.path==='shared'
    : m.family!=='B16' && (ref!=='simple'||m.family!=='A'));
  table('scores',compared,({comparisons})=>{
    const diff=comparisons[ref];
    return [change(diff.fit),change(diff.photo),change(diff.uniform),
      `<b>${change(diff.holdout)}</b>`,change(diff.validation),diff.wins+'/'+order.length];
  });
}
get('reference').onchange=showScores;
showScores();
table('outside',models,({summary:s,family})=>[
  percentage(s.negative,s.retained),percentage(s.full_negative,s.full_eligible),
  family==='B16'?'—':percentage(s.brightest_negative,s.full_eligible),percentage(s.darkest_negative,s.full_eligible)]);
table('travel',models,({summary:s,family})=>[
  fmt(s.density_rms,5),['C','D'].includes(family)?fmt(s.shape_rms,5):'—',totals(s.endpoints),totals(s.near)]);
for(const [i,[grade,weight]] of order.entries())get('pair').add(new Option(grade+'  ·  '+weight,i));
function showPair(){
  table('example',models,({rows,path,family})=>{
    const row=rows[value('pair')], opt=row.output;
    const button=id=>`<button type="button" data-layout="${id}" data-path="${path}">${id==='B16'?'Compare':id}</button>`;
    return [fmt(opt.compression_knee,5),family==='B16'?'—':fmt(opt.compression_edge,5),
      family==='B16'?fmt(opt.compression_strength,5):'—',
      ['C','D'].includes(family)?signed(opt.compression_shape,5):'—',
      signed(opt.compression_density,5),row.holdout.toPrecision(5),row.validation.toPrecision(5),
      family==='A'?button('A')+' '+button('B'):button(family)];
  });
  paint();
}
get('pair').onchange=showPair;
get('example').onclick=event=>{
  const {layout,path}=event.target.dataset;
  if(!layout)return;
  get('gamut').value=0;
  get('path').value=path;
  get('basis').value='fit';
  if(layout!=='B16'){
    const family=layout==='B'?'A':layout;
    const row=models.find(m=>m.family===family && m.path===path).rows[value('pair')];
    const out=layout==='B'?row.output_b:row.output;
    get('layout').value=layout;
    get('enabled').checked=true;
    for(const id of ['knee','edge','shape','density'])get(id).value=out['compression_'+id];
  }
  paint();
  get('workbench').scrollIntoView({block:'start'});
};
showPair();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
