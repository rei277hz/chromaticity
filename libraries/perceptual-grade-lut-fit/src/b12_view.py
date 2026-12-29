"""Compare archived B12 Output and the open AP1 cone on a shared hue slice."""
import argparse
import base64
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from . import b12_capacity, b12_model, chart, stages


def example_design():
    """Retain B12-001's two Output dependencies even without a study report."""
    design = b12_model.Design(seed=1, expanded_ranges=("slope",))
    locations = list(design.locations)
    locations[5] = 89.47356475796533  # Join of the shadow and linear Density paths.
    return replace(design, locations=tuple(locations))


def _shoulder(design, controls, label):
    if controls.clip_negative:
        raise ValueError("The chart comparison requires unclipped B12-001 Output")
    knee = controls.saturation_knee
    return dict(label=label, strength=controls.sqrt_chroma_compression_strength,
                position=knee, knee=stages.chroma_slope.raw_saturation(knee),
                density=controls.compression_density,
                slope=controls.compression_density * design.density_limit(knee))


def _reference(report):
    model = report["models"]["B12-001"]
    design = b12_model.Design.read(model["design"])
    if design.key != "B12-001" or design.compression_id != "base":
        raise ValueError("Expected the B12-001 half-power shoulder")
    fits = []
    for grade, weights in sorted(model["settings"].items()):
        if all(weights[w]["output"] is None for w in ("photo", "uniform")):
            continue
        for weight in ("photo", "uniform"):
            output = weights[weight]["output"]
            if output is None:
                raise ValueError(f"Missing B12-001 {weight} Output for {grade}")
            fits.append(_shoulder(design, b12_model.OutputSettings(**output), f"{grade} · {weight}"))
    if len(fits) != 14:
        raise ValueError("Expected both weightings of the seven B12-001 display looks")
    return design, fits


def render(report=None):
    design, fits = _reference(report) if report is not None else (example_design(), [])
    # Embed the same compact C/r table the model uses. Sample it at the
    # selected hue and lightness in the browser, including beyond SDR.
    table = np.asarray(b12_capacity._table(), dtype="<f4")
    data = dict(
        fits=fits,
        example=_shoulder(design, b12_model.OutputSettings(1., .65, .25), "Example"),
        atlasBytes=table.nbytes,
        atlas=base64.b64encode(table.tobytes()).decode("ascii"),
        columns=table.shape[1],
        aw=chart.AW,
        gamma=chart.GAMMA,
        shadow=design.locations[5],
        slopes=[b12_model.capacity_density_limit(design, i / 100.) for i in range(200)],
        defaults=asdict(b12_model.CapacityOutputSettings()),
    )
    packed = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return _PAGE.replace("{{data}}", packed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text()) if args.report else None
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.html").write_text(render(report), encoding="utf-8")


_PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>B12 · Chroma compression</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#111618;color:#edf2ee;font:16px/1.45 system-ui,sans-serif}
main{max-width:1540px;margin:auto;padding:26px 20px} h1{font-size:clamp(26px,4vw,40px);margin:4px 0}
small,p,figcaption{color:#b8c4c3} small{letter-spacing:.12em} p{margin:5px 0 20px}
section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr)) 248px;gap:15px;align-items:start}
figure,form{margin:0;background:#1b2326;border-radius:12px;padding:18px}
svg{display:block;width:100%;font:17px system-ui;fill:#bac7c5;margin:8px 0} polyline{fill:none;stroke-width:2.5}
.ap1{color:#b4bfc5}.knee{color:#72decd}.limit{color:#f7bd76}.mapped{color:#ef9ec6}
nav,footer,header{display:flex;gap:12px;flex-wrap:wrap;font-size:14px;align-items:center}
nav{font-size:13px;gap:10px;margin-top:12px}
header{margin-bottom:14px;gap:10px 24px}header div{max-width:100%}
.control{margin:12px 0} output{float:right;font-variant-numeric:tabular-nums;color:#8ce7d9}
input{display:block;width:100%;margin:6px 0 0;accent-color:#72decd}
hr{border:0;border-top:1px solid #405056;margin:17px 0}
button{color:inherit;background:#293639;padding:7px 12px;border:1px solid #536364;border-radius:5px;cursor:pointer}
button:hover{background:#384748} figcaption{font-size:14px;margin-top:8px}
.values{font-variant-numeric:tabular-nums;line-height:1.8} .values span{display:inline-block;margin-right:14px}
h2{font-size:21px;margin:0 0 4px}
select{max-width:100%;background:#1b2326;color:inherit;padding:7px;border:1px solid #536364;border-radius:5px;font:inherit}
#cost{font-size:14px;margin-top:14px}
@media(max-width:1160px){section{grid-template-columns:repeat(2,minmax(0,1fr))}
form{grid-column:1/-1;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:30px}
hr{display:none}footer{grid-column:1/-1}}
@media(max-width:780px){section{grid-template-columns:100%;gap:12px}form{display:block}figure,form{padding:12px}}
</style>
<main>
<small>B12 &nbsp; / &nbsp; NODE OUTPUT &nbsp; · &nbsp; AP1</small>
<h1>Chroma compression</h1>
<p>Compare one sample after Warp Exposure. The pink path shows how Density moves it as chroma falls.
Both plots expand to keep the input and outputs visible.</p>
<header>
<div id="choice" hidden>
<label for="fit">B12-001 look and weighting &nbsp;</label><select id="fit"></select>
</div>
<div><label for="range">HDR view · |J<sub>A</sub>| &nbsp;</label>
<select id="range"><option>250</option><option>500</option><option>1000</option><option>2000</option><option>5000</option></select></div>
<span>100 = reference white at 203 nits · View range affects only the plots and sample sliders.</span>
</header>
<section>
<figure id="original">
<h2>B12-001</h2>
<small id="source">EXAMPLE SETTINGS · ARCHIVED MODEL</small>
<nav><span class="ap1">┄ AP1 capacity</span><span class="knee">━ Knee</span><span>○ Input</span><span class="mapped">● Output</span></nav>
<svg id="original-chart" viewBox="0 0 600 418" role="img" aria-label="B12-001 knee and compression path"></svg>
<div class="values" id="original-values" aria-live="polite"></div>
<figcaption id="parameters"></figcaption>
<figcaption>The dashed AP1 line is a guide here. The original shoulder uses a straight knee and a fixed cap on excess chroma along each Density path.</figcaption>
</figure>
<figure>
<h2>AP1 cone</h2><small>EDITABLE OUTPUT</small>
<nav><span class="ap1">┄ AP1 capacity</span><span class="knee">━ Knee</span><span class="limit">━ Limit</span>
<span>○ Input</span><span class="mapped">● Output</span></nav>
<svg id="chart" viewBox="0 0 600 418" role="img" aria-label="Chroma against absolute lightness at the selected hue"></svg>
<div class="values" id="readout" aria-live="polite"></div>
<figcaption>Transition moves Knee and Limit from equal saturation (0) to fractions of AP1 capacity (1).
Capacity follows the first AP1 channel to reach zero at each lightness. Limit applies at full strength at the input lightness.</figcaption>
</figure>
<form><div><strong>Capacity controls</strong><div id="controls"></div></div><hr>
<div><strong>Input sample</strong><div id="sample"></div></div>
<footer><button type="button" id="reset">Reset output</button><button type="button" id="example">Example</button></footer>
</form>
</section>
<p id="cost"></p>
</main>
<script>
const data={{data}}, $=id=>document.getElementById(id), value=id=>Number($(id).value);
const controls=['strength','knee','limit','transition','density'];
if(data.fits.length){
  $('choice').hidden=false;
  $('source').textContent='ARCHIVED FIT';
  for(const [i,fit] of data.fits.entries()) $('fit').add(new Option(fit.label,i));
  $('fit').onchange=()=>draw();
}
$('cost').textContent='Shared atlas  ·  B12-001 0 B  /  AP1 cone '+data.atlasBytes.toLocaleString('en-US')+
  ' B     ·     Numeric Output controls per node (float32)  ·  B12-001 12 B  /  AP1 cone 20 B';
function slider(group,id,title,min,max,step,start){
  $(group).insertAdjacentHTML('beforeend','<div class="control"><label for="'+id+'">'+title+'</label>'+
    '<output for="'+id+'" id="'+id+'-value"></output>'+
    '<input type="range" id="'+id+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+start+'"></div>');
}
for(const id of controls) slider('controls',id,id[0].toUpperCase()+id.slice(1),
    id==='density'?-1:id==='limit'?0.01:0,id==='limit'?2:id==='knee'?1.99:1,.01,data.defaults['compression_'+id]);
slider('sample','hue','Hue (°)',0,360,.1,30);
slider('sample','ja','Signed J<sub>A</sub>',-value('range'),value('range'),.1,120);
slider('sample','chroma','Chroma',0,2*value('range'),.1,220);
$('range').onchange=()=>{
  const span=Math.max(value('range'),Math.abs(value('ja')));
  $('ja').min=-span;
  $('ja').max=span;
  $('chroma').max=Math.max(2*value('range'),value('chroma'));
  draw();
};
const bytes=Uint8Array.from(atob(data.atlas),ch=>ch.charCodeAt(0));
const atlas=new DataView(bytes.buffer);
// Same bilinear C/r lookup as b12_cone.lookup. The final hue cell wraps
// to column zero. The response axis includes both limiting rows.
function coneAtHue(h){
  const width=data.columns, steps=atlas.byteLength/(4*width)-1;
  const x=(h%360)*(width/360), i=Math.floor(x), right=(i+1)%width;
  function row(k){
    const a=atlas.getFloat32(4*(k*width+i),true), b=atlas.getFloat32(4*(k*width+right),true);
    return a+(x-i)*Math.fround(b-a);
  }
  return j=>{
    const r=data.aw/3.05*(Math.abs(j)/100)**(1/data.gamma);
    const y=steps*(r/(r+200)), k=Math.min(steps-1,Math.floor(y)), low=row(k);
    return r*(low+(y-k)*(row(k+1)-low));
  };
}
function tickStep(maximum){
  const unit=10**Math.floor(Math.log10(maximum/5));
  return unit*[1,2,2.5,5,10].find(m=>m*unit>=maximum/6);
}
// The archived curve measures excess from the knee intersection along
// F(j) - slope*C. The capacity curve measures it at the incoming j.
function originalChroma(fit,j,c,s,axis){
  if(c<=fit.knee*j||!fit.strength) return c;
  const rate=fit.slope*fit.knee, offset=axis-fit.slope*c, b=2-offset/s;
  // In the shadows, u = join/s solves rate*u² - b*u + 1 = 0.
  const join=!j?0:offset<(1-rate)*s ? 2*s/(b+Math.sqrt(b*b-4*rate)) : offset/(1-rate);
  const start=fit.knee*join, x=Math.max(c-start,0);
  return start+x/(1+fit.strength*Math.sqrt(x/100))**2;
}
function draw(event){
  if(value('limit')<=value('knee')){
    if(event?.target.id==='limit') $('knee').value=value('limit')-.01;
    else $('limit').value=value('knee')+.01;
  }
  for(const id of [...controls,'hue','ja','chroma']) $(id+'-value').value=value(id).toFixed(controls.includes(id)?2:1);
  const h=value('hue'), ja=value('ja'), j=Math.abs(ja), c=value('chroma'), t=value('transition');
  const knee=value('knee'), limit=value('limit'), capacity=coneAtHue(h), s=data.shadow;
  const scale=(level,cap)=>(1-t)*level+t*cap, local=scale(j,capacity(j)), k=knee*local, l=limit*local;
  const x=Math.max(c-k,0), width=l-k, retained=width>0?x/(1+Math.sqrt(x/width))**2:0;
  const out=c-value('strength')*(x-retained), slope=value('density')*data.slopes[Math.round(knee*100)];
  const axis=!j?0:j<s?2*s-s*s/j:j;
  function height(radius,rate){
    if(!j||radius===c||!rate) return j;
    const f=axis+rate*(radius-c);
    return f<s?s*s/(2*s-f):f;
  }
  const fit=data.fits[value('fit')]??data.example, old=originalChroma(fit,j,c,s,axis);
  const moved=height(out,slope), before=height(old,fit.slope), fmt=n=>n.toFixed(2);
  const ymax=Math.max(value('range'),j,moved,before);
  const levels=Array.from({length:385},(_,i)=>ymax*i/384);
  levels.splice(Math.ceil(j/ymax*384),0,j);
  const points=levels.map(a=>[a,capacity(a)]);
  const wide=Math.max(c,fit.knee*ymax,...points.map(([a,b])=>Math.max(b,limit*scale(a,b))));
  const dx=tickStep(wide), dy=tickStep(ymax), xmax=dx*Math.ceil(wide/dx);
  const X=a=>65+500*a/xmax, Y=b=>374-342*b/ymax;
  let svg='<text x="10" y="17">|J<tspan baseline-shift="sub" font-size="11">A</tspan>|</text>'+
          '<text x="276" y="414">Chroma</text>';
  function line(a,b,u,v){
    return '<path d="M'+X(a)+' '+Y(b)+'L'+X(u)+' '+Y(v)+'" stroke="#364448"/>';
  }
  for(let i=0;i<=xmax;i+=dx) svg+=line(i,0,i,ymax)+'<text x="'+X(i)+'" y="394" text-anchor="middle">'+i+'</text>';
  for(let i=0;i<=ymax;i+=dy) svg+=line(0,i,xmax,i)+'<text x="55" y="'+(Y(i)+5)+'" text-anchor="end">'+i+'</text>';
  function plot(id,rows,style=''){
    return '<polyline id="'+id+'" class="'+id.split('-')[0]+'" stroke="currentColor" '+style+' points="'+
      rows.map(([a,b])=>X(a)+','+Y(b)).join(' ')+'"/>';
  }
  function chart(id,radius,rate,contours){
    let lines=svg+plot('ap1-'+id,points.map(([a,b])=>[b,a]),'stroke-dasharray="5 4"');
    for(const [name,curve] of contours) lines+=plot(name,points.map(([a,b])=>[curve(a,b),a]));
    lines+='<path d="M'+X(0)+' '+Y(j)+'H'+X(xmax)+'" stroke="#c2ccc8" stroke-dasharray="2 5"/>';
    lines+=plot('mapped-'+id,Array.from({length:65},(_,i)=>{
      const a=c+(radius-c)*i/64;
      return [a,height(a,rate)];
    }));
    $(id).innerHTML=lines+'<circle cx="'+X(c)+'" cy="'+Y(j)+'" r="7" fill="none" stroke="white" stroke-width="2"/>'+
      '<circle cx="'+X(radius)+'" cy="'+Y(height(radius,rate))+'" r="5" fill="#ef9ec6"/>';
  }
  const values=(start,end,radius,level)=>'<span>Capacity '+fmt(capacity(j))+'</span><span class="knee">Knee '+fmt(start)+'</span>'+
    end+'<br><span class="mapped">Output chroma '+fmt(radius)+'</span><span>Signed J<sub>A</sub> '+fmt(Math.sign(ja)*level)+'</span>';
  chart('chart',out,slope,[['limit-curve',(a,b)=>limit*scale(a,b)],['knee-curve',(a,b)=>knee*scale(a,b)]]);
  $('readout').innerHTML=values(k,'<span class="limit">Limit '+fmt(l)+'</span>',out,moved);
  chart('original-chart',old,fit.slope,[['knee-original',a=>fit.knee*a]]);
  $('original-values').innerHTML=values(j*fit.knee,'',old,before);
  $('parameters').textContent='√Strength '+fit.strength.toFixed(4)+' · Saturation Knee '+fit.position.toFixed(4)+
    ' · Density '+fit.density.toFixed(4)+' · Excess cap '+(fit.strength?fmt(100/fit.strength**2):'off');
}
$('reset').onclick=()=>{for(const id of controls) $(id).value=data.defaults['compression_'+id];draw()};
$('example').onclick=()=>{[$('strength').value,$('knee').value,$('limit').value,$('transition').value,$('density').value]=[1,.65,1,1,.25];draw()};
document.querySelector('form').oninput=draw;
$('example').click();
</script></html>"""


if __name__ == "__main__":
    main()
