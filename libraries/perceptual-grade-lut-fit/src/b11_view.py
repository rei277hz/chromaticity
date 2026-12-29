"""Compare the sampled B11 and B10-008 curves from the same 18 replayed fits as the report."""
import argparse
import json
import math
from pathlib import Path


REFERENCE = "B10-008"
WEIGHTS = ("photo", "uniform")


def _frame(fit, weight, reset):
    curves = None
    if reset and fit["passed"]:
        row = fit["curves"]
        guides = row["guides"]
        if (not row["input"] or len(row["input"]) != len(row["output"])
                or len(row["source"]) != 5 or len(row["actual"]) != 5
                or len(row["effective_levels"]) != 5 or not guides["v"]
                or len(guides["x"]) != 3 or any(len(x) != len(guides["v"]) for x in guides["x"])):
            raise ValueError("Incomplete B11 plot samples")
        curves = dict(tone=[row["input"], row["output"]], anchors=[row["source"], row["actual"]],
                      levels=row["effective_levels"], guides=[guides["v"], *guides["x"]])
    return dict(curves=curves, strict=fit.get("strict_passed", fit["passed"]),
                holdout=fit["holdout"][weight]["loss"], validation=fit["validation"][weight]["loss"],
                error=fit["screens"]["open_roundtrip"]["max_error"],
                flags=sum(r["problematic"] for r in fit["audit"]["controls"].values()))


def _model(row, item, grades, reference=None):
    if (row["design"] != item["design"] or row["reset"]["passed"] != item["reset"]
            or row["targets"].keys() != grades.keys()):
        raise ValueError("Report and replay describe different designs or grades")
    frames = {}
    for grade, mode in grades.items():
        target = row["targets"][grade]
        if target["mode"] != mode or set(target["values"]) != set(WEIGHTS):
            raise ValueError("Mismatched B11 weighting or mode")
        frames[grade] = {w: _frame(target["values"][w], w, item["reset"]) for w in WEIGHTS}
    if sum(f["flags"] for pair in frames.values() for f in pair.values()) != item["pressure"]:
        raise ValueError("Stale travel audit")
    data = dict(frames=frames, landmarks=item["landmarks"], coordinates=item["coordinates"])
    if reference is not None:
        changes = item["against"][REFERENCE]["pairs"]
        if {(r["grade"], r["weight"]) for r in changes} != {(g, w) for g in grades for w in WEIGHTS}:
            raise ValueError("Missing B11 pair scores")
        for change in changes:
            g, w = change["grade"], change["weight"]
            for key in ("holdout", "validation"):
                delta = 100. * (frames[g][w][key] / reference["frames"][g][w][key] - 1.)
                if not math.isclose(delta, change[key], rel_tol=1.e-9, abs_tol=1.e-9):
                    raise ValueError("Stale B11 pair scores")
        data.update({k: item[k] for k in ("eligible", "reasons", "holdout", "photo", "validation", "pressure",
                                          "strict_passed_fits", "passed_fits", "headroom", "curvature", "width")})
        data["label"] = item["selection"]["label"]
    return data


def render(report, continuous, rows):
    candidate = {r["code"]: r for r in rows}
    order = report["ranking"]
    chosen = report["selected"]
    first = chosen or report["closest"]
    grades = {name: target["mode"] for name, target in continuous["targets"].items()}
    if (continuous["code"] != REFERENCE or sorted(grades.values()) != ["aces"] * 7 + ["xyz"] * 2
            or any(continuous[k] != report[k] for k in ("chart", "validation_chart"))
            or set(order) != candidate.keys() or candidate.keys() != report["models"].keys()
            or len(rows) != len(candidate) or len(order) != len(candidate) or first not in candidate
            or (chosen and not report["models"][chosen]["eligible"])):
        raise ValueError("Missing or duplicate B11 finalist, selection or grade")
    base = _model(continuous, report["continuous"], grades)
    models = {}
    for code in order:
        row = candidate[code]
        if any(continuous[k] != row[k] for k in ("chart", "validation_chart", "budget")):
            raise ValueError("Unmatched B11 charts or fit budget")
        models[code] = _model(row, report["models"][code], grades, base)
    payload = dict(grades=grades, reference=base, models=models, order=order, selected=chosen, first=first)
    packed = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return _PAGE.replace("{{study}}", packed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("continuous", "rows", "report", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    html = render(read(args.report), read(args.continuous), [read(path) for path in sorted(args.rows.glob("*.json"))])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "index.html").write_text(html, encoding="utf-8")


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>B11 · Landmark rounding</title>
<style>
:root{color-scheme:dark;--ink:#f1f4f6;--dim:#aab6be;--rule:#37434a;--base:#f4bd75;--fit:#63e1ca}
*{box-sizing:border-box}
body{margin:auto;padding:clamp(14px,3vw,40px);max-width:1180px;background:#13191e;color:var(--ink);
 font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p,figure{margin:0}
h1{font-size:clamp(27px,4vw,44px);letter-spacing:-.045em;font-weight:610}
h2,figcaption{font-size:19px;font-weight:600}
header,.bar,figcaption{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{margin-bottom:22px}
#result{color:var(--fit);font-weight:600}
fieldset{border:0;padding:0;min-width:0;margin:0}
label{min-width:0}
.fields{display:grid;grid-template-columns:2fr 3fr 1fr;gap:12px}
label,small,p{font-size:14px;color:var(--dim)}
select,button{border:1px solid var(--rule);background:#1e282f;color:var(--ink);font:inherit;
 border-radius:5px;padding:8px;cursor:pointer}
label select{display:block;width:100%;margin-top:4px}
select{min-width:0;max-width:100%;text-overflow:ellipsis}
figcaption select{padding:5px;font-size:13px;font-weight:400}
#status{margin:12px 0 18px;overflow-wrap:anywhere}
#status.warn{color:#ffad99}
.legend{display:flex;flex-wrap:wrap;gap:20px;font-size:14px;padding:10px 0}
.legend span:before{content:"";display:inline-block;width:28px;border-top:2px solid;margin:0 8px 4px 0}
.legend .base:before{border-top-style:dashed}
.base{color:var(--base)}
.fit{color:var(--fit)}
.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
figure{background:#1b242b;padding:14px;border-radius:8px}
figure p{font-size:13px}
svg{display:block;width:100%;font:12px system-ui,sans-serif;color:var(--dim)}
svg text{fill:currentColor}
svg .trace{stroke-width:2.3;stroke-linejoin:round;fill:none;stroke:currentColor}
svg .trace.base{stroke-dasharray:6 4}
section{margin-top:26px}
.scroll{max-width:100%;overflow-x:auto}
table{border-collapse:collapse;width:100%;margin:10px 0;text-align:right;font-size:14px}
th,td{padding:8px 10px;white-space:nowrap;border-bottom:1px solid var(--rule)}
th{font-weight:500;color:var(--dim)}
th:first-child,td:first-child{text-align:left}
table button{width:100%;color:var(--ink);padding:5px 10px}
[aria-pressed=true]{border-color:var(--fit);color:var(--fit)}
tr.current{background:#223932}
@media(max-width:750px){.plots,.fields{grid-template-columns:minmax(0,1fr)}figure{padding:10px}}
</style></head><body>
<header><h1>Landmark rounding</h1><div id="result"></div></header>
<fieldset class="fields">
<label>Candidate<select id="model"></select></label>
<label>Grade<select id="grade"></select></label>
<label>Weighting<select id="weight"><option value="photo">Photographic</option>
<option value="uniform">Uniform</option></select></label></fieldset>
<p id="status" role="status"></p>
<div class="bar"><h2>Fitted curves</h2>
<div class="legend"><span class="base">B10-008 · Continuous</span><span class="fit" id="candidate"></span></div></div>
<div class="plots">
<figure><figcaption>Tone curve<select id="range" aria-label="Tone axes">
<option value="0">Full range</option><option value="100">Through white</option><option value="12">Shadows</option>
</select></figcaption>
<svg id="tone" role="img" aria-label="Tone input and output in H–K lightness"></svg>
<p>Circles mark the actual response at each input anchor. The diagonal shows identity.</p></figure>
<figure><figcaption>Regional saturation<select id="guide" aria-label="Input saturation">
<option value="0">All guides</option><option value="1">25% input</option><option value="2">50% input</option>
<option value="3">75% input</option></select></figcaption>
<svg id="guides" role="img" aria-label="Saturation responses against relative lightness"></svg>
<p>Inputs run from 25% to 75% left to right. Each curve uses its own normalized lightness axis. Side ticks mark the saturation landmarks.</p></figure>
</div>
<section><h2>Selected grade</h2><div class="scroll"><table><thead>
<tr><th>Design</th><th>Holdout ΔE²</th><th>512 ΔE²</th><th>Open error</th><th>Travel flags</th><th>Checks</th></tr></thead>
<tbody id="pair"></tbody></table></div>
<p>Loss changes use the same grade and weighting. The 512 chart is descriptive only.</p></section>
<section><h2>Across 18 fits</h2><div class="scroll"><table><thead>
<tr><th>Candidate</th><th>Holdout</th><th>Photo</th><th>512</th><th>Flags</th><th>EV down</th>
<th>Fade</th><th>Peak κ</th><th>2×10⁻⁸</th><th>10⁻⁶</th></tr></thead><tbody id="scores"></tbody></table></div>
<p>Negative changes favor the rounded model. The two rightmost columns count passing fits at each inverse tolerance.</p></section>
<section><h2>Independent landmarks</h2><div class="scroll"><table><thead>
<tr><th>Coordinate</th><th class="base">B10-008</th><th class="fit" id="name"></th><th>Unit</th></tr></thead>
<tbody id="landmarks"></tbody></table></div>
<p>Photographic stops are relative to 203 nits. Neutral luminances use the fitted Tone and Toning positions.</p></section>
<script type="application/json" id="study">{{study}}</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {reference,models,order,grades,selected,first}=JSON.parse($('study').textContent);
const pct=x=>(x>0?'+':'')+x.toFixed(2)+'%';
const row=(id,values)=>{
  const tr=$(id).insertRow();
  for(const value of values) tr.insertCell().textContent=value;
  return tr;
};
function plot(id,frames){
  const svg=$(id), tone=id==='tone';
  svg.replaceChildren();
  svg.setAttribute('viewBox','0 0 406 398');
  function add(tag,attrs,label){
    const el=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    if(label!==undefined) el.textContent=label;
    svg.append(el);
    return el;
  }
  const text=(x,y,label,extra={})=>add('text',{x,y,'text-anchor':'middle',...extra},label);
  if(frames.some(f=>!f.curves)){
    text(203,199,'Unavailable · fit or reset failed');
    return;
  }
  const full=Math.max(...frames.flatMap(f=>f.curves.tone.flat()));
  const max=tone?(Number($('range').value)||20*Math.ceil(full/20)):1;
  const x=v=>58+324*v/max, y=v=>344-324*v/max;
  const rectangle={x:58,y:20,width:324,height:324};
  add('rect',{...rectangle,fill:'#10161a'});
  const clip=add('clipPath',{id:id+'Clip'});
  clip.append(add('rect',rectangle));
  for(let i=0;i<=4;i++){
    const v=i*max/4, label=tone?v:(25*i+'%');
    add('path',{d:'M58 '+y(v)+'h324 M'+x(v)+' 20v324',stroke:'var(--rule)'});
    text(51,y(v)+4,label,{'text-anchor':'end'});
    text(x(v),362,label);
  }
  text(220,386,tone?'Input H–K':'Output saturation');
  text(12,182,tone?'Output H–K':'Relative lightness',{transform:'rotate(-90 12 182)'});
  if(tone) add('path',{d:'M58 344L382 20',stroke:'#788992','stroke-dasharray':'2 5'});
  for(const i of [1,0]){
    const c=frames[i].curves, style=i?'fit':'base';
    const attrs={'clip-path':'url(#'+id+'Clip)'};
    function draw(xs,ys){
      const points=xs.map((a,j)=>x(a)+','+y(ys[j])).join(' ');
      add('polyline',{...attrs,class:'trace '+style,points});
    }
    if(tone){
      draw(...c.tone);
      c.anchors[0].forEach((a,j)=>add('circle',{...attrs,class:style,cx:x(a),cy:y(c.anchors[1][j]),
        r:i?4:2.5,fill:i?'#10161a':'currentColor',stroke:'currentColor','stroke-width':1.3}));
    }else{
      for(const j of [1,2,3]) if(!+$('guide').value||+$('guide').value===j) draw(c.guides[j],c.guides[0]);
      for(const v of c.levels) add('path',{class:style,d:'M'+(i?382:58)+' '+y(v)+'h'+(i?-10:10),
        stroke:'currentColor','stroke-width':2});
    }
  }
}
function update(){
  const code=$('model').value, m=models[code], g=$('grade').value, w=$('weight').value;
  $('candidate').textContent=code+' · Rounded';
  $('name').textContent=code;
  $('status').textContent=(m.eligible?'Eligible':m.reasons.join(' · '))+' · '+m.label;
  $('status').classList.toggle('warn',!m.eligible);
  for(const tr of $('scores').rows){
    const active=tr.dataset.code===code;
    tr.classList.toggle('current',active);
    tr.querySelector('button').setAttribute('aria-pressed',String(active));
  }
  const frames=[reference.frames[g][w],m.frames[g][w]];
  plot('tone',frames);
  plot('guides',frames);
  $('pair').replaceChildren();
  for(const [i,f] of frames.entries()){
    const score=key=>f[key].toFixed(4)+(i?' ('+pct(100*(f[key]/frames[0][key]-1))+')':'');
    const label=i?code:'B10-008';
    const tr=row('pair',[label,score('holdout'),score('validation'),
      f.error===null?'—':f.error.toExponential(2),f.flags,!f.curves?'Failed':f.strict?'Strict pass':'Relaxed pass']);
    tr.cells[0].className=i?'fit':'base';
  }
  $('landmarks').replaceChildren();
  for(const k of Object.keys(m.coordinates)){
    const light=k.startsWith('tone_')||k.startsWith('toning_');
    const unit=light?'EV · nits':['black_endpoint','shadow_transition'].includes(k)?'Jₐ':'Fraction';
    const value=data=>{
      const level=data.landmarks[k];
      return light?level.ev.toFixed(4)+' · '+Number(level.nits.toPrecision(6)):Number(data.coordinates[k].toPrecision(6));
    };
    row('landmarks',[k[0].toUpperCase()+k.slice(1).replaceAll('_',' '),value(reference),value(m),unit]);
  }
}
$('result').textContent=selected?'Selected · '+selected:'No eligible design';
for(const [grade,mode] of Object.entries(grades)) $('grade').add(new Option(grade+' · '+mode.toUpperCase(),grade));
for(const code of order){
  const m=models[code];
  $('model').add(new Option(code+(code===selected?' · Selected':''),code));
  const tr=row('scores',['',pct(m.holdout),pct(m.photo),pct(m.validation),m.pressure,m.headroom.toFixed(2),
    (100*m.width).toFixed(1)+'%',m.curvature.toFixed(2),m.strict_passed_fits+'/18',m.passed_fits+'/18']);
  tr.dataset.code=code;
  const button=document.createElement('button');
  button.textContent=code;
  button.onclick=()=>{$('model').value=code;update()};
  tr.cells[0].append(button);
}
$('model').value=first;
for(const input of document.querySelectorAll('select')) input.addEventListener('change',update);
update();
</script></body></html>"""


if __name__ == "__main__":
    main()
