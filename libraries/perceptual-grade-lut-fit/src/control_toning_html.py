"""Interactive plots for the offline Tone and Toning study."""
from html import escape
import json

from .control_html import _delta, _table, _target, _title


SHAPES = {
    "current": "Original",
    "extended": "Wider Fit range",
    "softness": "Split Fit",
    "midtone": "Midtone Contrast",
    "regional": "Shadow & White Contrast",
    "combined": "Split Fit + Midtone",
    "rich": "Seven rises",
}


def label(design):
    parts = [SHAPES[design.shape], design.family.title() + " " + "".join(map(str, design.levels))]
    if design.shared:
        parts.append("shared")
    if design.responsive:
        parts.append("responsive")
    if design.select_m:
        parts.append("select H–K")
    if design.preserve_m:
        parts.append("keep H–K")
    if design.before_lift:
        parts.append("before lift")
    if design.omit:
        name = design.names()[design.omit[0]].removeprefix("toning_")
        if design.shape == "regional" and name in ("shadow_contrast", "white_contrast"):
            parts[0] = "Shadow Contrast" if name == "white_contrast" else "White Contrast"
        else:
            parts.append("no " + (name.removesuffix("_a") if len(design.omit) == 2 else name).replace("_", " "))
    return " · ".join(parts)


def _selection(report):
    rows, sensitivity, removals = [], [], []
    designs = report["designs"]
    ranking = {row["design"]: row for row in report["ranking"]}

    def grades(names):
        return ", ".join(_target(report["targets"][n]) for n in names) or "—"

    for caption, field in (("Recommended", "recommended"), ("Lowest eligible", "best_practical"),
                           ("Lowest overall", "best"), ("Baseline", "baseline")):
        key = report[field]
        r = ranking[key]
        count = r["controls"]
        rows.append([caption, _title(designs[key]), f"{count['xyz']} / {count['aces']}",
                     f"{r['mean_delta_e']:.3f}", _delta(r["mean_change_pct"]["holdout"]),
                     grades(r["regressions"]), grades(r["folds"])])
    summary = _table(["Selection", "Design", "XYZ / display", "Mean ΔE", "Holdout Δ",
                      "Over 5% worse", "Screen failed"], rows)
    chosen = report["recommended"]
    comparison = []
    for name, t in report["targets"].items():
        baseline, candidate = (t["designs"][k]["winner"] for k in (report["baseline"], chosen))
        value = candidate["holdout"]
        comparison.append([f'<a href="#{name}-{chosen}">{_target(t)}</a>',
                           f"{baseline['holdout']['mean_delta_e']:.3f}", f"{value['mean_delta_e']:.3f}",
                           f"{value['p95_delta_e']:.3f}", _delta(ranking[chosen]["changes_pct"][name]["holdout"])])
    grades_table = _table(["Grade", "Baseline ΔE", "Recommended ΔE", "P95 ΔE", "Loss Δ"], comparison)
    for key, r in ranking.items():
        d = designs[key]
        status = "Within 1%" if r["in_band"] else "Eligible"
        if not r["practical"]:
            status = "Probe or over budget"
        elif r["folds"] or r["regressions"]:
            status = "Excluded"
        sensitivity.append([_title(d), d["phase"], status, grades(r["folds"]), grades(r["regressions"]),
                            sum(r["bound_hits"].values()), _delta(r["mean_change_pct"]["holdout"]),
                            *map(_delta, r["omit_start_pct"])])
        if "removal" in r:
            removal = r["removal"]
            removals.append([escape(", ".join(removal["controls"])), _title(designs[removal["parent"]]),
                             _delta(removal["fit"]), _delta(removal["holdout"]), status])
    screen = _table(["Design", "Round", "Status", "Screen failed", "Over 5% worse", "Limit hits",
                     "All starts", "Omit 0", "Omit 1", "Omit 2"], sensitivity)
    ablation = _table(["Fixed at reset", "Parent", "Fit Δ", "Holdout Δ", "Status vs baseline"], removals)
    levels = _table(["Layout", "Grids scored", "Indices", "J_A", "Equivalent nits", "Tint MSE"], [
        [key.title(), choice["examined"], "".join(map(str, choice["levels"])),
         " / ".join(f"{v:.2f}" for v in choice["j"]), " / ".join(f"{v:.2f}" for v in choice["nits"]),
         f"{choice['mse_ab']:.4g}"] for key, choice in report["selection"]["locations"].items()])
    return f"""<section><h2>Choosing a control set</h2>{summary}
<p>Keep the fewest controls within 1% of the lowest eligible normalized loss. Eligibility requires
at most 61 open and 68 display controls, no grade over 5% worse than baseline and a passing
Toning screen on every grade. The dense capacity probes stay outside the selection.</p>
<p class="note">Digits identify levels on the original grid. 2468 means shadows, midtones,
white and peak. Odd digits divide the gaps in neutral J_A, starting at black.
Shared moves the Tone destinations too. Broad controls use overlapping curves.
The default Toning move adds a uniform tint selected by |J_A| after Black Level and keeps J_A.</p>
<details><summary>Recommended fit on each grade</summary>{grades_table}</details>
<details><summary>Locations selected from training colors</summary>
<p>Project the eight-level tint onto each smaller grid, averaging weighted squared a/b error
across grades. The shared grid keeps white and peak. Each chosen layout gets a full refit.</p>{levels}</details>
<details><summary>Refit with one adjustment removed</summary>
<p>Each percentage compares against the same full parent. Positive values mean the removed
control helped. The parent was chosen on training colors.</p>{ablation}</details>
<details><summary>Eligibility, limit hits and sensitivity to each start</summary>
<p>Limit hits count winning controls at either endpoint. Omit one matched start and reselect
each design and its baseline on training, keeping the same candidate list.</p>{screen}</details></section>"""


def _data(report):
    def compact(x):
        if isinstance(x, float):
            return round(x, 6)
        if isinstance(x, list):
            return [compact(y) for y in x]
        if isinstance(x, dict):
            return {k: compact(v) for k, v in x.items()}
        return x

    designs = {k: {field: report["designs"][k][field] for field in (
        "label", "levels", "family", "level_j", "level_nits", "tint_basis", "nominal_tone_nits", "select_m",
    )} for row in report["ranking"] for k in [row["design"]]}
    grades = {}
    for name, target in report["targets"].items():
        choices = {}
        for key, entry in target["designs"].items():
            w = entry["winner"]
            choices[key] = {**w["curves"], "screen": w["screen"], "overlap": w["overlap"],
                            "fixed_join": report["designs"][key].get("free") is False,
                            "transition": w.get("transition"), "fitted_j": w["settings"].get("shadow_slope_transition"),
                            "slope": w["settings"]["compression_slope"],
                            "bands": w["mapped"]["holdout"], "loss": w["holdout"]["loss"],
                            "settings": {n: w["settings"][n] for n in w["overlap"]},
                            "bounds": w["bounds"]}
        grades[name] = {"label": _target(target), "choices": choices}
    data = {**{k: report[k] for k in ("ramp", "baseline", "recommended", "moves", "tone_moves")},
            "designs": designs, "grades": grades,
            "bands": [r["lower"] for r in report["ranking"][0]["mapped"]["holdout"]["regions"]]}
    return json.dumps(compact(data), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def explore(report):
    return _selection(report) + plots(report)


def plots(report):
    swatches = _table(["Input", "Response", "−12 to +12", "a", "b", "C", "H–K", "Preview clipped"], [])
    return f"""
<section id="toning" class="curves">
<h2>Inspect the winning settings</h2>
<p><label>Grade <select id="grade"></select></label>
<label>Design <select id="design"></select></label> <a id="settings">Settings and files</a></p>
<p><label>Plot <select id="metric">
<option value="mapped">Tone mapping</option><option value="derivative">Tone slope</option>
<option value="elasticity">Local contrast</option><option value="a">Toning a</option>
<option value="b">Toning b</option><option value="weights">Toning influence</option>
<option value="0">Neutral output J′</option><option value="1">Neutral output a′</option>
<option value="2">Neutral output b′</option></select></label>
<label>Range <select id="range"><option value="100">To white</option>
<option value="peak">To peak</option><option value="all">To 10,000 nits</option></select></label></p>
<svg id="curves" viewBox="0 0 900 260" role="img" aria-label="Selected fitted curves"></svg>
<label>Sample <input id="cursor" type="range" min="0" value="30"></label>
<p id="values" class="readout" aria-live="polite"></p>
<p class="note" id="axis"></p>
<p class="note">Green shows the selected design. The dashed line shows the refitted baseline.
Influence shows every basis function, including any level fixed at reset. The extended neutral ramp is synthetic and carries
no fitting weight. See the held-out D65 plots below for measured targets.</p>
<div id="mapping"></div><p id="basis" class="note"></p>
<div id="transition" hidden>
<h3>Shadow Slope Transition</h3>
<p id="transition-fit"></p>
<label>Transition |J_A| <input id="transition-step" type="range" min="0"><output id="transition-value"></output></label>
<button type="button" id="transition-reset">Fitted</button>
<p id="transition-readout" class="readout" aria-live="polite"></p>
<p class="note">This moves one setting with every other control frozen. A negative change
on holdout means the new value happens to score better on those colors.</p>
</div>
<details><summary>Mapped holdout errors and Toning screen</summary>
<p id="screen"></p><div id="bands"></div>
<p class="note">Bands use the actual Toning selector. Residuals are signed in the final comparison
space. The screen checks isolated Toning on signed, chromatic samples and across joins.
A passing sample screen cannot prove invertibility everywhere.</p></details>
<details><summary>Local overlap and control limits</summary>
<p>Fraction of each small move’s squared holdout effect reproduced by the listed adjustments,
individually and together, excluding the move itself. White balance uses both axes. A dash indicates an unavailable
adjustment or zero effect.</p><div id="overlap"></div></details>
<h2>Try one Tone adjustment</h2>
<p><label>Control <select id="shape"></select></label>
<label>Source nits <select id="source"><option>Original</option>
<option selected>Midtones 65 · Highlights 2,500</option></select></label>
<label>Plot <select id="quantity"><option>Difference in H–K</option><option>Slope</option></select></label></p>
<label>Setting <input id="strength" type="range" min="0"><output id="amount"></output></label>
<button id="reset" type="button">Reset</button>
<svg id="shape-plot" viewBox="0 0 900 260" role="img" aria-label="Isolated Tone edit"></svg>
<p class="note">The horizontal axis runs from black to the nominal peak in H–K units.
The dashed curve uses zero for this control. Fit adjusts transition width, so it can
have no effect at the original source nits. Contrast changes a tangent in stops.</p>
<div id="tint-demo" hidden>
<h2>Try one Toning adjustment</h2>
<label>Control <select id="tint"></select></label>
<label>Setting <input id="shift" type="range" min="-8" max="8" value="4"><output id="tint-value"></output></label>
<button id="clear" type="button">Reset</button>
<p id="sample" class="note"></p>
<div id="swatch-table">{swatches}</div>
<p class="note">A responsive tint also changes the gain along three opponent directions according to
the local tint slope. Colors share the same input J_A. Only the sRGB swatch preview clips.
These samples isolate Toning before Appearance and Output.</p></div>
<script type="application/json">{_data(report)}</script>
<script>{_SCRIPT}</script></section>"""

_SCRIPT = """
(() => {
  const root = document.getElementById('toning');
  const $ = id => root.querySelector('#'+id);
  const data = JSON.parse(root.querySelector('script').textContent);
  const {j,nits} = data.ramp;
  const colors = ['#006653','#ae4824','#243e91','#ab3074','#b28004','#006e99','#6c44a6','#17333b'];
  const fmt = (x,d=3) => x==null ? '—' : +x.toFixed(d);
  const pct = x => x==null ? '—' : fmt(100*x,1)+'%';
  function table(id,labels,rows) {
    const row = (values,head) => '<tr>'+values.map((v,i) =>
      head||!i?'<th>'+v+'</th>':'<td>'+v+'</td>').join('')+'</tr>';
    $(id).innerHTML = '<div class="scroll"><table><thead>'+row(labels,true)+'</thead><tbody>'+
      rows.map(r=>row(r,false)).join('')+'</tbody></table></div>';
  }
  const peak = data.designs[data.baseline].level_j.at(-1);
  function last(limit) {
    const end = j.findIndex(x=>x>=limit);
    return end<0?j.length-1:end;
  }
  function plot(id,series,end,mark,multi=false) {
    const samples = series.map(v=>v.slice(0,end+1));
    const lo = Math.min(...samples.flat()), hi = Math.max(...samples.flat());
    const pad = Math.max(.001,(hi-lo)*.08);
    const x = i=>82+796*i/end, y = v=>222-202*(v-lo+pad)/(hi-lo+2*pad);
    let out = '';
    for (let k=0; k<=5; k++) {
      const v = lo-pad+k*(hi-lo+2*pad)/5;
      const i = Math.round(end*k/5);
      out += '<path d="M82 '+y(v)+' H878 M'+x(i)+' 20 V222" stroke="#d8e1de"/>'+
        '<text x="74" y="'+(y(v)+4)+'" text-anchor="end">'+fmt(v)+'</text>'+
        '<text x="'+x(i)+'" y="244" text-anchor="middle">'+fmt(j[i],1)+'</text>';
    }
    samples.forEach((line,k)=>{
      const points = line.map((v,i)=>x(i)+','+y(v)).join(' ');
      const color = multi?colors[k]:colors[1-k];
      const dash = multi||k?'none':'6 4';
      out += '<polyline fill="none" stroke="'+color+'" stroke-dasharray="'+dash+
        '" stroke-width="2.3" points="'+points+'"/>';
    });
    if (mark!=null) out+='<path d="M'+x(mark)+' 20 V222" stroke="#17333b"/>';
    $(id).innerHTML=out;
  }
  for (const [k,d] of Object.entries(data.grades)) $('grade').add(new Option(d.label,k));
  for (const [k,d] of Object.entries(data.designs)) $('design').add(new Option(d.label,k));
  $('design').value = data.recommended;
  function draw() {
    const key = $('design').value, d = data.designs[key], metric = $('metric').value;
    const choices = data.grades[$('grade').value].choices;
    const selected = choices[key], multi = metric==='weights';
    const axis = d.select_m?'H–K':'|J_A|';
    const neutral = ['0','1','2'].includes(metric);
    const tint = ['a','b','weights'].includes(metric);
    const series = multi?d.tint_basis:[choices[data.baseline], selected].map(t =>
      neutral?t.neutral_output_ucs.map(row=>row[+metric]):t[metric]);
    const end = last({'100':100,peak,all:j.at(-1)}[$('range').value]);
    $('cursor').max = end;
    const i = +$('cursor').value;
    plot('curves',series,end,i,multi);
    const labels = multi?d.levels.map(l=>'Level '+l):['Baseline','Selected'];
    const values = series.map((s,k)=>'<span style="color:'+colors[multi?k:1-k]+'">'+
      labels[k]+' '+fmt(s[i],4)+'</span>');
    const input = neutral?'Input J_A':tint?'Toning level':'Input H–K';
    $('values').innerHTML = input+' '+fmt(j[i],2)+' ('+fmt(nits[i],2)+' neutral nits) · '+values.join(' · ');
    $('axis').textContent = tint?'Toning uses '+axis+' for this design and |J_A| for the baseline. The curves show the neutral tint before any brightness restoration.':
      neutral?'The horizontal axis shows neutral input J_A. Output includes the complete grade and any display transform.':
      'The horizontal axis shows input H–K. Local contrast is the slope multiplied by input divided by output.';
  }
  function details() {
    const key = $('design').value, d = data.designs[key];
    $('settings').href = '#'+$('grade').value+'-'+key;
    const winner = data.grades[$('grade').value].choices[key], a = winner.landmarks;
    table('mapping',['Landmark','Source nits','Input H–K','Nominal nits','Nominal H–K','Actual H–K'],
      ['Shadows',...(a.input_nits.length===5?['Low midtones']:[]),'Midtones','White','Highlights'].map((name,i)=>[name,...[a.input_nits[i],
        a.input_j[i],d.nominal_tone_nits[i],a.nominal_j[i],a.actual_j[i]].map(x=>fmt(x,2))]));
    const bands = winner.bands;
    $('basis').textContent = (d.family==='broad'?'Overlapping controls':'Toning levels in J_A and equivalent nits')+
      ' · '+d.levels.map((l,i)=>l+' → '+(d.family==='broad'?{2:'Shadows',4:'Midtones',6:'White',8:'Highlights'}[l]:
      fmt(d.level_j[i],2)+' / '+fmt(d.level_nits[i],2))+' ('+pct(bands.mean_abs_weight[i])+' mean |weight|)').join(' · ');
    const screen = winner.screen;
    $('screen').className = screen.passed?'good':'bad';
    $('screen').textContent = (screen.passed?'Passed':'Failed')+' · '+screen.tested+' samples · '+
      screen.nonpositive+' nonpositive and '+screen.nonfinite+' invalid determinants · Minimum '+
      fmt(screen.minimum,6)+' · Largest join jump '+(screen.max_join_jump?.toExponential(2)??'invalid');
    table('bands',[d.select_m?'H–K from':'|J_A| from','Mass','Loss share','MSE','ΔJ′','Δa′','Δb′'],
      bands.regions.map((r,i)=>[fmt(data.bands[i],2),pct(r.mass),pct(r.mass*r.loss/winner.loss),fmt(r.loss),
        ...(r.mean_residual??[null,null,null]).map(x=>fmt(x))]));
    const labels = {white:'White balance',exposure:'Exposure',black:'Black Level',follow:'Follow',
      sources:'Source nits',shadow:'Shadow Contrast',slope:'Compression Slope',joint:'Together'};
    const keys = Object.keys(Object.values(winner.overlap)[0]);
    table('overlap',['Control','Setting','Limit',...keys.map(k=>labels[k])],
      Object.entries(winner.overlap).map(([name,r])=>[name,fmt(winner.settings[name],5),
        Object.keys(winner.bounds??{}).find(side=>winner.bounds[side].includes(name))??'—',
        ...keys.map(k=>pct(r[k]))]));
    if (winner.transition) {
      $('transition').hidden=false;
      const sweep=winner.transition, slider=$('transition-step');
      const index=sweep.findIndex(t=>t.j===winner.fitted_j);
      $('transition-reset').textContent=winner.fixed_join?'Fixed value':'Fitted';
      $('transition-fit').textContent=(winner.fixed_join?'Fixed transition ':'Fitted transition ')+fmt(winner.fitted_j,2)+
        ' · Compression Slope '+fmt(winner.slope);
      slider.max=sweep.length-1;
      slider.oninput=()=>{
        const value=sweep[slider.value], reference=sweep[index];
        $('transition-value').value=fmt(value.j,2);
        $('transition-readout').textContent='Training loss change '+pct(value.fit/reference.fit-1)+
          ' · Holdout loss change '+pct(value.holdout/reference.holdout-1);
      };
      $('transition-reset').onclick=()=>{slider.value=index; slider.oninput();};
      $('transition-reset').onclick();
    }
    draw();
  }
  for (const id of ['design','grade']) $(id).onchange = details;
  for (const id of ['metric','range','cursor']) $(id).oninput = draw;
  details();
  // Default the other views to the same choice after the shared page initializes.
  document.addEventListener('DOMContentLoaded',()=>{
    for (const select of document.querySelectorAll('.stocks select, .ramp label:first-of-type select')) {
      if (Array.from(select.options).some(o=>o.value===data.recommended)) {
        select.value=data.recommended;
        select.dispatchEvent(new Event('change',{bubbles:true}));
      }
    }
  });

  data.tone_moves.forEach((m,i)=>$('shape').add(new Option(m.label,i)));
  function tone() {
    const move = data.tone_moves[$('shape').value], steps = move.steps, index = +$('strength').value;
    const samples = move.views[$('source').selectedIndex], zero = steps.indexOf(0);
    const lines = [zero,index].map(i=>$('quantity').selectedIndex?samples[i][1]:
      samples[i][0].map((v,k)=>v-samples[zero][0][k]));
    $('amount').value = steps[index];
    plot('shape-plot',lines,last(peak));
  }
  $('shape').onchange = () => {
    const steps = data.tone_moves[$('shape').value].steps;
    $('strength').max = steps.length-1;
    $('strength').value = steps.indexOf(1);
    tone();
  };
  for (const id of ['strength','source','quantity']) $(id).oninput=tone;
  $('reset').onclick=()=>{ $('strength').value=data.tone_moves[$('shape').value].steps.indexOf(0); tone(); };
  $('shape').onchange();

  if (!data.moves.length) return;
  $('tint-demo').hidden=false;
  data.moves.forEach((m,i)=>$('tint').add(new Option(m.label,i)));
  function tint() {
    const move = data.moves[$('tint').value], index = 8 + +$('shift').value;
    $('tint-value').value = +$('shift').value*1.5;
    $('sample').textContent = 'Input J_A '+fmt(move.j,2)+' · The outline marks the selected setting.';
    let out = '';
    move.views[0][8].forEach((input,i)=>move.views.forEach((steps,r)=>{
      const sample=steps[index][i];
      const strip=steps.map((step,k)=>'<span class="'+(k===index?'selected':'')+
        '" style="background:'+step[i].preview+'"></span>').join('');
      out+='<tr><th>a '+fmt(input.a)+' · b '+fmt(input.b)+'</th><td>'+(r?'Responsive':'Uniform')+
        '</td><td><div class="swatches">'+strip+'</div></td>'+
        [sample.a,sample.b,sample.c,sample.brightness].map(v=>'<td>'+fmt(v,2)+'</td>').join('')+
        '<td>'+(sample.clipped?'Yes':'—')+'</td></tr>';
    }));
    $('swatch-table').querySelector('tbody').innerHTML=out;
  }
  $('tint').onchange=tint;
  $('shift').oninput=tint;
  $('clear').onclick=()=>{ $('shift').value=0; tint(); };
  tint();
})();
"""
