"""One offline comparison of scored alternatives and their fitted stage responses."""
from html import escape
import json


# Keep the offline report independent of the numerical runtime. These keys
# match alt_model.PARTS and the corresponding replay screen names.
_DEFAULT_ORDER = "WTBNA"
_PARTS = {"W": "warp", "T": "tone", "B": "black", "N": "toning", "A": "appearance",
          "H": "hue", "D": "density", "E": "exposure", "X": "hue_density",
          "S": "saturation", "C": "compression"}


def _payload(data):
    # Keep the report independent of private images, paths and the full trial
    # settings. Intern repeated axes and reuse the original XYZ fits on Output.
    axes = {}

    def series(x, y):
        axis = axes.setdefault(tuple(x), len(axes))
        return [axis, [float(f"{v:.8g}") if v is not None else None for v in y]]

    def metrics(row):
        return {k: row[k] for k in ("loss", "mean_delta_e", "p95_delta_e", "max_delta_e") if k in row}

    def record(row):
        return {"fit": metrics(row["fit"]), "holdout": metrics(row["holdout"]),
                **{k: row[k] for k in ("start", "termination", "iterations", "evaluations") if k in row}}

    def fit(item):
        win = item["winner"]
        regions = {k: {**metrics(v), "share": v["loss_share"], "components": v["loss_fractions"]}
                   for k, v in win["holdout"]["groups"].items() if v is not None}
        curves = {stage: {name: series(*samples) for name, samples in values.items()}
                  for stage, values in win["curves"].items() if stage in win["screens"] and values}
        return {**record(win), "settings": {k: win["settings"][k] for k in item["active"]},
                "bounds": win["bounds"] or {}, "regions": regions, "curves": curves,
                "screens": win["screens"], "starts": [record(r) for r in item["starts"]]}

    designs = {key: {"order": _DEFAULT_ORDER, **design} for key, design in data["designs"].items()}
    targets = {}
    for name, t in data["targets"].items():
        suffix = "XYZ" if t["mode"] == "xyz" else f'+ 2383 EV{t["exposure_ev"]}'
        grades = {}
        for key, design in designs.items():
            if (t["mode"] == "xyz" and design["order"] == _DEFAULT_ORDER
                    and set(design["groups"]) == {"output"} and "reference" in designs):
                continue
            grades[key] = fit(t["designs"][key])
        stock = {"5219": "Kodak 5219", "8547": "Fuji 8547"}.get(t["stock"], t["stock"])
        label = "Direct 2383" if stock == "Direct" else f"{stock} {suffix}"
        targets[name] = {"label": label, "mode": t["mode"], "fits": grades, "filter": t.get("filter")}
    fields = ("stages", "ranking", "recommended", "best", "best_eligible")
    return {**{k: data[k] for k in fields}, "designs": designs, "parts": _PARTS, "default_order": _DEFAULT_ORDER,
            "targets": targets, "axes": list(axes)}


def explore(data):
    payload = json.dumps(_payload(data), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    search = data["search"]
    display = sum(t["mode"] == "aces" for t in data["targets"].values())
    choices = []
    ranks = {r["design"]: r for r in data["ranking"]}
    for field, label in (("recommended", "Recommended"), ("best_eligible", "Lowest eligible loss"),
                         ("best", "Lowest loss overall")):
        key = data[field]
        title = escape(data["designs"][key]["label"])
        change = ranks[key]["mean_change_pct"]["holdout"]
        choices.append(f'<button data-pick="{escape(key)}"><small>{label}</small>'
                       f'<strong>{change:+.2f}%</strong><span>{title}</span></button>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Perceptual Grade · Control alternatives</title><style>{_STYLE}</style></head>
<body><main>
<header><div class="eyebrow">Perceptual Grade &nbsp; / &nbsp; Fit study</div>
<h1>Control alternatives</h1>
<p>{len(ranks)} designs · {len(data["targets"])} grades ({display} display) · {search["starts"]} matched starts ·
up to {search["max_iterations"]} {escape(search["solver"])} L-BFGS iterations</p>
<nav aria-label="Study selections">{''.join(choices)}</nav>
<p>Lower is better. Each grade contributes equally to the mean percentage change in photo-weighted
holdout loss against its own reference. Loss is the mean squared modCAM16 ΔE.
Training loss selects the winning start for each grade.</p>
<p class="note">The <b>3% band</b> includes eligible models within 3% of the best eligible normalized loss.
A regression above <b>5% on any grade</b> or a failed numerical screen excludes a design.
Diagnostic variants measure capacity only. Output edits apply to display grades. The XYZ reference is
reused only for Output edits in an otherwise unchanged pipeline. Cost estimates arithmetic complexity relative to zero
for the reference. Lower estimates favor simpler formulas.</p></header>
{_BODY}<script id="study" type="application/json">{payload}</script>
<script>{_SCRIPT}</script></main></body></html>"""


_BODY = """
<div class="layout">
<section id="ranking">
<h2>Holdout loss vs reference</h2>
<div class="fields">
<label>Edited stage<select id="stage"><option value="">All stages</option></select></label>
<label>Stage order<select id="order"><option value="">All orders</option></select></label>
<label>Rank by<select id="scope"><option value="">All grades</option>
<option value="display">Display only</option></select></label>
<label>Sort by<select id="sort"><option value="loss">Lowest loss</option>
<option value="stage">Stage</option><option value="controls">Fewest controls</option>
<option value="cost">Lowest cost</option></select></label>
<label>Show<select id="status"><option value="">All designs</option>
<option value="eligible">Eligible</option><option value="in_band">3% band</option>
<option value="diagnostic">Diagnostics</option><option value="excluded">Excluded</option></select></label>
</div>
<p class="note" id="count" aria-live="polite"></p>
<div id="list" role="group" aria-label="Design changes from reference"></div>
</section>
<div id="detail">
<section>
<div id="phase" class="eyebrow"></div><h2 id="title"></h2><p id="description"></p>
<div id="pipeline" aria-label="Processing order for this grade"></div>
<div id="decision"></div><p class="note" id="constants"></p>
<div id="grades" class="table"></div>
<p class="note">Select a grade to inspect its winning fit below. Percentage changes use the matching
reference and split. Open grades use linear XYZ. Display grades use AP1 limiting and ACES 2.0.</p>
</section>
<section id="response">
<h2>Fitted response</h2>
<div class="fields">
<label>Grade<select id="grade"></select></label>
<label>Stage<select id="panel"></select></label>
<label>Response<select id="series"></select></label>
</div>
<p id="trial" class="note"></p>
<div id="coverage" hidden>
<strong></strong><p class="note"></p><div id="mask" class="table"></div>
</div>
<svg id="plot" viewBox="0 0 660 225" role="img" aria-label="Fitted response"></svg>
<label class="cursor"><span id="axis"></span><input type="range" id="cursor" min="0" max="1000" value="500"></label>
<output id="readout" for="cursor"></output>
<p class="note" id="comparison"></p>
<details><summary id="summary">Stage checks</summary><div id="checks" class="table"></div>
<p id="guide" class="note"></p></details>
</section>
<section>
<h2>Winning fit</h2>
<details open><summary>Matched starts</summary><div id="starts" class="table"></div></details>
<details><summary id="settings-title">Active controls</summary>
<p class="note">Lower and upper mark fitted values within 10⁻⁶ of the corresponding unit-box bound.</p>
<div id="settings" class="table"></div></details>
<details><summary>Holdout regions</summary>
<p class="note">Regions overlap. Share is each region’s contribution to this fit’s total holdout loss.
The last three columns split the region’s loss by component.</p>
<div id="regions" class="table"></div></details>
</section>
</div></div>
<noscript>Enable JavaScript to filter the designs and inspect the local data.</noscript>"""


_STYLE = """
:root{font:15px/1.5 system-ui,sans-serif;background:#f5f6f4;color:#18343b;--ink:#18343b;
--muted:#48636a;--line:#d6e0dc;--green:#006550;--rust:#a03c1d;--tint:#e9f4ef}
*{box-sizing:border-box}body,h1,h2,p{margin:0}main{max-width:1440px;margin:auto;padding:38px 3vw 80px}
header p{max-width:113ch}p{margin-top:8px}h1,h2{line-height:1.13;letter-spacing:-.025em}
h1{font-size:clamp(32px,4vw,50px)}h2{font-size:24px;overflow-wrap:anywhere}
.eyebrow,small{font-size:12px;letter-spacing:.09em;font-weight:650;color:var(--green);
text-transform:uppercase;margin-bottom:7px}.note{font-size:13px;color:var(--muted)}
button,select,input{font:inherit;color:inherit;cursor:pointer;accent-color:var(--green)}
button{background:transparent;border:0;padding:0;text-align:left}
button:hover,button[aria-pressed=true]{background:var(--tint)}
:focus-visible{outline:2px solid #176ca0;outline-offset:-2px}
nav,.layout,.fields{display:grid;gap:12px;margin:20px 0}
nav{grid-template-columns:repeat(3,minmax(0,1fr))}
nav button,section{background:#fff;padding:20px;border:1px solid var(--line);border-radius:12px}
nav button:first-child{border-top:4px solid var(--green);padding-top:17px}
nav strong{display:block;font-size:30px;letter-spacing:-.03em}nav span{font-size:14px;overflow-wrap:anywhere}
.layout{grid-template-columns:minmax(348px,36fr) minmax(0,64fr);align-items:start;gap:18px}
#ranking{position:sticky;top:12px;display:flex;flex-direction:column;max-height:calc(100vh - 24px)}
#list{overflow:auto;margin-top:10px;min-height:110px;scrollbar-gutter:stable}
#list button{display:grid;grid-template-columns:1fr auto;width:100%;gap:3px 9px;padding:9px 10px;
border-top:1px solid var(--line);font-size:13px;overflow-wrap:anywhere}
#list button[aria-pressed=true]{box-shadow:inset 3px 0 var(--green)}
#list small{text-transform:none;letter-spacing:0;font-weight:500;color:var(--muted);margin:0;grid-column:1/-1}
.track{position:relative;grid-column:1/-1;height:6px;background:#f0f2f1;border-radius:4px}
.track:after{position:absolute;content:"";left:50%;background:var(--muted);height:100%;width:1px}
.track i{position:absolute;height:100%;border-radius:3px;background:currentColor}
.fields{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin:12px 0 4px}
#response .fields{grid-template-columns:1.2fr .85fr 1.1fr}
label{font-weight:550;font-size:13px;color:var(--muted)}
select{display:block;width:100%;margin-top:3px;padding:6px;background:white;border:1px solid #bccdc7;
border-radius:5px;font-size:14px;color:var(--ink)}
#detail section+section{margin-top:14px}#decision{margin-top:12px}#constants:empty{display:none}
#pipeline{display:flex;flex-wrap:wrap;align-items:center;gap:4px 7px;margin:12px 0;color:var(--muted);font-size:13px}
#pipeline button{border-radius:5px;padding:3px 6px;background:#f0f4f2;color:var(--ink);font-weight:550}
#pipeline button[aria-pressed=true],#pipeline button:hover{background:var(--green);color:white}
#pipeline button:focus-visible{outline-color:#176ca0;outline-offset:1px}
#ranking .fields label:last-child{grid-column:1/-1}
#grades{margin-top:14px}.table{overflow:auto;max-height:58vh}
#coverage{background:#f5f7f6;margin:12px 0;padding:12px}#mask{margin-top:8px}
table{font-size:13px;border-spacing:0;white-space:nowrap;width:100%}
table,button,output{font-variant-numeric:tabular-nums}
th,td{background:#fff;padding:7px 9px;border-bottom:1px solid var(--line);text-align:right}
th:first-child{position:sticky;left:0;z-index:1;text-align:left}
thead th{position:sticky;top:0;background:#eef2f1;color:var(--muted);z-index:2}thead th:first-child{z-index:3}
tbody th{font-weight:550}tbody button{text-decoration:underline;text-underline-offset:3px;color:var(--green)}
tbody tr.active>*,tbody tr:hover>*{background:var(--tint)}
.good,.bad{color:var(--green);font-weight:660}.bad{color:var(--rust)}
details{margin-top:10px;border-top:1px solid var(--line)}
summary{padding:10px 0;cursor:pointer;color:var(--green);font-weight:620}
svg{width:100%;display:block;margin-top:10px;font-size:12px;fill:var(--muted)}
.cursor{display:flex;gap:16px;align-items:center}.cursor input{flex:1;min-width:0}
output{display:block;margin-top:10px}
@media(max-width:900px){.layout{grid-template-columns:minmax(0,1fr)}#ranking{position:static;max-height:72vh}}
@media(max-width:580px){main{padding:22px 10px 40px}section,nav button{padding:14px}
nav{grid-template-columns:1fr;gap:6px}nav strong{font-size:21px;float:right;margin-left:8px}
nav span{display:block}#response .fields{grid-template-columns:1fr 1fr}#response label:last-child{grid-column:1/-1}}
"""


_SCRIPT = r"""
(() => {
  'use strict';
  const get = id => document.getElementById(id);
  const data = JSON.parse(get('study').textContent);
  const grades = Object.entries(data.targets);
  const designs = data.designs;
  const stages = {warp:'Warp', tone:'Tone', follow:'Follow', black:'Black Level', toning:'Toning',
                  appearance:'Appearance', output:'Output', hue:'Hue', density:'Density', exposure:'Exposure',
                  hue_density:'Hue + Density', saturation:'Saturation', compression:'Chroma Compression'};
  const parent = {hue:'warp', density:'warp', exposure:'warp', hue_density:'warp',
                  saturation:'appearance', compression:'appearance'};
  const parts = order => [...order].map(token => data.parts[token]);
  const pipeline = (order,mode) => [...parts(order).flatMap(s => s==='tone' ? [s,'follow'] : [s]),
                                    ...(mode==='aces' ? ['output'] : [])];
  const domains = {warp:'Input hue (°)', tone:'Input H–K', follow:'log₂ elasticity',
                   black:'Input J_A', toning:'Neutral |J_A|', appearance:'Input C at J_A = 100',
                   output:'Input AP1 channel'};
  const notes = {
    toning:'Pair sensitivity measures the local RMS response per unit edit to each independent a/b pair. Amount sensitivity measures the response per unit of shared highlight amount. Means use photo weights.',
    appearance:'Overlap measures the fraction of weighted local movement in J_A, a, b reproduced by the other active Appearance sliders. Slopes sample the complete response at J_A = 100 and chroma 0, pivot and 400.',
    output:'Each curve varies one AP1 channel while holding both other channels at 1.',
    tone:'Raw source anchors are shown alongside their actual mappings and the effective anchor positions used by the curve.'
  };
  let key = data.recommended;
  const ranking = Object.fromEntries(data.ranking.map(r => [r.design, r]));
  const stage = get('stage'), order = get('order'), scope = get('scope'), status = get('status'), sort = get('sort');
  const grade = get('grade'), panel = get('panel'), series = get('series'), cursor = get('cursor');
  const fmt = (v,n=4) => Number.isFinite(v) ? +v.toPrecision(n) : '—';
  const pct = v => Number.isFinite(v) ? (v > 0 ? '+' : '') + v.toFixed(2)+'%' : '—';
  const share = v => Number.isFinite(v) ? (100*v).toFixed(1)+'%' : '—';
  const diff = (v, ref) => ref > 0 ? 100*(v/ref-1) : null;
  const signed = x => (x > 0 ? '+' : '') + x;
  const color = x => x < 0 ? 'good' : x > 0 ? 'bad' : '';
  function el(tag, text, cls='') {
    const node = document.createElement(tag);
    node.textContent = text;
    node.className = cls;
    return node;
  }
  const delta = v => el('span', pct(v), color(v));
  const group = design => {
    const edits = Object.keys(design.groups).map(s => stages[s]);
    if (design.order!==data.default_order) edits.unshift('Order '+design.order);
    return edits.join(' + ') || 'Reference';
  };
  const value = row => !scope.value ? row.mean_change_pct.holdout : scope.value === 'display' ?
    row.display_change_pct : row.changes_pct[scope.value].holdout;
  const flag = r => designs[r.design].diagnostic ? 'Diagnostic only' : !r.eligible ? 'Excluded' :
    r.in_band ? 'In 3% band' : 'Eligible';
  const current = () => data.targets[grade.value];
  const reference = () => current().fits.reference || {curves:{},screens:{},settings:{},bounds:{},regions:{},starts:[]};
  const winner = () => current().fits[key] || reference();
  const stageOrder = r => data.stages.findIndex(s => s in designs[r.design].groups);
  const controls = r => r.controls[data.targets[scope.value]?.mode || 'aces'];
  const edited = data.stages.filter(s=>data.ranking.some(r=>s in designs[r.design].groups));
  for (const s of edited) stage.add(new Option(stages[s],s));
  stage.disabled = !edited.length;
  const orders = [...new Set(data.ranking.map(r=>designs[r.design].order))].sort();
  if (orders.includes(data.default_order) && orders.length>1) order.add(new Option('Changed orders','changed'));
  for (const id of orders) {
    const label = parts(id).map(s=>stages[s]).join(' → ');
    order.add(new Option(id+' · '+label,id));
  }
  order.disabled = orders.length===1;
  const display = grades.find(([,g])=>g.mode==='aces')?.[0];
  if (!display) scope.querySelector('[value=display]').remove();
  for (const [id,g] of grades) {
    grade.add(new Option(g.label,id));
    scope.add(new Option(g.label,id));
  }

  function table(id, columns, rows) {
    const t = document.createElement('table');
    const headings = t.createTHead().insertRow();
    for (const c of columns) headings.append(el('th',c));
    const body = t.createTBody();
    for (const {cells,active} of rows) {
      const row = body.insertRow();
      if (active) row.className = 'active';
      cells.forEach((c,i) => {
        const cell = document.createElement(i ? 'td' : 'th');
        cell.append(c);
        row.append(cell);
      });
    }
    get(id).replaceChildren(t);
  }

  function listed(r) {
    const d = designs[r.design];
    if (stage.value && !(stage.value in d.groups)) return false;
    if (order.value==='changed' ? d.order===data.default_order : order.value && d.order!==order.value) return false;
    if (status.value === 'diagnostic') return d.diagnostic;
    if (status.value === 'excluded') return !r.eligible && !d.diagnostic;
    return !status.value || r[status.value];
  }

  function list(scroll) {
    const rankBy = {stage:stageOrder, controls, cost:r=>r.cost, loss:value}[sort.value];
    const rows = data.ranking.filter(listed).sort((a,b)=>rankBy(a)-rankBy(b) || value(a)-value(b));
    const span = Math.max(.01,...rows.map(r=>Math.abs(value(r))));
    get('count').textContent = rows.length+' of '+data.ranking.length+' designs · scale ±'+span.toFixed(2)+'%';
    const box = get('list');
    box.replaceChildren();
    get('detail').hidden = !rows.length;
    if (!rows.length) {
      box.textContent = 'No matching designs. Choose another filter.';
      return;
    }
    if (!listed(ranking[key])) key = rows[0].design;
    for (const r of rows) {
      const d = designs[r.design], v = value(r);
      const b = el('button','');
      b.setAttribute('aria-pressed', String(r.design === key));
      b.dataset.design = r.design;
      b.append(el('strong',d.label), delta(v), el('small',group(d)+' · '+flag(r)+' · '+r.controls.xyz+' XYZ / '+
        r.controls.aces+' display · cost '+signed(r.cost)));
      const lane = el('span','','track');
      const bar = el('i','',color(v));
      bar.style.width = 50*Math.abs(v)/span+'%';
      bar.style.left = (50+50*Math.min(0,v)/span)+'%';
      lane.append(bar);
      b.append(lane);
      b.onclick = () => {
        box.querySelector('[aria-pressed=true]').setAttribute('aria-pressed','false');
        b.setAttribute('aria-pressed','true');
        key = r.design;
        draw(true);
        if (matchMedia('(max-width:900px)').matches) get('detail').scrollIntoView();
      };
      box.append(b);
    }
    const picked = box.querySelector('[aria-pressed=true]');
    if (scroll) box.scrollTop += picked.getBoundingClientRect().top - box.getBoundingClientRect().top;
    else box.scrollTop = 0;
    draw(true);
  }

  function draw(resetStage) {
    const d = designs[key], r = ranking[key];
    get('phase').textContent = group(d)+' · '+d.phase;
    get('title').textContent = d.label;
    get('description').textContent = d.description;
    const counts = r.controls.xyz+' XYZ / '+r.controls.aces+' display sliders · cost '+signed(r.cost);
    const outcome = el('strong',flag(r),r.eligible?'good':'bad');
    get('decision').replaceChildren(outcome,' · '+counts+' · all grades ',delta(r.mean_change_pct.holdout),
      ' · display ',delta(r.display_change_pct));
    if (r.reasons.length) get('decision').append(el('p',r.reasons.join(' · '),'bad'));
    get('constants').textContent = Object.entries(d.constants).map(([k,v])=>k+' = '+fmt(v,7)).join(' · ');
    const changed = Object.keys(d.groups);
    if (resetStage && changed.includes('output') && current().mode==='xyz' && !data.targets[scope.value] && display)
      grade.value = display;
    const rows = grades.map(([name,target])=>{
      const button = el('button',target.label);
      button.onclick = () => { grade.value = name; draw(false); };
      const w = target.fits[key] || target.fits.reference;
      const change = r.changes_pct[name];
      return {active:name===grade.value, cells:[button,fmt(w.fit.loss),delta(change.fit),
        fmt(w.holdout.loss),delta(change.holdout),fmt(w.holdout.mean_delta_e),fmt(w.holdout.p95_delta_e),
        w.start ?? 'Reset']};
    });
    table('grades',['Grade','Train','Change','Holdout','Change','Mean ΔE','P95 ΔE','Start'],rows);
    const w = winner();
    get('trial').textContent = (current().fits[key] ? '' : 'Output is bypassed. Showing the XYZ reference. ') +
      (w.start===null ? 'Reset' : 'Start '+w.start)+' · '+w.termination+' · holdout loss '+fmt(w.holdout.loss,6);
    const coverage = get('coverage'), mask = current().filter;
    coverage.hidden = !mask;
    if (mask) {
      coverage.querySelector('strong').textContent = current().label+' · pixel coverage';
      coverage.querySelector('p').textContent = mask.rule+' · Used pixels have positive photo weight after masking.';
      table('mask',['Split','Original pixels','Retained','Used','Retained photo mass'],
        [['fit','Training'],['holdout','Holdout']].map(([name,label])=>{
          const part = mask[name];
          return {cells:[label,...[part.pixels,part.retained,part.supported].map(x=>x.toLocaleString('en-US')),
            (part.mass*100).toFixed(3)+'%']};
        }));
    }
    const available = pipeline(d.order,current().mode).filter(s=>w.curves[s]);
    const preferred = resetStage ? (stage.value || changed[0]) : panel.value;
    panel.replaceChildren(...available.map(s=>new Option(stages[s],s)));
    if (available.includes(preferred)) panel.value = preferred;
    else panel.value = available.find(s=>parent[s]===preferred) || available[0];
    const path = get('pipeline');
    path.replaceChildren(el('strong',d.order),el('span','Linear'));
    for (const id of available) {
      const button = el('button',stages[id]);
      button.dataset.panel = id;
      button.onclick = () => { panel.value = id; response(); get('response').scrollIntoView({block:'nearest'}); };
      path.append(' → ',button);
    }
    response();
    details();
  }

  function details() {
    const w = winner(), ref = reference();
    table('starts',['Start','Train','Holdout','vs paired','Mean ΔE','P95 ΔE','Steps','Stop'],
      w.starts.map(s=>{
        const paired = ref.starts.find(other=>other.start===s.start);
        return {active:s.start===w.start,cells:[s.start,fmt(s.fit.loss),fmt(s.holdout.loss),
          delta(diff(s.holdout.loss,paired?.holdout.loss)),fmt(s.holdout.mean_delta_e),
          fmt(s.holdout.p95_delta_e),s.iterations,s.termination]};
      }));
    const bound = (f,n) => f.bounds.lower?.includes(n) ? 'Lower' : f.bounds.upper?.includes(n) ? 'Upper' : '';
    const names = new Set([...Object.keys(w.settings),...Object.keys(ref.settings)]);
    get('settings-title').textContent = 'Active controls · '+Object.keys(w.settings).length+
      ' fitted, '+[...names].filter(n=>bound(w,n)).length+' at bounds';
    table('settings',['Control','Selected','Bound','Reference','Bound'],[...names].map(n=>({
      cells:[n,fmt(w.settings[n],9),bound(w,n),fmt(ref.settings[n],9),bound(ref,n)]})));
    const regions = Object.entries(w.regions).sort((a,b)=>b[1].share-a[1].share);
    table('regions',['Region','Share','Loss','vs ref','Mean ΔE','P95 ΔE','Lightness','Chroma','Hue'],
      regions.map(([n,v])=>({cells:[n,share(v.share),fmt(v.loss),delta(diff(v.loss,ref.regions[n]?.loss)),
        fmt(v.mean_delta_e),fmt(v.p95_delta_e),...['lightness','chroma','hue'].map(k=>share(v.components[k]))]})));
  }

  function response() {
    const s = panel.value, w = winner(), ref = reference();
    for (const b of get('pipeline').querySelectorAll('button'))
      b.setAttribute('aria-pressed',String(s===b.dataset.panel));
    const names = Object.keys(w.curves[s]);
    const previous = series.value;
    series.replaceChildren(...names.map(n=>new Option(n,n)));
    if (names.includes(previous)) series.value = previous;
    get('axis').textContent = domains[parent[s] || s];
    plot();
    const screen = w.screens[s];
    const print = v => {
      if (Array.isArray(v)) return v.map(print).join(' · ');
      if (v && typeof v === 'object') return Object.entries(v).map(([k,x])=>k+' '+print(x)).join(' · ');
      return typeof v === 'number' ? fmt(v,6) : v ?? '—';
    };
    get('summary').textContent = stages[s]+' checks · '+(screen.passed ? 'Passed' : 'Failed');
    get('summary').className = screen.passed ? 'good' : 'bad';
    table('checks',['Measure','Selected','Reference'],Object.keys(screen).map(k=>({
      cells:[k, String(print(screen[k])),String(print(ref.screens[s]?.[k]))]})));
    get('guide').textContent = notes[s] || '';
  }

  function counterpart(s,name) {
    const curves = reference().curves;
    if (curves[s]?.[name]) return [curves[s][name],stages[s]];
    if (parent[s]==='warp') return [curves.warp?.[name],'Warp'];
    // The whole Appearance stage exposes intermediate chroma only. Its
    // combined final chroma and lightness include the other operation.
    if (s==='saturation' && name==='Final chroma')
      return [curves.appearance?.['Before compression'],'Appearance before compression'];
    return [];
  }

  function plot() {
    const svg = get('plot'), out = get('readout'), note = get('comparison');
    const selected = winner().curves[panel.value][series.value];
    const [ref,label] = counterpart(panel.value,series.value);
    const valid = t => t && data.axes[t[0]].every(Number.isFinite) && t[1].every(Number.isFinite);
    // A failed screen can leave a hole in a curve. Do not bridge invalid samples.
    if (!valid(selected)) {
      svg.replaceChildren();
      note.textContent = '';
      svg.setAttribute('aria-label','Unavailable response');
      cursor.disabled = true;
      out.textContent = 'Curve unavailable. See stage checks.';
      return;
    }
    cursor.disabled = false;
    const paired = valid(ref);
    note.textContent = 'The cursor interpolates between samples. '+(paired ?
      'The dashed curve shows the winning reference fit for '+label+'.' :
      ref ? 'The reference curve has invalid samples.' : 'No separate reference curve is available for this operation.');
    svg.setAttribute('aria-label',paired ? 'Selected curve and dashed reference' : 'Selected curve');
    const xs = data.axes[selected[0]], ys = selected[1];
    const xr = paired ? data.axes[ref[0]] : [], yr = paired ? ref[1] : [];
    const left = Math.min(xs[0],xr[0] ?? xs[0]), right = Math.max(xs.at(-1),xr.at(-1) ?? xs.at(-1));
    const low = Math.min(...ys,...yr), high = Math.max(...ys,...yr);
    const pad = Math.max(.001,(high-low)*.06);
    const x = v=>75+552*(v-left)/(right-left);
    const y = v=>191-176*(v-low+pad)/(high-low+2*pad);
    const at = left+(right-left)*cursor.value/1000;
    function sample(a,b) {
      const i = a.findIndex(v=>v>=at);
      if (i<0) return b.at(-1);
      return i===0 ? b[i] : b[i-1]+(b[i]-b[i-1])*(at-a[i-1])/(a[i]-a[i-1]);
    }
    let graph = '';
    for (let k=0;k<=4;k++) {
      const xv = left+(right-left)*k/4, yv = low-pad+(high-low+2*pad)*k/4;
      graph += '<path stroke="#d6e0dc" d="M'+x(xv)+' 15V191 M75 '+y(yv)+'H627"/>'+
        '<text x="'+x(xv)+'" y="212" text-anchor="middle">'+fmt(xv)+'</text>'+
        '<text x="66" y="'+(y(yv)+4)+'" text-anchor="end">'+fmt(yv)+'</text>';
    }
    const draw = (a,b,color,dash) => {
      const coords = a.map((v,i)=>x(v).toFixed(2)+','+y(b[i]).toFixed(2)).join(' ');
      graph += '<polyline fill="none" stroke="'+color+'" stroke-width="2.3" stroke-dasharray="'+dash+
        '" points="'+coords+'"/><circle cx="'+x(at)+'" cy="'+y(sample(a,b))+'" r="4" fill="'+color+'"/>';
    };
    graph += '<path stroke="#52696b" d="M'+x(at)+' 14V191"/>';
    if (paired) draw(xr,yr,'#a03c1d','6 4');
    draw(xs,ys,'#006550','none');
    svg.innerHTML = graph;
    out.replaceChildren('Input '+fmt(at,5)+' · ',el('span','Selected '+fmt(sample(xs,ys),6),'good'));
    if (paired) out.append(' · ',el('span','Reference (dashed) '+fmt(sample(xr,yr),6),'bad'));
  }

  for (const node of [stage,order,scope,status,sort]) node.onchange = () => {
    if (data.targets[scope.value]) grade.value = scope.value;
    else if (scope.value==='display' && current().mode==='xyz') grade.value = display;
    list(false);
  };
  for (const button of document.querySelectorAll('[data-pick]')) button.onclick = () => {
    key = button.dataset.pick;
    stage.value = order.value = status.value = scope.value = '';
    sort.value = 'loss';
    list(true);
    get('ranking').scrollIntoView();
  };
  grade.onchange = () => draw(false);
  panel.onchange = response;
  series.onchange = plot;
  cursor.oninput = plot;
  list(true);
})();
"""
