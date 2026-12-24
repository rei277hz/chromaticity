"""Inspect named primary hues, fitted maps and errors in fixed source sectors offline."""
from html import escape
import json

from . import control_hue as study
from .control_html import _table, _target, _title


def label(d):
    if d == study.BASELINE:
        return "Original"
    if d.uniform:
        return f"Uniform {d.angles[0] - 30:+g}°"
    if d == study.BLUE:
        return "Blue focus"
    if d == study.WARM:
        return "Warm focus"
    return "Learned"


def _angle(value):
    return f'<span title="{value}°">{value:.3f}°</span>'


def _positions(data):
    rows = []
    for row in data["ranking"]:
        key = row["design"]
        d = data["designs"][key]
        spans = d["sector_widths"]
        if row["in_band"]:
            status = "Recommended" if key == data["recommended"] else "Within 1%"
        elif row["eligible"]:
            status = "Eligible"
        elif row["regressions"]:
            status = "Grade over +5%"
        else:
            status = "Screen failed"
        uniform = row["normalized_vs_uniform_pct"]
        rows.append([_title(d), *map(_angle, d["angles"]), f"{min(spans):.1f}–{max(spans):.1f}°",
                     f'{row["mean_change_pct"]["holdout"]:+.3f}%',
                     "—" if uniform is None else f"{uniform:+.3f}%", status])
    return _table(["Layout", *study.NAMES, "Arc widths", "vs original", "vs best uniform", "Selection"], rows)


def _placements(data):
    rows = []
    for record in data["selection"]["placements"]:
        d = study.Design.read(record["design"])
        key = record["seed"]
        name = _title(data["designs"][key])
        initial = data["selection"]["mean_training_ratio"][key]
        result = _title(data["designs"][d.key]) if d.key in data["designs"] else "—"
        rows.append([name, *map(_angle, d.angles), f"{100. * (initial - 1.):+.3f}%",
                     f'{100. * (record["ratio"] - 1.):+.3f}%', record["iterations"], result])
    return _table(["Training seed", *study.NAMES, "Initial loss", "Placement loss", "Steps", "Full refit"], rows)


def _checks(data):
    rows = []
    for r in data["ranking"]:
        sensitivity = r["omit_start_pct"]
        failed = set(r["folds"] + r["warp_failures"] + r["inverse_failures"])
        rows.append([_title(data["designs"][r["design"]]), f'{r["mean_delta_e"]:.5f}',
                     f'{r["mean_p95_delta_e"]:.4f}', f'{min(sensitivity):+.3f}% to {max(sensitivity):+.3f}%',
                     f'{r["min_rate"]:.3g}', f'{r["max_rate"]:.3g}',
                     r["winner_termination"].get("iteration limit", 0),
                     ", ".join(_target(data["targets"][name]) for name in sorted(failed)) or "Pass"])
    return _table(["Layout", "Mean ΔE", "Mean P95 ΔE", "Omit one start", "Min rate", "Max rate",
                   "Winners at cap", "Failed grades"], rows)


def _plot(data):
    def options(selected):
        return "".join(f'<option value="{k}"{" selected" if k == selected else ""}>{_title(data["designs"][k])}</option>'
                       for row in data["ranking"] if (k := row["design"]))

    grades = "".join(f'<option value="{n}">{_target(t)}</option>' for n, t in data["targets"].items())
    layouts = {}
    for row in data["ranking"]:
        key = row["design"]
        d = data["designs"][key]
        layouts[key] = {k: d[k] for k in ("label", "angles", "sector_widths", "midpoints")}
        layouts[key]["bands"] = row["hue_errors"]
        layouts[key]["grades"] = {
            name: dict(target["designs"][key]["winner"]["hue"], change=row["changes_pct"][name]["holdout"])
            for name, target in data["targets"].items()}
    payload = json.dumps(dict(layouts=layouts, names=study.NAMES, bands=data["hue_bands"]),
                         allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    selected = data["best_uneven"] or next(r["design"] for r in data["ranking"]
                                          if not data["designs"][r["design"]]["uniform"])
    return f"""
<style>
#hue-view .choices{{display:flex;gap:10px 22px;flex-wrap:wrap;margin:14px 0}}
#hue-view .panes{{display:grid;grid-template-columns:minmax(270px, 1fr) minmax(0, 2fr);gap:18px;align-items:center}}
#hue-view label{{max-width:100%}}#hue-view .note{{margin:8px 0 0}}
#hue-view .highlight{{color:#006653}}#hue-view .compare{{color:#9f341c}}
#hue-view .panes div{{min-width:0}}
#hue-view .scroll{{margin:8px 0}}
@media(max-width:890px){{#hue-view .panes{{grid-template-columns:1fr}}#hue-wheel{{max-width:390px;margin:auto}}}}
</style>
<section class="curves" id="hue-view">
<h2>Where do the anchors land?</h2>
<div class="choices">
<label class="highlight">Outer ring <select id="hue-layout">{options(selected)}</select></label>
<label class="compare">Inner ring <select id="hue-reference">{options(data["baseline"])}</select></label>
<label>Grade <select id="hue-grade">{grades}</select></label>
</div>
<div class="panes"><div>
<svg id="hue-wheel" viewBox="0 0 360 340" role="img" aria-label="Primary and midpoint input angles"></svg>
<p class="note">Dots mark the six input hues. Diamonds mark the halfway controls.
Angles increase counterclockwise from the right.</p></div>
<div><div class="choices">
<label>Map <select id="hue-kind"><option value="shift">Hue shift in degrees</option>
<option value="gain">Radial gain</option><option value="exposure">Exposure before protection in EV</option></select></label>
<label>Input hue <input type="range" id="hue-sample" min="0" max="360" value="270"><output></output></label></div>
<svg id="hue-map" viewBox="0 0 740 218" role="img" aria-label="Warp response versus input angle"></svg>
<p class="readout" aria-live="polite"></p><p><a id="hue-files">Winning settings and files</a></p>
</div></div>
<div class="scroll"><table id="hue-numbers"><thead><tr><th>Outer ring</th><th>Input</th><th>Destination</th>
<th>Following arc</th><th>Transition</th><th>Input midpoint</th><th>Destination midpoint</th></tr></thead><tbody></tbody></table></div>
<h3>Holdout loss by source hue across all grades</h3>
<p class="note">The bars use fixed 15° source intervals with saturation ≥ 0.2. Each grade’s original total
loss is 100. The selected grade above affects only the Warp map and destination angles.</p>
<svg id="hue-errors" viewBox="0 0 1000 180" role="img" aria-label="Error contributions across all grades"></svg>
<script type="application/json">{payload}</script></section>""" + _SCRIPT


def explore(data):
    def title(k):
        return _title(data["designs"][data[k]]) if data[k] else "None eligible"

    stops = ", ".join(f"{count} {escape(key)}" for key, count in data["search"]["termination"].items())
    return f"""<section><h2>Shared layout recommendation</h2>
<p><strong>{title('recommended')}</strong> is the recommendation. The best eligible uneven layout is
<strong>{title('best_uneven')}</strong> and the best eligible uniform layout is <strong>{title('best_uniform')}</strong>.
The study prefers the original, then a uniform rotation, within 1% of the lowest eligible normalized loss.
Any failed numerical screen or grade more than 5% worse than the original excludes a layout.</p>
{_positions(data)}
<p class="note">The comparisons use the same eight starts and up to {data['search']['max_iterations']} scaled
L-BFGS steps. Shown angles use three decimals. Fits and JSON retain full precision.</p>
<details><summary>Continuous placement on training colors</summary>
<p>Start with the original, two focused presets and five uniform rotations selected by training loss.
Each grade retains its own Linear transform while Warp and later stages adapt.
All stages start fresh for the three best distinct new uneven layouts.</p>{_placements(data)}</details>
<details><summary>Stability and numerical checks</summary>
<p>Omit one matched start at a time and select both winners again on training. Rates are sampled output
degrees per input degree across all fitted maps. Screens check Warp, Toning and Appearance and Follow recovery.
Across all starts the stop counts are {stops}.</p>{_checks(data)}</details></section>{_plot(data)}"""


_SCRIPT = """
<script>
(() => {
  const get = id => document.getElementById('hue-'+id);
  const root = get('view');
  const data = JSON.parse(root.querySelector('script').textContent);
  const [layout, reference, grade, kind] = root.querySelectorAll('select');
  const cursor = get('sample');
  const ink = ['#006653', '#9f341c'];
  const hues = ['#d84938','#d9a428','#339151','#0a9eac','#4065ce','#ba4fa2'];
  const angle = v => (+v.toFixed(3))+'°';
  const fmt = x => +x.toFixed(3);
  const polar = (a,r) => [180 + r*Math.cos(a*Math.PI/180), 170 - r*Math.sin(a*Math.PI/180)];
  const label = (x,y,str,anchor='middle') => '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+str+'</text>';
  const line = (a,b,color,size=1) => '<path d="M'+a.join(' ')+'L'+b.join(' ')+'" stroke="'+color+'" stroke-width="'+size+'"/>';
  function rings(rows) {
    let svg = '';
    for (let a=0; a<360; a+=5) {
      svg += line(polar(a,a%30===0?112:118),polar(a,122),'#96a9ac');
    }
    rows.forEach((row,k) => {
      const radius = 103 - k*26;
      svg += '<circle cx="180" cy="170" r="'+radius+'" fill="none" stroke="'+ink[k]+'" stroke-width="1.5"/>';
      row.angles.forEach((a,i) => {
        const [x,y] = polar(a,radius);
        const [mx,my] = polar(row.midpoints[i],radius);
        svg += '<circle cx="'+x+'" cy="'+y+'" r="6.5" fill="'+hues[i]+'" stroke="white" stroke-width="1.5">'+
               '<title>'+data.names[i]+' '+a+'°</title></circle>';
        svg += '<path d="M'+mx+' '+(my-4)+'l4 4 -4 4 -4 -4Z" fill="'+ink[k]+'"><title>'+
               data.names[i]+'–'+data.names[(i+1)%6]+' '+row.midpoints[i]+'°</title></path>';
        if (!k) {
          const [lx,ly] = polar(30+60*i,145);
          svg += line(polar(a,111),polar(30+60*i,125),hues[i],1.4);
          svg += label(lx,ly-1,data.names[i])+label(lx,ly+14,angle(a));
        }
      });
    });
    svg += line(polar(+cursor.value,46),polar(+cursor.value,123),'#17333b',1.4);
    svg += label(180,175,cursor.value+'°');
    get('wheel').innerHTML = svg;
  }
  function curves(rows) {
    const key = kind.value;
    const traces = rows.map(row => row.grades[grade.value][key]);
    const neutral = key==='gain'?1:0;
    const low = Math.min(neutral,...traces.flat());
    const high = Math.max(...traces.flat(),neutral, low+.01);
    const x = i => 58 + 652*i/360;
    const y = v => 185 - 164*(v-low)/(high-low);
    const index = +cursor.value;
    let svg = '';
    for (let h=0;h<=360;h+=60) {
      svg += line([x(h),21],[x(h),185],'#d8e1de')+label(x(h),206,h+'°');
    }
    for (let i=0;i<=4;i++) {
      const v = low + (high-low)*i/4;
      svg += line([58,y(v)],[710,y(v)],'#d8e1de')+label(50,y(v)+4,fmt(v),'end');
    }
    svg += line([58,y(neutral)],[710,y(neutral)],'#96a9ac');
    rows[0].angles.forEach((a,i) => {
      svg += '<circle cx="'+x(a)+'" cy="11" r="4" fill="'+hues[i]+'"/>';
    });
    svg += line([x(index),19],[x(index),185],'#17333b');
    for (const k of [1,0]) {
      const points = traces[k].map((v,i)=>x(i)+','+y(v)).join(' ');
      svg += '<polyline points="'+points+'" fill="none" stroke="'+ink[k]+'" stroke-width="2.4" stroke-dasharray="'+
             (k?'6 4':'none')+'"/><circle cx="'+x(index)+'" cy="'+y(traces[k][index])+'" r="4" fill="'+ink[k]+'"/>';
    }
    get('map').innerHTML = svg;
    root.querySelector('output').value = index+'°';
    root.querySelector('.readout').textContent = rows.map((row,k)=>
      row.label+'  '+fmt(traces[k][index])+'  ·  loss '+fmt(row.grades[grade.value].change)+'% vs original').join('   /   ');
    get('files').href = '#'+grade.value+'-'+layout.value;
  }
  function errors(rows) {
    const peak = Math.max(.001,...rows.flatMap(row=>row.bands.map(b=>b?.contribution || 0)));
    let svg = '';
    for (let i=0;i<=4;i++) {
      const y = 150-i*33;
      svg += line([49,y],[961,y],'#d8e1de')+label(44,y+4,fmt(peak*i/4),'end');
    }
    for (let i=0;i<=24;i+=2) svg += label(49+38*i,170,i*15+'°');
    rows.forEach((row,k) => row.bands.forEach((b,i) => {
      if (!b) return;
      const h = 132*b.contribution/peak;
      svg += '<rect x="'+(54+38*i+14*k)+'" y="'+(150-h)+'" width="13" height="'+h+'" fill="'+ink[k]+'">'+
             '<title>'+row.label+' · '+data.bands[i]+' · '+fmt(b.contribution)+' points · mean ΔE '+fmt(b.mean_delta_e)+'</title></rect>';
    }));
    get('errors').innerHTML = svg;
  }
  function draw() {
    const rows = [layout.value,reference.value].map(key => data.layouts[key]);
    const row = rows[0], w = row.grades[grade.value];
    rings(rows);
    curves(rows);
    errors(rows);
    get('numbers').querySelector('tbody').innerHTML = row.angles.map((a,i) =>
      '<tr><th>'+data.names[i]+'</th><td title="'+a+'°">'+angle(a)+'</td><td>'+angle(w.destinations[i])+
      '</td><td>'+angle(row.sector_widths[i])+'</td><td>'+data.names[i]+'–'+data.names[(i+1)%6]+
      '</td><td>'+angle(row.midpoints[i])+'</td><td>'+angle(w.midpoints[i])+'</td></tr>').join('');
  }
  for (const choice of [layout,reference,grade,kind]) choice.onchange = draw;
  cursor.oninput = () => {
    const rows = [layout.value,reference.value].map(key => data.layouts[key]);
    rings(rows);
    curves(rows);
  };
  draw();
})();
</script>"""
