"""Self-contained, offline HTML for the fitted controls and shared error bins."""
from html import escape
import json
from statistics import median

from . import control_scores as scores


_STYLE = """
:root{font:16px/1.5 system-ui,sans-serif;color:#17333b;background:#f4f6f5;
 --green:#006653;--rust:#9f341c;--line:#d8e1de;--muted:#48616a}
*{box-sizing:border-box}body{margin:0}main{max-width:1300px;margin:auto;padding:38px 20px 70px}
h1,h2,h3,p{margin:0 0 .7rem}h1,h2,h3{line-height:1.2;letter-spacing:-.025em}
h1{font-size:clamp(29px,4vw,48px)}h2{font-size:25px}h3{font-size:19px;margin-top:20px}
header div{font-size:.78rem;color:var(--green);letter-spacing:.14em;text-transform:uppercase;font-weight:700}
a,summary{color:var(--green);text-underline-offset:3px}summary{cursor:pointer;font-weight:620;padding:10px 0}
nav,.files{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;margin:12px 0}
p{max-width:100ch}.note{font-size:14px;color:var(--muted)}
section{background:#fff;border:1px solid var(--line);border-radius:12px;padding:24px;margin-top:20px}
details{border-top:1px solid var(--line)}details details{margin-left:15px}details:target{background:#f4fbfa}
.scroll{overflow:auto;margin-bottom:14px;max-height:72vh}
table{border-collapse:separate;border-spacing:0;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
th,td{background:white;border-bottom:1px solid var(--line);text-align:right;padding:8px 10px}
th:first-child{position:sticky;left:0;text-align:left;z-index:1}
thead th{font-size:13px;background:#eaf1ef;color:var(--muted);position:sticky;top:0;z-index:2}
thead th:first-child{z-index:3}tbody th{font-weight:540}tbody tr:hover :is(th,td){background-color:#f2f9f7}
.good,.bad{font-weight:680;color:var(--green)}.bad{color:var(--rust)}
.bad.flag{padding:3px 5px;background:#ffebe3;border-radius:3px}
.count{color:var(--green);font-size:12px}
.ramp{margin:16px 0 26px}.ramp svg{display:block;width:100%;color:var(--muted);font-size:13px}
select{font:inherit;color:inherit;background:white;border:1px solid #bacdc8;border-radius:5px;padding:5px}
.stocks td:nth-of-type(4n+1){border-left:2px solid var(--line)}
.ramp label{display:inline-block;margin:0 12px 8px 0}
.ramp .legend{font-size:14px;font-weight:620;display:flex;flex-wrap:wrap;gap:6px 20px}
.ramp .legend span{border-left:12px solid;padding-left:5px}
.swatches{display:flex;gap:2px;min-width:240px}
.swatches span{display:block;height:27px;flex:1;border-radius:2px}
.swatches .selected{outline:2px solid #153234;outline-offset:1px}
.sweeps input{accent-color:var(--green);width:min(85%,340px);vertical-align:middle}
.sweeps button{font:inherit;border:1px solid var(--line);background:white;border-radius:5px;cursor:pointer}
.sweeps label{display:inline-block;margin:0 20px 12px 0}
.curves svg{width:100%;display:block;color:var(--muted);font-size:13px}
.curves text{fill:currentColor}
.curves label{display:inline-flex;gap:8px;align-items:center;flex-wrap:wrap}
.curves output{min-width:5ch;font-variant-numeric:tabular-nums;font-weight:600}
.curves .readout{color:var(--green);font-variant-numeric:tabular-nums}
.curves select{max-width:100%}
.curves input{accent-color:var(--green);width:min(230px,60vw)}
@media(max-width:690px){section{padding:12px}main{padding:20px 8px}td,th{padding:6px}table{font-size:13px}}
"""

_SCRIPT = """
function showDesign() {
  const row = document.getElementById(location.hash.slice(1));
  if (row && row.tagName === 'DETAILS') { row.open = true; row.scrollIntoView(); }
}
window.addEventListener('hashchange', showDesign);
showDesign();
for (const block of document.querySelectorAll('.hue-sweep')) {
  const data = JSON.parse(block.querySelector('script').textContent);
  const [adjustment,metric] = block.querySelectorAll('select');
  const [slider,cursor] = block.querySelectorAll('input');
  const svg = block.querySelector('svg');
  const families = {matrix:'Matrix', anchor:'Anchor shaping', midpoint:'Transition editing'};
  const hueShift = data.metrics.length;
  data.metrics.push('Hue shift (°)');
  for (const move of data.moves) {
    for (const sample of move.samples) {
      sample.push(sample[0].map((angle,i) => angle - data.input_hue[i]));
    }
  }
  const presets = {
    'Exposure': [' stops',4,'Raise or lower brightness near 270°. Neutral Protection reduces the effect on low-saturation colors.'],
    'Density': ['%',2,'Change the gain at 270°. Warp restores brightness by scaling the whole color.'],
    'Hue': ['°',hueShift,'Rotate the 270° anchor. Check Density gain to see whether the move affects neighboring colors’ density.'],
    'Perpendicular Spread': ['%',1,'Scale the matrix’s perpendicular axis at 270°. Check both hue and gain on either side.'],
    'Perpendicular Hue': ['°',2,'Rotate the matrix’s perpendicular axis at 270°. Check both hue and gain on either side.'],
    'Hue Separation': [' stops',1,'Spread or gather hues around 270°. One stop doubles the angular derivative at the anchor.'],
    'Density Balance': [' stops',2,'Positive values raise gain toward 300° and lower it toward 240°. The 270° anchor stays fixed.'],
    'Midpoint Hue': ['%',hueShift,'Move the 300° hue toward either neighbor. The percentage is relative to half the output gap.'],
    'Midpoint Density': [' stops',2,'Adjust gain at 300° without changing hue. One stop doubles the midpoint gain.']
  };
  data.moves.forEach((m,i) => adjustment.add(new Option(families[m.geometry]+' · '+m.name,i)));
  data.metrics.forEach((m,i) => metric.add(new Option(m,i)));
  adjustment.value = data.moves.findIndex(m => m.name==='Hue Separation');
  function draw() {
    const move = data.moves[adjustment.value];
    const samples = move.samples[slider.value];
    const line = samples[metric.value];
    const reference = move.samples[move.steps.indexOf(0)][metric.value];
    const low = Math.min(...line,...reference);
    const high = Math.max(...line,...reference);
    const pad = Math.max(.1,(high-low)*.08);
    const x = i => 72+2.2*i;
    const y = v => 216-192*(v-low+pad)/(high-low+2*pad);
    const read = v => +v.toFixed(3);
    const index = +cursor.value;
    let out = '';
    for (let i=0; i<=360; i+=30) {
      out += `<path d="M${x(i)} 24 V216" stroke="#d8e1de"/><text x="${x(i)}" y="238" text-anchor="middle">${i}°</text>`;
    }
    for (let i=0; i<=4; i++) {
      const v = low-pad+i*(high-low+2*pad)/4;
      out += `<path d="M72 ${y(v)}H864" stroke="#d8e1de"/><text x="65" y="${y(v)+4}" text-anchor="end">${read(v)}</text>`;
    }
    [reference,line].forEach((s,i) => {
      const points = s.map((v,j) => x(j)+','+y(v)).join(' ');
      out += `<polyline points="${points}" fill="none" stroke-width="2.4" stroke="${i?'#006653':'#ae4824'}" stroke-dasharray="${i?'none':'6 4'}"/>`;
    });
    svg.innerHTML = out+`<path d="M${x(index)} 24V216" stroke="#17333b"/><circle cx="${x(index)}" cy="${y(line[index])}" r="4.5" fill="#17333b"/>`;
    const [unit] = presets[move.name];
    block.querySelector('output').value = read(move.steps[slider.value])+unit;
    block.querySelector('.readout').textContent = index+'° input · '+data.metrics.map((label,i) =>
      label+' '+read(samples[i][index])).join(' · ');
    block.querySelector('.range').textContent = 'Minimum angular derivative '+read(Math.min(...samples[1]))+
      ' · Total rotation around the circle '+read(samples[0][360]-samples[0][0])+'°';
  }
  function choose() {
    const move = data.moves[adjustment.value];
    const [,plot,hint] = presets[move.name];
    metric.value = plot;
    block.querySelector('.hint').textContent = hint;
    slider.max = move.steps.length-1;
    slider.value = Math.min(+slider.max,move.steps.indexOf(0)+5);
    cursor.value = move.center;
    draw();
  }
  adjustment.addEventListener('change',choose);
  for (const control of [metric,slider,cursor]) control.addEventListener('input',draw);
  block.querySelector('button').onclick = () => {
    slider.value = data.moves[adjustment.value].steps.indexOf(0);
    draw();
  };
  choose();
}
for (const block of document.querySelectorAll('.sweeps')) {
  const {colors, moves} = JSON.parse(block.querySelector('script').textContent);
  const choice = block.querySelector('select');
  const slider = block.querySelector('input');
  colors.forEach((name, i) => choice.add(new Option(name, i)));
  function draw() {
    const rows = moves.map(move => {
      const swatches = move.samples.map(step => step[+choice.value]);
      const middle = move.steps.indexOf(0);
      const end = +slider.value < 0 ? 0 : swatches.length - 1;
      const index = middle + Math.round(Math.abs(slider.value) * (end - middle) / 8);
      const sample = swatches[index];
      const strip = swatches.map((s,i) =>
        `<span class="${i===index?'selected':''}" style="background:${s.preview}"></span>`).join('');
      const hue = sample.hue == null ? '—' : sample.hue.toFixed(1) + '°';
      return `<tr><th scope="row">${move.name}</th><td>${+move.steps[index].toFixed(3)} ${move.unit}</td>
        <td><div class="swatches">${strip}</div></td><td>${sample.ja.toFixed(2)}</td>
        <td>${sample.c.toFixed(2)}</td><td>${sample.brightness.toFixed(2)}</td><td>${hue}</td>
        <td>${sample.clipped?'Yes':'—'}</td></tr>`;
    });
    block.querySelector('tbody').innerHTML = rows.join('');
  }
  block.addEventListener('input', draw);
  block.querySelector('button').onclick = () => { slider.value = 0; draw(); };
  draw();
}
for (const block of document.querySelectorAll('.stocks')) {
  const select = block.querySelector('select');
  function update() {
    for (const table of block.querySelectorAll('[data-design]')) {
      table.hidden = table.dataset.design !== select.value;
    }
  }
  select.addEventListener('change', update);
  update();
}
for (const block of document.querySelectorAll('.ramp')) {
  const data = JSON.parse(block.querySelector('script').textContent);
  const [choice, metric] = block.querySelectorAll('select');
  const svg = block.querySelector('svg');
  function draw() {
    const values = rows => rows.map(([j,a,b], i) => {
      const [tj,ta,tb] = data.target[i];
      if (metric.value === 'j') return j;
      if (metric.value === 'c') return Math.hypot(a,b);
      return Math.hypot(j-tj, a-ta, b-tb);
    });
    const series = [values(data.target), values(data.fitted[block.dataset.base]),
                    values(data.fitted[choice.value])];
    const min = Math.floor(Math.min(0, ...series.flat()));
    const max = Math.max(1, Math.ceil(Math.max(...series.flat())));
    const x = i => i ? 112 + (Math.log2(data.source_y[i]) + 16) * 47 : 58;
    const y = v => 202 - 182 * (v - min) / (max - min);
    const colors = ['#172d38','#ae4824','#006653'];
    let out = '';
    for (let i = 0; i <= 4; i++) {
      const v = min + (max - min) * i / 4;
      out += `<path d="M44 ${y(v)} H864" stroke="#d8e1de"/><text x="36" y="${y(v)+4}" text-anchor="end">${+v.toFixed(2)}</text>`;
    }
    for (let i = 0; i <= 16; i += 2) {
      out += `<text x="${112+i*47}" y="226" text-anchor="middle">${i-16}</text>`;
    }
    out += '<text x="58" y="226" text-anchor="middle">Black</text>';
    series.forEach((s,k) => {
      const points = s.slice(1).map((v,i) => x(i+1) + ',' + y(v)).join(' ');
      out += `<g stroke="${colors[k]}" fill="none" stroke-width="2.4">
        <polyline points="${points}" stroke-dasharray="${k===1?'6 4':'none'}"/>
        <circle cx="58" cy="${y(s[0])}" r="${7-2*k}"/></g>`;
      block.querySelectorAll('.legend span')[k].textContent =
        ['Target', 'Baseline', 'Selected design'][k] + ' at black ' + s[0].toFixed(3);
    });
    svg.innerHTML = out;
  }
  block.addEventListener('change', draw);
  draw();
}
"""


def _table(headers, rows):
    head = "".join(f'<th scope="col">{h}</th>' for h in headers)
    body = "".join(f'<tr><th scope="row">{first}</th>' + "".join(f"<td>{v}</td>" for v in cells)
                   + "</tr>" for first, *cells in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _delta(value):
    style = "good" if value < 0 else "bad" if value > 0 else ""
    if value > scores.REGRESSION_PCT:
        style += " flag"
    return f'<span class="{style}">{value:+.1f}%</span>' if value else "—"


def _title(design):
    if "label" in design:
        return escape(design["label"])
    if "geometry" in design:
        family = {"matrix": "Matrix", "anchor": "Anchor shaping", "midpoint": "Transition editing"}
        tone = "J_A" if design["ja_tone"] else "H–K"
        follow = "J_A" if design["ja_follow"] else "H–K"
        return f"{family[design['geometry']]} · {tone} / {follow}"
    if "response" in design:
        response = {"exposure": "Exposure + Spread", "density": "Density + Spread",
                    "blend": "Shared response + Spread", "independent": "Exposure + Radial Density",
                    "minimal": "Radial Density only"}[design["response"]]
        shoulder = {"slope": "Slope", "flat": "Flat", "brightness": "Preserve brightness",
                    "off": "No shoulder", "print": "Print"}[design["shoulder"]]
        return (f"{response} · {shoulder}" + (" · Linked" if design["simple"] else "")
                + (" · Follow" if design["follow"] else ""))
    if "ja_only" in design:
        light = {"separate": "Separate", "lift": "Lift only", "extended": "Extended",
                 "merged": "Merged"}[design["lightness"]]
        warp = "Warp J only" if design["ja_only"] else "Warp ray"
        return f"{light} · {warp}" + (" · Lift Chroma" if design["link"] else "")
    light = {"current": "Current", "toe": "Toe Lift", "black": "Black Level"}[design["lightness"]]
    tonal = "tonal" if design["tonal"] else "no tonal"
    return f"{light} · {tonal}" + (" · retention" if design["retention"] else "")


def _target(target):
    stock = escape(target["stock"])
    if target["mode"] == "xyz":
        return f"{stock} XYZ"
    ev = str(target["exposure_ev"]).replace("-", "−")
    return f"{stock} + 2383 EV{ev}"


def _ranking(report):
    rows = []
    density = report["study"] == "density"
    show_mean = "mean_delta_e" in report["ranking"][0]
    sensitivity = "holdout_excluding_black" in report["ranking"][0]["mean_change_pct"]
    stocks = list(report["ranking"][0]["stock_change_pct"])
    if len(stocks) == 1:
        stocks = []
    for entry in report["ranking"]:
        key = entry["design"]
        title = _title(report["designs"][key])
        count = entry["controls"]
        mean = entry["mean_change_pct"]
        badge = ' <span class="count">◆</span>' if entry["best_at_count"] else ""
        rows.append([title + badge, *([entry["round"]] if density else []),
                     f"{count['xyz']} / {count['aces']}",
                     *([f"{entry['mean_delta_e']:.3f}"] if show_mean else []),
                     _delta(mean["fit"]), _delta(mean["holdout"]),
                     *([_delta(mean["holdout_excluding_black"])] if sensitivity else []),
                     *[_delta(entry["stock_change_pct"][stock]["holdout"]) for stock in stocks],
                     *[_delta(entry["changes_pct"][name]["holdout"]) for name in report["targets"]]])
    return _table(["Design", *(["Round"] if density else []), "XYZ / ACES",
                   *(["Mean ΔE"] if show_mean else []), "Fit Δ", "Holdout Δ",
                   *(["Excl. black Δ"] if sensitivity else []),
                   *[escape(stock) + " mean" for stock in stocks],
                   *map(_target, report["targets"].values())], rows)


def _overlap(report):
    def typical(items):
        supported = [v for v in items if v is not None]
        return f"{median(supported):.1%}" if supported else "—"

    rows = []
    for row in report["ranking"]:
        key = row["design"]
        if report["designs"][key]["shoulder"] != "slope":
            continue
        values = [target["designs"][key]["winner"]["overlap"] for target in report["targets"].values()]
        rows.append([_title(report["designs"][key]),
                     typical(v for entry in values for v in entry.get("vertical_from_radial", [])),
                     typical(entry["slope_from_radial"] for entry in values),
                     typical(entry["slope_from_warp"] for entry in values)])
    return _table(["Design", "Vertical from radial", "Slope from radial", "Slope from both"], rows)


def _warp_choices(report):
    def title(key):
        return _title(report["designs"][key])

    def percent(value):
        return "—" if value is None else f"{value:.1%}"

    rows = []
    quality = []
    for row in report["ranking"]:
        label = title(row["design"])
        flags = ", ".join(_target(report["targets"][n]) for n in row["regressions"])
        quality.append([label, f"{row['gap_pct']:.2f}%", flags or "—", "Yes" if row["eligible"] else "—"])
        rows.append([label, *map(percent, row["secondary_overlap"]), sum(row["boundary_hits"].values()),
                     row["termination"].get("iteration limit", 0), *map(_delta, row["omit_start_pct"])])
    quality_table = _table(["Design", "Gap from best", "Over 5% worse", "Within limits"], quality)
    diagnostics = _table(["Design", "Secondary gain", "Secondary angle", "Boundary hits", "At cap",
                          "Omit 0", "Omit 1", "Omit 2"], rows)
    changes = []
    stocks = list(report["stock_holdout"])
    for pair in report["driver_changes"]:
        changes.append([title(pair["before"]), title(pair["after"]).split(" · ")[1],
                        _delta(pair["frozen_pct"]), _delta(pair["refit_pct"]),
                        *[_delta(pair["stocks"][s]["refit_pct"]) for s in stocks], pair["wins"]])
    changes_table = _table(["Start", "Switch to", "Frozen Δ", "Refit Δ",
                            *[escape(s) + " refit Δ" for s in stocks], "Wins"], changes)
    interactions = " · ".join(f"{geometry.title()} {v['mean']:+.2f}"
                              for geometry, v in report["interaction_pct_points"].items())
    data = json.dumps(report["hue_sweeps"], allow_nan=False)
    return f"""<section><h2>Recommended controls</h2>
<p><strong>{title(report['recommended'])}</strong>. Each label lists Tone’s input and the quantity
Color Follows Contrast preserves, in that order. H–K uses √(J_A² + 66 C). Warp Density preserves
that brightness in every design.</p>
<p>Prefer transition editing, then anchor shaping, within 1% of the best normalized loss and
with no grade over 5% worse than the original matrix with H–K Tone and Follow.
Otherwise keep the original matrix with the best driver pair passing the per-grade limit.</p>
<details><summary>Quality limits for all designs</summary>{quality_table}</details></section>
<section class="hue-sweep curves"><h2>Explore the hue circle</h2>
<p><label>Control <select></select></label> <label>Plot <select></select></label></p>
<p class="hint" aria-live="polite"></p>
<p><label>Amount <input type="range" min="0"><output></output></label>
<button type="button">Zero</button> <label>Input hue <input type="range" min="0" max="360"></label></p>
<p class="note">Each move starts at reset on the 270° anchor or its 300° midpoint. These are sampled
settings admitted by the Warp checks. The input has J_A = 50 and C = 35. Green shows the selected
setting and the dashed line shows reset. Move the input hue to read the values along the curve.</p>
<svg viewBox="0 0 884 250" role="img" aria-label="Warp response over all input hues"></svg>
<p class="readout" aria-live="polite"></p><p class="range note"></p>
<p class="note">Destination hue is unwrapped. A derivative below one gathers nearby hues.
Above one it separates them. Density gain is measured before brightness restoration.
J_A and brightness include the full Warp move. Derivatives are sampled at 1° intervals.</p>
<script type="application/json">{data}</script></section>
<section><h2>Switching Tone and Follow</h2>
<p>Frozen keeps the starting design’s training winner and changes only the indicated behavior.
Refit uses the new design’s own winner. Both columns compare holdout loss to the same starting fit.</p>
{changes_table}
<p class="note">Joint change minus the sum of the two isolated changes, in percentage points of each
geometry’s H–K / H–K loss after refitting. {interactions}.</p></section>
<section><h2>Overlap and search sensitivity</h2>
<p>The first two columns show the median fraction of a secondary move’s squared effect that the 18
primary Exposure, Density and Hue controls can reproduce locally. The projection uses weighted holdout
UCS coordinates. Smaller fractions indicate a more distinct adjustment.</p>
{diagnostics}
<p class="note">Boundary hits count winning controls at a unit limit. At cap counts starts reaching
1,500 iterations. Each omission reselects both sets of winners on training with one fewer start.</p></section>"""


def _choices(report):
    if report["study"] == "warp-tone":
        return _warp_choices(report)
    if report["study"] != "density":
        return ""
    designs = report["designs"]
    selection = report["selection"]
    table = []
    for label, field in (("Lowest loss", "best"), ("Best below 58 XYZ controls", "best_smaller"),
                         ("Fewest controls within 5% of best", "simplest_within_5pct")):
        key = report["finalists"][field]
        row = next(r for r in report["ranking"] if r["design"] == key)
        flags = ", ".join(_target(report["targets"][n]) for n in row["regressions"])
        table.append([label, _title(designs[key]), row["controls"]["xyz"],
                      _delta(row["mean_change_pct"]["holdout"]), flags or "—"])
    summary = _table(["Selection", "Design", "XYZ controls", "Holdout Δ", "Over 5% worse"], table)
    sensitivity = _table(["Design", "All starts", "Omit 0", "Omit 1", "Omit 2"], [
        [_title(designs[row["design"]]), _delta(row["mean_change_pct"]["holdout"]),
         *map(_delta, row["omit_start_pct"])] for row in report["ranking"]])
    parents = ""
    if selection:
        labels = " and ".join(f"<strong>{_title(designs[k])}</strong>" for k in selection["parents"])
        parents = (f"<p>Training selected {labels} for round two. {escape(selection['criterion'])} "
                   "The two unchanged fits appear once in the ranking.</p>")
    data = json.dumps(report["sweeps"], allow_nan=False)
    strips = _table(["Move", "Setting", "Range from low to high", "J_A", "C", "Brightness", "Hue",
                     "Preview clipped"], [])
    return f"""<section><h2>Quality and control count</h2>{summary}{parents}
<p class="note">The 5% band compares normalized losses. Flags compare each grade to its own baseline.</p>
<details><summary>How sensitive is the ranking to each start?</summary>
<p>Omit the same start from each fit and baseline, select again on training, then compare holdout loss.
The set of designs stays fixed.</p>{sensitivity}</details></section>
<section><h2>How much of one adjustment can the others reproduce?</h2>
<p>These percentages show how much of a small move’s squared effect on held-out colors can be
matched by combining other controls. High values suggest local overlap. Vertical uses the six individual
Exposure, Density or shared moves. Radial uses all six spreads or radial densities together.
The last column uses all available vertical and radial adjustments.</p>
{_overlap(report)}
<p class="note">Medians across grades and, for vertical, hue anchors. Each comparison uses photo-weighted
modCAM16 UCS after the full transform. Only designs with adjustable Slope appear.
The linear approximation ignores slider limits. Zero effects have no score.</p></section>
<section class="sweeps"><h2>Compare individual moves</h2>
<label>Input <select></select></label><label>Move <input type="range" min="-8" max="8" value="5"></label>
<button type="button">Zero</button>
<p class="note">The outline marks the setting in each row. Move left to lower signed settings,
or right to raise all settings. One-sided controls stay at zero on the left.
All six anchors move equally. Linked moves both Warp axes together. Compression uses a 0.65 knee.
Follow uses a fixed Tone curve with the input midtones value reduced by 40%.</p>
{strips}<p class="note">Numbers use the open grading chart. Brightness is √(J_A² + 66 C).
Only the sRGB preview clips. These samples omit Output and the display transform.</p>
<script type="application/json">{data}</script></section>"""


def _factors(report):
    rows = []
    for label, comparison in report["factors"].items():
        fit = comparison["summary"]["fit"]
        val = comparison["summary"]["holdout"]
        rows.append([label, _delta(fit["mean_winner_pct"]), _delta(val["mean_winner_pct"]),
                     _delta(val["median_winner_pct"]), f"{val['wins']} / {val['total']}",
                     _delta(val["median_start_pct"]), f"{val['start_wins']} / {val['start_total']}"])
    return _table(["Single change", "Mean fit Δ", "Mean holdout Δ", "Median holdout Δ",
                   "Holdout wins", "Median paired start Δ", "Start wins"], rows)


def _contributions(report, part):
    data = report["contributions"][part]
    base = data[report["baseline"]]
    rows = []
    for entry in report["ranking"]:
        key = entry["design"]
        cells = [_title(report["designs"][key])]
        for name, reference in base.items():
            value = data[key][name]
            style = "good" if value < reference else "bad" if value > reference else ""
            cells.append(f'<span class="{style}">{value:.1f}</span>')
        rows.append(cells)
    return _table(["Design", "J′", "C′", "Hue", *map(escape, scores.FOCUS)], rows)


def _stock_errors(report):
    stocks = report["stock_holdout"]
    if len(stocks) < 2:
        return ""
    headers = ["Source group"]
    for stock in stocks:
        headers.extend([escape(stock) + " share", "Mean ΔE", "Mean ΔJ′", "Mean ΔC′"])
    options, tables = [], []
    for entry in report["ranking"]:
        key = entry["design"]
        options.append(f'<option value="{key}">{_title(report["designs"][key])}</option>')
        rows = []
        for label in next(iter(stocks.values()))[key]:
            row = [escape(label)]
            for designs in stocks.values():
                stats = designs[key][label]
                base = designs[report["baseline"]][label]["mean_delta_e"]
                mean = stats["mean_delta_e"]
                style = "good" if mean < base else "bad" if mean > base else ""
                row.extend([f"{stats['loss_share']:.1%}", f'<span class="{style}">{mean:.3f}</span>',
                            f"{stats['mean_dj']:+.3f}", f"{stats['mean_dc']:+.3f}"])
            rows.append(row)
        hidden = " hidden" if tables else ""
        tables.append(f'<div data-design="{key}"{hidden}>{_table(headers, rows)}</div>')
    return f"""<section class="stocks"><h2>Holdout errors by film stock</h2>
<p><label>Design <select>{''.join(options)}</select></label></p>
<p class="note">Each stock averages its grades equally. Share is the fraction of each grade’s
remaining squared error in that source group. Groups overlap. Green means lower mean ΔE than
the baseline, red means higher. Positive ΔJ′ means too light and positive ΔC′ means too colorful.</p>
{''.join(tables)}</section>"""


def _coverage(report):
    rows = []
    for part, data in report["coverage"].items():
        rows.append([part.title(), data["supported_pixels"], f"{data['effective_samples']:,.1f}",
                     f"{report['weights']['mean_nearest_delta_e'][part]:.3f}",
                     f"{data['max_weight']:.2%}", f"{data['top_five_mass']:.2%}"])
    overall = _table(["Split", "Supported", "Effective samples", "Nearest ΔE", "Max weight", "Top five"], rows)
    fit, hold = (report["coverage"][p]["groups"] for p in scores.PARTS)
    bins = _table(["Source group", "Fit colors", "Weighted", "Mass", "Holdout colors", "Weighted", "Mass"],
                  [[escape(k), v["pixels"], v["supported"], f"{v['mass']:.2%}",
                    hold[k]["pixels"], hold[k]["supported"], f"{hold[k]['mass']:.2%}"] for k, v in fit.items()])
    return overall + "<details><summary>Source bins in both splits</summary>" + bins + "</details>"


def _breakdown(stats):
    rows = []
    for name, data in [("Overall", stats), *stats["groups"].items()]:
        if data is None:
            continue
        fractions = data["loss_fractions"]
        hue = data["hue_error"]
        rows.append([escape(name), f"{data.get('loss_share', 1.):.2%}", f"{data['mean_delta_e']:.3f}",
                     f"{data['p95_delta_e']:.3f}", f"{data['mean_dj']:+.3f}", f"{data['mean_dc']:+.3f}",
                     f"{hue['mean_deg']:+.2f}°" if hue else "—", f"{hue['mean_abs_deg']:.2f}°" if hue else "—",
                     *[f"{fractions[k]:.1%}" for k in ("lightness", "chroma", "hue")]])
    return _table(["Source group", "Loss share", "Mean ΔE", "P95", "Mean ΔJ′", "Mean ΔC′",
                   "Mean Δh", "Mean |Δh|", "J′ share", "C′ share", "Hue share"], rows)


def _control_name(name, design):
    if design.get("response") in ("independent", "minimal"):
        name = name.replace("warp_radial_spread_", "warp_radial_density_")
    if design.get("response") in ("density", "blend"):
        label = "density" if design["response"] == "density" else "shared"
        name = name.replace("warp_exposure_stops_", f"warp_{label}_stops_")
    return escape(name)


def _details(name, key, title, entry, design):
    best = entry["winner"]
    folder = f"{name}/{key}"
    rows = [[r["start"], r["iterations"], escape(r["termination"]), f"{r['fit']['loss']:.4f}",
             f"{r['holdout']['loss']:.4f}", f"{r['holdout']['mean_delta_e']:.3f}",
             f"{r['holdout']['p95_delta_e']:.3f}"] for r in entry["starts"]]
    starts = _table(["Start", "Iterations", "Stop", "Fit loss", "Holdout loss", "Mean ΔE", "P95"], rows)
    settings = _table(["Control", "Native value", "Unit boundary"], [
        [_control_name(k, design), f"{best['settings'][k]:.7g}",
         next((side for side, names in (best["bounds"] or {}).items() if k in names), "")]
        for k in entry["active"]])
    hue = best.get("print_hue_shift")
    shift = (f"<p>Print alone rotates hue by {hue['mean_deg']:+.2f}° on average "
             f"({hue['mean_abs_deg']:.2f}° mean absolute change) before Output.</p>" if hue else "")
    return f"""<details id="{name}-{key}"><summary>{title}</summary>
<p class="files"><a href="{folder}/fitted.exr">Fitted EXR</a>
<a href="{folder}/residuals.npy">Residuals</a></p>
<h3>Holdout errors</h3>{shift}{_breakdown(best['holdout'])}
<details><summary>Fit errors</summary>{_breakdown(best['fit'])}</details>
<details><summary>Winning settings</summary>{settings}</details>
<details><summary>All starts</summary>{starts}</details></details>"""


def _ramp(report, target):
    ramp = target["holdout_ramp_ucs"]
    if ramp is None:
        return ""
    options = "".join(f'<option value="{key}">{_title(report["designs"][key])}</option>'
                      for entry in report["ranking"] if (key := entry["design"]) != report["baseline"])
    return f"""<div class="ramp" data-base="{report['baseline']}">
<h3>Held-out D65 ramp</h3>
<label>Compare <select>{options}</select></label>
<label>Show <select><option value="j">Lightness J′</option><option value="c">Chroma C′</option>
<option value="error">ΔE from target</option></select></label>
<div class="legend" aria-live="polite"><span style="color:#172d38"></span>
<span style="color:#ae4824"></span><span style="color:#006653"></span></div>
<svg viewBox="0 0 884 240" role="img" aria-label="Target and fitted values on the neutral ramp"></svg>
<p class="note">The horizontal axis shows stops relative to Y = 1. The isolated point is exact black.
The curves include every held-out gray at its actual value, regardless of photo weight.</p>
<script type="application/json">{json.dumps(ramp, allow_nan=False)}</script></div>"""


def _results(report, name, target):
    rows, details = [], []
    for row in report["ranking"]:
        key = row["design"]
        title = _title(report["designs"][key])
        entry = target["designs"][key]
        best = entry["winner"]
        start = best["start"] if best["start"] is not None else "Reset"
        hold = best["holdout"]
        dark = hold["groups"]["0 < Y < 0.01"]
        rows.append([f'<a href="#{name}-{key}">{title}</a>', start,
                     f"{best['fit']['loss']:.3f}", f"{hold['loss']:.3f}",
                     _delta(row["changes_pct"][name]["holdout"]), f"{hold['mean_delta_e']:.3f}",
                     f"{hold['p95_delta_e']:.3f}", f"{dark['mean_delta_e']:.3f}" if dark else "—",
                     f"{hold['mean_dj']:+.3f}", f"{hold['mean_dc']:+.3f}"])
        details.append(_details(name, key, title, entry, report["designs"][key]))
    table = _table(["Design", "Start", "Fit loss", "Holdout loss", "Holdout Δ", "Mean ΔE", "P95",
                    "Dark mean ΔE", "Mean ΔJ′", "Mean ΔC′"], rows)
    return f"""<section id="{name}"><h2>{_target(target)}</h2>
<p class="note">{escape(target['name'])} · All error columns after fit loss use held-out colors.</p>
{table}{_ramp(report, target)}{''.join(details)}<p><a href="#top">Back to comparison</a></p></section>"""


def page(report, *, extra=""):
    shadow = report["dataset"] == "shadow"
    compact = report["study"] == "compact"
    title = "Black Level and Warp Exposure" if compact else "Shadow lightness and chroma"
    design_note = (
        "All designs omit tonal chroma. Separate uses Black Level and Black Compression. "
        "Lift only removes Black Compression. Extended raises the Black Level ceiling. "
        "Merged also lowers the slope near black. Warp J only leaves the opponent radius unchanged "
        "by exposure. Lift Chroma scales the opponent pair in proportion to the actual lift."
        if compact else
        "Tonal includes Shadow Chroma, Highlight Chroma, Tone Crossover and Width. "
        "Retention adjusts the final slope of chroma compression. All designs keep Saturation Contrast and Pivot."
    )
    if report["study"] == "density":
        title = "Warp Density and chroma compression"
        design_note = (
            "All designs keep Merged Black Level, Saturation Contrast and Pivot. Density increases "
            "colorfulness at fixed modeled brightness when pulled down. Shared response blends it with "
            "Exposure. Radial Density preserves brightness through Warp’s hue map. The minimal design "
            "removes the six vertical adjustments and Neutral Protection. Flat fixes Compression Slope "
            "at zero. Preserve brightness also restores brightness after compression. Linked shares "
            "spread and hue between both axes. Follow couples color to local Tone contrast. "
            "Print replaces the shoulder with a signed AP1 channel response."
        )
    if report["study"] == "warp-tone":
        title = "Warp controls and Tone lightness"
        design_note = (
            "Matrix uses the original perpendicular controls. Anchor shaping uses Hue Separation "
            "and Density Balance to adjust the neighborhood of each anchor. Transition editing "
            "places a Hue and Density adjustment halfway between consecutive anchors. "
            "All designs keep adjustable Compression Slope and Merged Black Level."
        )
    baseline = _title(report["designs"][report["baseline"]])
    if report["study"] == "tone-toning":
        title = "Tone shaping and Toning"
        design_note = (
            "All designs keep midpoint Warp and H–K in Tone and Color Follows Contrast. "
            "The full ranking includes the rich probes and any designs excluded by the fold screen."
        )
    if report["study"] == "landmarks":
        title = "Tone landmarks and Shadow Contrast"
        design_note = (
            "Counts exclude the temporary Shadow Slope Transition. The 60 reference fixes it. "
            "Every other design fits it independently per grade. Only practical candidates passing "
            "the per-grade and Toning checks can be recommended."
        )
    if report["study"] == "three-anchor":
        title = "Two or three anchors below white"
        design_note = (
            "The temporary Shadow Slope Transition stays free in all fits and is excluded from the slider count. "
            "All comparisons use the same eight starts per grade."
        )
    if report["study"] == "anchor-protection":
        title = "Tone, Toning and Warp Neutral Protection"
        design_note = (
            "Free references fit one additional Shadow Slope Transition per grade in [1, 100]. "
            "Counts exclude that temporary control. The variable exponent is a diagnostic. "
            "The recommendation uses a single common transition and a fixed curve."
        )
    if report["study"] == "anchor-refinement":
        title = "Tone and Toning anchor refinement"
        design_note = (
            "Every fit uses rational Warp Neutral Protection with exponent 2. The reference fixes the "
            "original anchors and a transition of 60 J_A. Refined layouts use the nearest ordered "
            "half stops from the continuous training search at each fixed transition."
        )
    if report["study"] == "anchor-slope":
        title = "Shadow Slope Transition"
        design_note = (
            "Each fitted law combines its shape and rounded join. All five anchors and the rational "
            "Warp curve are fixed. The comparison below changes the law as a whole against the 65 J_A reference."
        )
    if report["study"] == "appearance-follow":
        title = "Appearance and Color Follows Contrast"
        design_note = (
            "The first name gives the Appearance response. The second describes Color Follows Contrast. "
            "The five anchors, rational Warp protection and 65 J_A shadow transition stay fixed. "
            "Split Follow fits two independent amounts for diagnosis only."
        )
    if report["study"] == "hue-anchor":
        title = "Warp hue anchor placement"
        design_note = (
            "All layouts use six named anchors and halfway transitions, Squared Follow "
            "and a Compression Strength maximum of 8. Each layout stays fixed across all eight grades."
        )
    starts = report["search"]["start_count"]
    heading = "Shadow chart" if shadow else "Original chart"
    note = ("The gray ramp includes exact black in holdout." if shadow else
            "Shadow coverage is sparse. Use the revised chart for shadow control decisions.")
    links = "".join(f'<a href="#{n}">{_target(t)}</a>' for n, t in report["targets"].items())
    winner = report["ranking"][0]
    if "holdout_excluding_black" in winner["mean_change_pct"]:
        note += " The extra column excludes that one point and scores the same winners again."
    best = _title(report["designs"][winner["design"]])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{heading} · {title}</title><style>{_STYLE}</style></head>
<body><main id="top"><header><div>Perceptual Grade · {heading} · {starts} starts per fit</div>
<h1>{title}</h1><p>The lowest average relative holdout loss came from
<strong>{best}</strong> ({winner['mean_change_pct']['holdout']:+.1f}% vs {baseline}). {note}</p>
<nav>{links}<a href="report.json">Complete JSON</a></nav></header>
{extra}{_choices(report)}
<section><h2>Designs ranked by holdout loss</h2>
<p>Each target has equal influence on the average percentage change from its own baseline.
Lower is better. ◆ marks the best design for each control count. Highlighted increases exceed 5%.</p>
{_ranking(report)}
<p class="note">{design_note}</p></section>
<section><h2>Effect of changing one factor</h2>
<p>Hold the other factors fixed and compare training winners on unseen colors.
The last two columns compare matching starts individually. A win means lower holdout loss.</p>
{_factors(report)}</section>
<section><h2>Where the error comes from</h2>
<p>Each target’s baseline loss is 100. Lower numbers mean less error. The first three columns
sum to the design’s relative loss. The source groups overlap and show how much each group
contributes to that same total. Each grade counts equally.</p>
<h3>Holdout</h3>{_contributions(report, 'holdout')}
<details><summary>Fit</summary>{_contributions(report, 'fit')}</details></section>
{_stock_errors(report)}
<section><h2>Sampling and scoring</h2>{_coverage(report)}
<p class="note">Source luminance Y is relative to D65 white. S is the compressed saturation coordinate.
Dark samples have 0 &lt; Y &lt; 0.01. Near-neutrals have S &lt; 0.2 and saturated samples have S ≥ 0.8.
Hue sectors exclude near-neutrals. Groups overlap. Empty or zero-weight groups have no score.</p>
<p class="note">Loss is photo-weighted mean squared modCAM16 UCS ΔE. Winners minimize fit loss over {starts}
starts and reset. Signed differences are fit minus target. The J′, C′ and hue columns split each
group’s squared loss into lightness, radial chroma and the remaining opponent-plane error.
Angular differences follow the shortest rotation and require C′ ≥ 1 at both ends.</p>
<p class="note">The open XYZ fits disable gamut limiting. For every 2383 target, the model limits
to AP1 and applies ACES 2.0 Rec.709 BT.1886 to the candidate. Each start runs for up to {report['search']['max_iterations']:,}
iterations.</p></section>
{''.join(_results(report, n, v) for n, v in report['targets'].items())}
</main><script>{_SCRIPT}</script></body></html>"""
