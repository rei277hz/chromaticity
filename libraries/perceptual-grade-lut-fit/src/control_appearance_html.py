"""Offline comparison of the fitted saturation curves and response to local tone contrast."""
import json

import numpy as np

from .control_html import _table, _target, _title


APPEARANCE = {
    "current": "Current", "extended-contrast": "Contrast to 8", "extended-strength": "Strength to 8",
    "smooth": "Smooth contrast", "muted-vivid": "Muted and vivid", "algebraic": "Algebraic shoulder",
    "scaled": "Scaled shoulder", "shared": "Shared pivot and knee", "gain-knee": "Gain with knee",
    "gain": "Gain from zero",
}
FOLLOW = {"current": "Current", "extended": "±2", "stronger": "Squared contrast",
          "rational": "Rational", "split": "Split diagnostic"}


def label(d):
    return f"{APPEARANCE[d.appearance]} · {FOLLOW[d.follow]} Follow"


def _ranking(data):
    rows = []
    for row in data["ranking"]:
        k = row["design"]
        design = data["designs"][k]
        if k == data["recommended"]:
            status = "Recommended"
        elif not row["practical"]:
            status = "Diagnostic"
        elif row["folds"] or row["warp_failures"] or row["inverse_failures"]:
            status = "Screen failed"
        elif row["regressions"]:
            status = "Grade over +5%"
        else:
            status = "Within 1%" if row["in_band"] else "Eligible"
        sensitivity = row["omit_start_pct"]
        rows.append([_title(design), f"{design['appearance_count']} + {design['follow_count']}",
                     f"{row['mean_change_pct']['holdout']:+.3f}%", f"{row['mean_delta_e']:.5f}",
                     f"{row['mean_p95_delta_e']:.4f}", f"{max(v['holdout'] for v in row['changes_pct'].values()):+.3f}%",
                     f"{min(sensitivity):+.2f}% to {max(sensitivity):+.2f}%", status])
    return _table(["Design", "Sliders", "Loss Δ", "Mean ΔE", "Mean P95 ΔE", "Worst grade", "Omit one start",
                   "Selection"], rows)


def _checks(data):
    rows, sliders = [], []
    for row in data["ranking"]:
        name = _title(data["designs"][row["design"]])
        errors = row["max_inverse_error"]
        stops = row["termination"]
        failed = set(row["folds"] + row["warp_failures"] + row["inverse_failures"])
        rows.append([name, stops.get("iteration limit", 0), row["winner_termination"].get("iteration limit", 0),
                     *(f"{e:.2e}" if e is not None else "—" for e in errors.values()),
                     ", ".join(_target(data["targets"][g]) for g in sorted(failed)) or "Pass"])
        for control, values in row["overlap"].items():
            sliders.append([name, control, row["bound_hits"].get(control, 0),
                            *(f"{values[group]:.1%}" if values[group] is not None else "—"
                              for group in ("appearance", "follow", "joint"))])
    checks = _table(["Design", "Starts at cap", "Winners at cap", "Appearance error", "Follow error",
                     "Failed grades"], rows)
    overlap = _table(["Design", "Control", "Grades at bound", "Appearance", "Follow", "Both"], sliders)
    return f"""<details><summary>Termination and inverse checks</summary>
<p>Each winning grade must pass Warp and Toning checks and recover both stages on all chart rows plus
171 signed probes. Errors are the maximum absolute component error divided by one plus the input magnitude.
The tolerance is 10⁻⁸. Follow uses the same local contrast in both directions.</p>{checks}</details>
<details><summary>Slider overlap and bounds</summary>
<p>Each percentage is the median share of a small slider edit’s weighted holdout displacement that the other
controls can reproduce locally. The edited slider is always excluded. A dash means there is no alternative
slider or no measurable edit. The bound count includes either end of the fitted slider range.</p>{overlap}</details>"""


def _plot(data):
    options = []
    for row in data["ranking"]:
        key = row["design"]
        selected = " selected" if key == data["recommended"] else ""
        options.append(f'<option value="{key}"{selected}>{_title(data["designs"][key])}</option>')
    grades, curves = [], {}
    for name, target in data["targets"].items():
        grades.append(f'<option value="{name}">{_target(target)}</option>')
        curves[name] = {}
        for key, entry in target["designs"].items():
            w = entry["winner"]
            curve = {k: np.round(v, 7).tolist() for k, v in w["responses"].items()}
            curve["loss"] = w["holdout"]["loss"]
            curve["amount"] = {k: w["settings"][k] for k in w["overlap"]}
            curves[name][key] = curve
    heights = data["samples"]["heights"]
    levels = "".join(f'<option value="{i}"{" selected" if j == 65. else ""}>{j:g}</option>'
                     for i, j in enumerate(heights))
    payload = json.dumps(dict(curves=curves, baseline=data["baseline"], **data["samples"]),
                         allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return f"""
<div class="curves" id="response">
<h3>Fitted responses</h3>
<p>Compare the winning settings for one grade. The green line shows your selection, the dashed orange
line shows the current fit and the thin gray line shows an unchanged input.</p>
<p><label>Design <select id="response-design">{''.join(options)}</select></label>
<label>Grade <select id="response-grade">{''.join(grades)}</select></label></p>
<p><label>Response <select id="response-kind">
<option value="compressed">Final chroma</option><option value="radial">Chroma before compression</option>
<option value="shift">Change in J_A</option><option value="follow_gain">Follow saturation gain</option>
</select></label> <label>Input J_A <select id="response-height">{levels}</select></label>
<label>Sample <input id="response-point" type="range" min="0" max="160" value="40"><output></output></label></p>
<svg viewBox="0 0 820 250" role="img" aria-label="Fitted response compared with the current fit"></svg>
<p class="readout" aria-live="polite"></p><p class="note" id="response-values"></p>
<p><a id="response-link">Open this grade’s winner and files</a></p>
<script type="application/json">{payload}</script></div>""" + _SCRIPT


_SCRIPT = """
<script>
(() => {
  const root = document.getElementById('response');
  const data = JSON.parse(root.querySelector('script').textContent);
  const [design,grade,kind,height] = root.querySelectorAll('select');
  const cursor = root.querySelector('input');
  const svg = root.querySelector('svg');
  function draw() {
    const metric = kind.value;
    const follow = metric === 'follow_gain';
    const rows = data.curves[grade.value];
    const selected = rows[design.value];
    height.disabled = follow;
    const curve = row => follow ? row[metric] : row[metric][+height.value];
    const input = follow ? data.contrast_stops : data.radii;
    const identity = input.map(c => follow ? 1 : metric === 'shift' ? 0 : c);
    const values = [identity, curve(rows[data.baseline]), curve(selected)];
    const low = Math.min(0,...values.flat());
    const high = Math.max(...values.flat(), low + 1);
    const x = i => 64 + 726*i/(input.length-1);
    const y = v => 212 - 190*(v-low)/(high-low);
    const index = +cursor.value;
    const format = i => follow ? +(2**input[i]).toFixed(4)+'×' : 'C '+input[i];
    let marks = '';
    for (let i=0; i<input.length; i+=20) {
      marks += '<path stroke="#d8e1de" d="M'+x(i)+' 22V212"/><text text-anchor="middle" x="'+x(i)+'" y="236">'+format(i)+'</text>';
    }
    for (let i=0; i<=4; i++) {
      const v = low + (high-low)*i/4;
      marks += '<path stroke="#d8e1de" d="M64 '+y(v)+'H790"/><text text-anchor="end" x="58" y="'+(y(v)+4)+'">'+(+v.toFixed(3))+'</text>';
    }
    marks += '<path stroke="#17333b" d="M'+x(index)+' 22V212"/>';
    values.forEach((series,k) => {
      const points = series.map((v,i) => x(i)+','+y(v)).join(' ');
      const color = ['#8fa3ab','#9f341c','#006653'][k];
      marks += '<polyline points="'+points+'" fill="none" stroke="'+color+'" stroke-width="'+[1.5,3,2][k]+'" stroke-dasharray="'+(k===1?'7 5':'none')+'"/>';
      if (k) marks += '<circle cx="'+x(index)+'" cy="'+y(series[index])+'" r="'+(6-k)+'" fill="'+color+'"/>';
    });
    svg.innerHTML = marks;
    root.querySelector('output').value = format(index);
    const axis = follow ? 'Local Tone contrast ' : 'Input J_A '+data.heights[+height.value]+' · ';
    root.querySelector('.readout').textContent = axis+format(index)+' · Selected '+values[2][index].toFixed(4)+
      ' · Current '+values[1][index].toFixed(4)+' · Holdout loss '+selected.loss.toFixed(4);
    const sliders = Object.entries(selected.amount).map(([k,v]) => k.replaceAll('_',' ')+' '+v.toFixed(4));
    if ('chroma_compression_strength_squared' in selected.amount) sliders.push('q '+selected.strength.toFixed(4));
    document.getElementById('response-values').textContent = sliders.join(' · ');
    document.getElementById('response-link').href = '#'+grade.value+'-'+design.value;
  }
  kind.onchange = () => { cursor.value = kind.value === 'follow_gain' ? 80 : 40; draw(); };
  for (const choice of [design, grade, height]) choice.onchange = draw;
  cursor.oninput = draw;
  draw();
})();
</script>"""


def explore(data):
    def title(k):
        return _title(data["designs"][data[k]])

    summary = data["search"]
    stops = ", ".join(f"{v} {k}" for k, v in sorted(summary["termination"].items()))
    parents = data["selection"]["parents"]
    apps = ", ".join(APPEARANCE[data["designs"][k]["appearance"]] for k in parents["appearance"])
    follows = " and ".join(FOLLOW[data["designs"][k]["follow"]] for k in parents["follow"])
    return f"""<section id="response-screen"><h2>Quick screen</h2>
<p>Recommended <strong>{title('recommended')}</strong>. The lowest eligible loss came from
<strong>{title('best_eligible')}</strong>. Prefer the fewest controls within 1% of that loss.
Exclude split Follow, failed screens and any grade more than 5% worse than current.</p>
<p>All fits use four local and four wide starts, with up to {summary['max_iterations']} scaled L-BFGS steps.
The training winners for five, four and three Appearance sliders were {apps}. Each was refitted with
{follows} Follow. All designs retain Compression Slope.</p>
{_plot(data)}
<h3>Loss and stability</h3>
<p class="note">Sliders count Appearance plus Follow. The last range drops each matched start in turn,
reselects both training winners and compares holdout loss. The shortlist stays fixed. Mean P95 averages
the individual grade percentiles. The stop counts across all starts are {stops}.</p>
{_ranking(data)}{_checks(data)}</section>"""
