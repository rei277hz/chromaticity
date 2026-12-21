"""Offline slope response, training optima, rounded fits and numerical checks."""
import json

from . import control_toning_html as plots
from .control_html import _table, _target, _title
from .control_refinement_html import _starts
from .control_three_html import _spacing


def _placements(data):
    rows = []
    for p in data["placements"]:
        d = data["designs"][p["design"]]
        rows.append([p["shape"].title(), f'{d["slope_shape"]:g}', p["seed"], p["iterations"],
                     f'{100. * (p["ratio"] - 1.):+.4f}%', f'{p["continuous"]:.4f}', f'{p["rounded"]:g}',
                     p["matching_seeds"], d["square_roots"]])
    return _table(["Shape", "b", "Seed", "Steps", "Training loss", "Optimum J_A", "Rounded J_A",
                   "Seeds at same tick", "Square roots"], rows)


def _ranking(data):
    rows = []
    for r in data["ranking"]:
        key = r["design"]
        failed = set(r["folds"] + r["warp_failures"] + r["inverse_failures"])
        status = "Within 1%" if r["in_band"] else "Eligible"
        if failed:
            status = "Failed · " + ", ".join(_target(data["targets"][g]) for g in sorted(failed))
        elif key == data["recommended"]:
            status = "Recommended"
        winners = [t["designs"][key]["winner"] for t in data["targets"].values()]
        errors = [w["inverse_screen"]["max_error"] for w in winners]
        rows.append([_title(data["designs"][key]), f'{r["mean_delta_e"]:.5f}',
                     f'{r["mean_change_pct"]["fit"]:+.3f}%', f'{r["mean_change_pct"]["holdout"]:+.3f}%',
                     f'{max(g["holdout"] for g in r["changes_pct"].values()):+.3f}%',
                     r["winner_termination"].get("iteration limit", 0),
                     f'{max(errors):.2e}' if None not in errors else "Failed", status])
    return _table(["Design", "Mean ΔE", "Fit loss", "Holdout loss", "Worst grade", "Winners at cap",
                   "Max round trip", "Status"], rows)


def _grades(data, row):
    key = row["design"]
    rows = []
    for name, target in data["targets"].items():
        w = target["designs"][key]["winner"]
        stats = w["holdout"]
        rows.append([f'<a href="#{name}-{key}">{_target(target)}</a>', f'{stats["mean_delta_e"]:.4f}',
                     f'{stats["p95_delta_e"]:.4f}', f'{row["changes_pct"][name]["holdout"]:+.3f}%',
                     f'{row["start_comparison"]["grades"][name]["holdout"]:+.3f}%',
                     f'{w["settings"]["compression_slope"]:+.4f}', "Reset" if w["start"] is None else w["start"],
                     w["termination"]])
    heading = _title(data["designs"][key])
    table = _table(["Grade", "Mean ΔE", "P95 ΔE", "Loss vs reference", "Loss vs 32 starts", "Compression Slope",
                    "Start", "Stop"], rows)
    opened = " open" if key == data["recommended"] else ""
    return f"<details{opened}><summary>{heading}</summary>{table}</details>"


def _plot(data):
    curves = [dict(label=p["shape"].title(), b=data["designs"][p["design"]]["slope_shape"],
                   continuous=p["continuous"], rounded=p["rounded"]) for p in data["placements"]]
    return f"""
<div class="curves" id="slope-response">
<h3>How much of Compression Slope reaches the shadows?</h3>
<p>Follow the fraction of slope applied to |J_A| as chroma changes. The fraction reaches 100% at
the join A. Relative position lets you compare shapes at the same fraction of their own joins.</p>
<label>Compare <select id="slope-axis">
<option value="rounded">Rounded refits</option><option value="continuous">Continuous training optima</option>
<option value="relative">Relative position</option></select></label>
<label>Sample <input type="range" min="0" max="240" value="65" id="slope-point">
<output id="slope-position"></output></label>
<svg viewBox="0 0 900 260" role="img" aria-label="Fraction of the local slope by lightness"></svg>
<p class="readout" aria-live="polite"></p>
<script type="application/json">{json.dumps(curves, allow_nan=False)}</script></div>""" + _SCRIPT


_SCRIPT = """
<script>
(() => {
  const root = document.getElementById('slope-response');
  const curves = JSON.parse(root.querySelector('script').textContent);
  const axis = root.querySelector('select');
  const cursor = root.querySelector('input');
  const colors = ['#006653','#9f341c','#3d4dad'];
  function draw() {
    const relative = axis.value === 'relative';
    const pos = i => i / (relative ? 200 : 2);
    const label = i => relative ? +pos(i).toFixed(3)+' A' : pos(i)+' J_A';
    const x = i => 66 + i * 3.3;
    const y = v => 220 - v * 200;
    const index = +cursor.value;
    let svg = '';
    for (let i=0; i<=240; i+=40) {
      svg += '<path stroke="#d8e1de" d="M'+x(i)+' 20V220"/><text text-anchor="middle" x="'+x(i)+'" y="242">'+label(i)+'</text>';
    }
    for (let i=0; i<=4; i++) {
      svg += '<path stroke="#d8e1de" d="M66 '+y(i/4)+'H858"/><text text-anchor="end" x="58" y="'+(y(i/4)+4)+'">'+25*i+'%</text>';
    }
    svg += '<path stroke="#17333b" d="M'+x(index)+' 20V220"/>';
    const readout = curves.map((curve,k) => {
      const a = relative ? 1 : curve[axis.value];
      function weight(i) {
        const t = pos(i)/a;
        return t >= 1 ? 1 : t*t/(curve.b+(1-curve.b)*t*t);
      }
      const points = Array.from({length:241}, (_,i) => x(i)+','+y(weight(i))).join(' ');
      svg += '<polyline points="'+points+'" fill="none" stroke-width="2.5" stroke="'+colors[k]+'"/>';
      svg += '<circle cx="'+x(index)+'" cy="'+y(weight(index))+'" r="4" fill="'+colors[k]+'"/>';
      const join = relative ? '' : ' at A = '+(+a.toFixed(2));
      return '<strong style="color:'+colors[k]+'">'+curve.label+join+' · '+(100*weight(index)).toFixed(1)+'%</strong>';
    });
    root.querySelector('svg').innerHTML = svg;
    root.querySelector('output').value = label(index);
    root.querySelector('.readout').innerHTML = readout.join(' &nbsp; / &nbsp; ');
  }
  cursor.oninput = draw;
  axis.onchange = () => { cursor.value = axis.value === 'relative' ? 100 : 65; draw(); };
  draw();
})();
</script>"""


def explore(data):
    title = lambda key: _title(data["designs"][data[key]])
    search = data["search"]
    grades = "".join(_grades(data, r) for r in data["ranking"])
    stops = " · ".join(f"{count} {reason}" for reason, count in search["winner_termination"].items())
    return f"""<section id="slope"><h2>Recommended law</h2>
<p><strong>{title("recommended")}</strong>. The best eligible score came from {title("best_eligible")}.
The current reciprocal shape takes precedence when its best transition is within 1% of the lowest
eligible normalized loss. Each grade has equal weight relative to its own 65 J_A reference loss.</p>
{_ranking(data)}
<p class="note">Eligibility requires the Warp certificate, the Toning screen and shoulder round trips
on every chart row plus synthetic signed samples. Round-trip error divides each absolute component error
by one plus its original magnitude. The limit is 10⁻⁸. These checks cover the sampled colors.</p>
{_plot(data)}
<h3>Continuous training and rounding</h3>
<p>One log coordinate spans 1 to 100 J_A. Each shape gets {search["placement_seeds"]} starts and up to
{search["placement_steps"]} iterations. Linear and Warp stay at their reference training winners.
All downstream controls fit independently per grade. The best shared join rounds once to the nearest
5 J_A from 5 to 100. Identical laws share a refit.</p>
{_placements(data)}
<p class="note">Square roots count only the two axis solves in either direction. All three shapes use
one to find the knee. Gentle and Strong use a second to recover |J_A| after the chroma change.
Current uses a reciprocal. These counts describe arithmetic cost, with no timing estimate.</p>
<h3>Holdout results by grade</h3>{grades}
<details><summary>Source nits and mapped positions</summary>{_spacing(data)}</details>
<p>Tone destinations are −9 and −2.5 EV from 203 nits, with Shadow Contrast at the lower destination.
Toning follows Black Level at −6.5, −3.5 and −2 EV below white. Warp uses rational Neutral Protection
with exponent 2. Every full fit reopens all grading stages.</p>
<h3>32 versus 64 starts</h3>
<p>Scaled L-BFGS · {search["max_iterations"]} steps maximum · {sum(search["termination"].values()):,} full starts.
The first 32 include 16 local and 16 wide starts. The additional 32 are local. Each subset competes with
exact reset on training. The last two columns omit each matching start in turn from both fits.</p>
{_starts(data)}<p>Winner stops · {stops}</p></section>""" + plots.plots(data)
