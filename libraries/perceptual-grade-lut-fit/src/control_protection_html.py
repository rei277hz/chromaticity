"""Inspect Warp exposure, six common levels and the cost of fixing the shadow join."""
from . import control_toning_html as plots
from .control_html import _delta, _table, _target, _title
from .control_three_html import _series, _spacing


LABELS = {"current": "Current rational", "gentle": "Gentle rational", "steep": "Steep rational",
          "gaussian": "Gaussian", "smoothstep": "Smoothstep", "variable": "Variable exponent"}
COLORS = ("#17333b", "#006653", "#9f341c", "#3d4dad", "#9e3175", "#946312")


def label(d):
    transition = "free" if d.free else f"{d.transition:.3f}".rstrip("0").rstrip(".")
    return f"{LABELS[d.curve]} · {d.grid} · {transition}"


def _placement(data):
    rows = []
    for row in data["ranking"]:
        d = data["designs"][row["design"]]
        cost = row["cost_vs_free"]
        status = "Within 1%" if row["in_band"] else ""
        if row["folds"] or row["warp_failures"]:
            status = "Screen failed"
        elif cost is None:
            status = "Reference" if d["free"] else "Probe"
        elif cost["worst"] > 5.:
            status = "Above 5%"
        rows.append([_title(d), _series(d["tone_ev"][:2]), _series(d["toning_ev"][:3]),
                     _delta(row["mean_change_pct"]["holdout"]), _delta(cost["mean"]) if cost else "—",
                     f'{cost["worst"]:+.2f}%' if cost else "—", row["upper_hits"], status])
    return _table(["Curve · locations · join", "Tone EV", "Toning EV", "vs baseline",
                   "Fixing join", "Worst cost", "At 100", "Status"], rows)


def _grades(data, row):
    key = row["design"]
    rows = []
    for name, target in data["targets"].items():
        winner = target["designs"][key]["winner"]
        baseline = target["designs"][data["baseline"]]["winner"]
        free = target["designs"][row["cost_vs_free"]["reference"]]["winner"]
        rows.append([f'<a href="#{name}-{key}">{_target(target)}</a>',
                     f'{baseline["holdout"]["mean_delta_e"]:.3f}', f'{winner["holdout"]["mean_delta_e"]:.3f}',
                     f'{winner["holdout"]["p95_delta_e"]:.3f}', f'{row["changes_pct"][name]["holdout"]:+.2f}%',
                     f'{free["settings"]["shadow_slope_transition"]:.2f}', f'{row["cost_vs_free"]["grades"][name]:+.2f}%',
                     f'{row["protection"][name]["half"]:.3f}'])
    return _table(["Grade", "Baseline ΔE", "Mean ΔE", "P95 ΔE", "Loss vs baseline", "Free join",
                   "Loss vs free", "Neutral Protection"], rows)


def _starts(data):
    rows = []
    for row in data["ranking"]:
        d = data["designs"][row["design"]]
        r = row["start_comparison"]
        rows.append([_title(d), r["local"], r["wide"], r["reset"], _delta(r["fit"]), _delta(r["holdout"]),
                     r["improved"], row["termination"].get("iteration limit", 0),
                     row["termination"].get("no certified descent step accepted", 0),
                     _delta(min(row["omit_start_pct"])), _delta(max(row["omit_start_pct"]))])
    return _table(["Design", "Local", "Wide", "Reset", "Fit Δ", "Holdout Δ", "Improved",
                   "At cap", "Stalled", "Omit one · min", "Omit one · max"], rows)


def _profile(data):
    rows = []
    for curve, entry in data["selection"]["studies"].items():
        for candidate in entry["sweep"]:
            rows.append([LABELS[curve], f'{candidate["design"]["transition"]:g}',
                         _delta(100. * (candidate["ratio"] - 1.)),
                         _delta(100. * (max(candidate["grades"]) - 1.))])
    return _table(["Curve", "Transition", "Mean training Δ", "Worst training Δ"], rows)


def _comparison(data):
    rows, levels = [], []
    for r in data["ranking"]:
        d = data["designs"][r["design"]]
        if d["grid"] == "baseline" or r["design"] == data["recommended"]:
            rows.append([_title(d), f'{r["mean_delta_e"]:.3f}', _delta(r["mean_change_pct"]["holdout"]),
                         *[_delta(s["holdout"]) for s in r["stock_change_pct"].values()]])
        values = [p["exponent"] if p["exponent"] is not None else p["half"] for p in r["protection"].values()]
        levels.append([_title(d), *[f'{p["half"]:.3f}' for p in r["protection"].values()]])
        if d["curve"] == "variable":
            levels.append(["Probe exponent", *[f"{v:.3f}" for v in values]])
    return (_table(["Baseline locations and recommendation", "Mean ΔE", "Holdout Δ",
                    *data["ranking"][0]["stock_change_pct"]], rows)
            + "<details><summary>Neutral Protection settings by grade</summary>"
            + _table(["Design", *map(_target, data["targets"].values())], levels) + "</details>")


def _matched(data):
    rows = []
    for factor in data["factors"].values():
        pair = factor["pairs"][0]
        if pair["after"] != data["recommended"]:
            continue
        before = data["designs"][pair["before"]]
        result = factor["summary"]["holdout"]
        rows.append([_title(before), f'{result["mean_winner_pct"]:+.2f}%',
                     f'{result["wins"]} / {result["total"]}'])
    return _table(["Matched reference", "Holdout loss vs reference", "Grades improved"], rows)


def _plot():
    legend = " · ".join(f'<span style="color:{color}">{name}</span>'
                        for name, color in zip(LABELS.values(), COLORS, strict=True))
    return f"""<section class="curves" id="protection"><h2>Warp Exposure response</h2>
<p>At the half-influence setting every curve delivers 50% of the interpolated exposure in stops.
The horizontal axis uses raw incoming C / |J_A|. Hue and Density keep their full effect.</p>
<p><label>Neutral Protection <input type="range" id="half" min="0.05" max="1" step="0.005" value="0.25">
<output id="h-value"></output></label>
<label>Probe exponent <input type="range" id="power" min="1.25" max="6" step="0.05" value="2">
<output id="p-value"></output></label></p>
<p id="legend">{legend}</p>
<svg viewBox="0 0 900 274" role="img" aria-label="Warp exposure weight by saturation"></svg>
<label>Sample saturation <input type="range" id="saturation" min="0" max="2" step="0.005" value=".25"></label>
<button type="button" id="at-half">At half influence</button>
<p class="readout" id="weights" aria-live="polite"></p>
<script>{_SCRIPT}</script></section>"""


_SCRIPT = """
(() => {
  const root = document.getElementById('protection');
  const get = id => root.querySelector('#'+id);
  const colors = Array.from(get('legend').children);
  function draw() {
    const h = +get('half').value, p = +get('power').value, s = +get('saturation').value;
    get('h-value').value = h.toFixed(3);
    get('p-value').value = p.toFixed(2);
    function values(q) {
      const x = q/h, t = Math.max(0,Math.min(1,x-.5));
      const rational = n => x**n / (1+x**n);
      return [rational(2),rational(1.5),rational(4),1-2**(-x*x),t*t*(3-2*t),rational(p)];
    }
    const coord = x => 50+410*x;
    let svg = '';
    for (let i=0;i<=4;i++) {
      const y = 242-55*i, x = coord(i*.5);
      svg += '<path d="M50 '+y+'H870 M'+x+' 22V242" stroke="#d8e1de"/>'+
        '<text x="44" y="'+(y+4)+'" text-anchor="end">'+(i*25)+'%</text>'+
        '<text x="'+x+'" y="264" text-anchor="middle">'+(i*.5)+'</text>';
    }
    svg += '<path d="M'+coord(h)+' 22V242" stroke="#48616a" stroke-dasharray="4 4"/>'+
      '<path d="M'+coord(s)+' 22V242" stroke="#17333b"/>';
    const samples = Array.from({length:401},(_,i)=>values(i/200));
    colors.forEach((span,k)=>{
      const points = samples.map((v,i)=>coord(i/200)+','+(242-v[k]*220)).join(' ');
      svg += '<polyline fill="none" stroke="'+span.style.color+'" stroke-width="2.4" '+
        (k===5?'stroke-dasharray="5 5" ':'')+'points="'+points+'"/>';
    });
    root.querySelector('svg').innerHTML=svg;
    get('weights').textContent='S = '+s.toFixed(3)+' · '+values(s).map((v,i)=>
      colors[i].textContent+' '+(100*v).toFixed(1)+'%').join(' · ');
  }
  root.querySelectorAll('input').forEach(input=>input.oninput=draw);
  get('at-half').onclick=()=>{get('saturation').value=get('half').value;draw();};
  draw();
})();
"""


def explore(data):
    search = data["search"]
    stops = search["termination"]
    key = data["recommended"]
    d = data["designs"][key]
    row = next(r for r in data["ranking"] if r["design"] == key)
    cost = row["cost_vs_free"]
    decision = ("Every fixed choice exceeded 5% on some grade. The recommendation minimizes the worst increase."
                if data["used_minimax"] else
                "The recommendation favors rounded levels within 1% of the lowest eligible normalized loss.")
    return f"""<section><h2>Screening recommendation</h2>
<p>Scaled L-BFGS · {search['max_iterations']} steps maximum per start · {sum(stops.values()):,} full fits.
These settings are candidates for longer fits. At this budget the benchmark saw up to 2.78% higher
holdout loss on one grade, so small differences in rank deserve a second look.</p>
<p><strong>{_title(d)}</strong> · Mean ΔE {row['mean_delta_e']:.3f} · Holdout loss
{row['mean_change_pct']['holdout']:+.2f}% against the current rational curve with the join free.</p>
{_table(["Stage", "Neutral nits", "Stops from white", "J_A"], [
    ["Tone", _series(d["nominal_tone_nits"][:2]), _series(d["tone_ev"][:2]), _series(d["tone_j"][:2])],
    ["Toning", _series(d["level_nits"][:3]), _series(d["toning_ev"][:3]), _series(d["level_j"][:3])],
    ["Shadow Slope Transition", "—", "—", f'{d["transition"]:.4f}']])}
<p>Fixing the join changes average loss by {cost["mean"]:+.2f}%. The worst change is
{cost["worst"]:+.2f}% against the same curve and locations with the join free. {decision}</p>
<h3>What changed the result?</h3>
<p>Each reference differs from the recommendation in just one respect. A curve comparison
requires identical Tone and Toning locations and the same transition.</p>{_matched(data)}
<h3>Holdout results by grade</h3>{_grades(data, row)}
<p class="note">The free join column shows the transition fitted independently for each grade at the
recommended locations and curve. Select a grade to inspect its fit, residuals and settings.</p>
<h3>Compare curves at the baseline locations</h3>{_comparison(data)}
<details><summary>All locations and transition costs</summary>
<p>At 100 counts winning fits at the upper bound. EV values use 203-nit white.
The 5% limit applies per grade against the matching free fit.</p>{_placement(data)}</details>
<details><summary>Training sweep near the rounded solution</summary>
<p>Each step readjusts the controls downstream of Warp, with the rounded locations fixed.
Changes use each curve’s free baseline. Final candidates receive independent full refits.</p>{_profile(data)}</details>
<details><summary>Eight versus 32 starts</summary>
<p>Compare starts 0–3 and 16–19 with all 32. Improved counts grades with lower holdout loss.
At cap counts starts reaching {search['max_iterations']} steps. Stalled counts starts that stopped early without
finding a certified descent step. The last columns show the range against the baseline
when omitting one start and reselecting both fits on training.</p>{_starts(data)}</details>
<details><summary>Fitted source spacing for the recommended settings</summary>{_spacing(data)}</details>
</section>""" + _plot() + plots.plots(data)
