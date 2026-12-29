"""Report continuous B01 placement and frozen fits. Neither chart can change the selection here."""
import argparse
from html import escape
import json
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import a02_validation, alt_order_run as run, b01_replay, control_toning, f9_layout, f9_model
from . import f9_report, tone, warp_report
from .b01_replay import REFERENCE, FIXED, CONTINUOUS


_SPLITS = {"fit": "256 training", "holdout": "256 holdout", "validation": "512 validation"}
_TONE = ("input_shadows_nits", "input_midtones_nits", "input_highlights_nits",
         "tone_tangent_stops", "shadow_contrast", "color_follows_contrast", "merged_black_level")
_LEVELS = (0, 1, 7, 2, 3, 4, 8)


def landmarks(design):
    """Retain the native FP64 constants and give physical units for each neutral anchor."""
    levels = {}
    for i in (*_LEVELS, 5, 6, 10):
        name, value = f9_layout.NAMES[i], design.locations[i]
        levels[name] = dict(value=value)
        if i in _LEVELS:
            nits = float(control_toning.nits(value))
            levels[name].update(nits=nits, ev=float(np.log2(nits / 203.)))
    levels["black_level_cap"] = dict(value=f9_model.maximum(design))
    return levels


def input_ranges(design):
    """Single-control travel from neutral reset with the other two Tone inputs at rest."""
    result = {}
    reset = design.reset[9:12]
    for i, name in enumerate(tone.LANDMARK_NAMES):
        lo, hi = tone.LOWER[i], tone.UPPER[i]
        if i == 0:
            hi = min(hi, np.nextafter(reset[1], -np.inf))
        elif i == 1:
            lo = max(lo, np.nextafter(reset[0], np.inf))
        value = float(np.clip(reset[i], lo, hi))
        # Converting the physical floor to J and back can move it by a few ulps.
        lower, upper = (float(np.log2(v / value)) for v in (lo, hi))
        result[name] = dict(reset_nits=value, min_ev=0. if abs(lower) < 1.e-12 else lower,
                            max_ev=0. if abs(upper) < 1.e-12 else upper)
    return result


def toning_basis(design):
    """Weights on the five raw opponent pairs before eccentricity correction."""
    levels = np.array([0., *design.locations[2:5], 100., design.locations[8]])
    j = np.r_[np.linspace(levels[:-1], levels[1:], 64, endpoint=False, axis=1).ravel(), levels[-1]]
    t = np.clip((j[:, None] - levels[:-1]) / np.diff(levels), 0., 1.)
    t[:, 0] = t[:, 0]**2 * (3. - 2. * t[:, 0])
    weights = t - np.column_stack((t[:, 1:], np.zeros(len(j))))
    return dict(j=j.tolist(), weights=weights.T.tolist())


def _distribution(fits):
    keys = sorted({k for fit in fits for k in fit["settings"]})
    result = {}
    for key in keys:
        values = [fit["settings"][key] for fit in fits if key in fit["settings"]]
        minimum, q1, median, q3, maximum = np.percentile(values, [0, 25, 50, 75, 100])
        result[key] = dict(count=len(values), min=float(minimum), q1=float(q1), median=float(median),
                           q3=float(q3), max=float(maximum), positive=sum(x > 0. for x in values),
                           negative=sum(x < 0. for x in values), hits=sum(key in f["hits"] for f in fits))
    return result


def _scores(targets, code, reference, part):
    result = warp_report._scores(targets, code, reference, part)
    for key in ("loss", "mean_delta_e", "p95_delta_e"):
        result[key] = fmean(result[w][w][key] for w in run.OBJECTIVES)
    result["improved"] = sum(change < 0. for w in run.OBJECTIVES for change in result[w][w]["changes_pct"].values())
    return result


def summarize(selection, targets, chart, validation_chart):
    models = b01_replay.designs(selection)
    if (not validation_chart or not chart or chart == validation_chart
            or selection.get("chart", chart) != chart
            or sorted(row["mode"] for row in targets.values()) != ["aces"] * 7 + ["xyz"] * 2
            or any(row["orders"].keys() != models.keys() for row in targets.values())):
        raise ValueError("Expected two distinct charts and three matched models on all nine grades")
    data = dict(reference=REFERENCE, chart=chart, validation_chart=validation_chart, selection=selection,
                budget=b01_replay.BUDGET, targets=targets, models={})
    for code, design in models.items():
        rows = list(a02_validation._fits(targets, code))
        fits = [fit for _, _, fit in rows]
        data["models"][code] = dict(
            design=design.fields(), landmarks=landmarks(design), input_ranges=input_ranges(design),
            toning=toning_basis(design),
            scores={k: _scores(targets, code, REFERENCE, k) for k in _SPLITS},
            convergence=f9_report.convergence(data, code), controls=_distribution(fits),
            stages=dict(a02_validation._stages(rows)), failures=warp_report._failures(targets, code),
            passed_fits=sum(fit["passed"] for fit in fits))
    data["placement_effect"] = {k: _scores(targets, CONTINUOUS, FIXED, k) for k in _SPLITS}
    return data


def _pct(value):
    return f"{value:+.3f}%"


def _matched(models):
    yield "Matched error", (
        "Relative error averages 18 within-fit changes in modCAM16 UCS ΔE² against A02-1000. Lower is better. "
        "The three absolute columns average each fit’s own score, including its own 95th percentile. "
        "Photo and uniform fits have equal weight. Signed AP1 samples remain included."), (
        "Split", "Model", "Relative", "Raw ΔE²", "Mean ΔE", "P95 ΔE", "Improved", "Worst matched change"), [
            (split, code, _pct(s["joint_change_pct"]), f'{s["loss"]:.6f}', f'{s["mean_delta_e"]:.5f}',
             f'{s["p95_delta_e"]:.5f}', f'{s["improved"]} / 18' if code != REFERENCE else "—",
             f9_report._worst(s) if code != REFERENCE else "—")
            for k, split in _SPLITS.items() for code, m in models.items() for s in [m["scores"][k]]]


def _positions(models, selection):
    old = models[REFERENCE]["landmarks"]
    current = models[CONTINUOUS]["landmarks"]
    rows = []
    for key, item in current.items():
        base = old[key]
        delta = item["value"] - base["value"]
        row = [key, str(base["value"]), str(item["value"]), f"{delta:+.9g}"]
        if "ev" in item:
            row += [str(item["nits"]), str(item["ev"]), f'{item["ev"] - base["ev"]:+.9g}']
        else:
            row += ["—"] * 3
        rows.append(row)
    winner = selection["winner"]
    note = ("The two models with fixed landmarks use the A02-1000 values. All ten fitted constants are independent. "
            "White stays at 203 nits. The native unit is Jₐ except for the dimensionless saturation pivot. "
            "EV is relative to White. The Black Level cap follows from the fade endpoint and 0.1 slope floor. ")
    if winner["boundaries"]:
        note += "The selected placement reached a limit on " + ", ".join(winner["boundaries"]) + "."
    else:
        note += "The selected placement is interior."
    yield "Continuous landmarks", note, (
        "Constant", "Fixed", "Continuous", "Change", "Nits", "EV", "Change in EV"), rows

    rows = []
    for key in tone.LANDMARK_NAMES:
        for code in (FIXED, CONTINUOUS):
            limits = models[code]["input_ranges"][key]
            rows.append((key, code, f'{limits["reset_nits"]:.8g}', f'{limits["min_ev"]:+.5f}',
                         f'{limits["max_ev"]:+.5f}'))
    yield "Tone input range at reset", (
        "Each EV range is relative to its own neutral setting, with the other inputs held at reset. "
        "A zero lower or upper limit leaves no travel in that direction. Shadows must stay below Midtones."
    ), ("Input", "Placement", "Reset in nits", "Minimum EV", "Maximum EV"), rows


def _comparisons(data):
    models = data["models"]
    rows = []
    for part, split in _SPLITS.items():
        changes = [(code, m["scores"][part]) for code, m in models.items() if code != REFERENCE]
        changes.append(("Continuous vs fixed", data["placement_effect"][part]))
        for label, s in changes:
            cells = [_pct(s[w][w]["mean_change_pct"]) for w in run.OBJECTIVES]
            cells += [_pct(s["mode_change_pct"][mode]) for mode in ("xyz", "aces")]
            cells += [_pct(s[w][other]["mean_change_pct"]) for w, other in (("photo", "uniform"),
                                                                             ("uniform", "photo"))]
            rows.append((split, label, _pct(s["joint_change_pct"]), *cells))
    yield "Where the change comes from", (
        "B01-Fixed isolates the new Tone mapping at the original placement. Continuous vs fixed isolates the "
        "effect of moving the landmarks after refitting. The crossed columns score each fit with the other weights."
    ), ("Split", "Comparison", "All", "Photo", "Uniform", "Open", "Display", "Photo → uniform", "Uniform → photo"), rows

    rows = []
    for grade, target in data["targets"].items():
        for w in run.OBJECTIVES:
            cells = []
            for part in ("holdout", "validation"):
                cells.append(f'{target["orders"][REFERENCE][w][part][w]["loss"]:.6g}')
                cells += [_pct(models[code]["scores"][part][w][w]["changes_pct"][grade])
                          for code in (FIXED, CONTINUOUS)]
            rows.append((grade, w, *cells))
    yield "Per-grade results", (
        "The A02 columns show raw ΔE². B01 columns show matched changes against A02-1000."
    ), ("Grade", "Weights", "256 A02", "256 fixed", "256 continuous", "512 A02", "512 fixed", "512 continuous"), rows

    rows = []
    for code, m in models.items():
        for name, s in m["stages"].items():
            rows.append((code, name, "Pass" if s["passed"] else "Fail", str(s["tested"]), str(s["failures"]),
                         f'{s["max_error"]:.6g}' if s["max_error"] is not None else "nonfinite",
                         f'{s["tolerance"]:.3g}'))
    failures = [f'{code} · {r["grade"]} / {r["training"]} · {", ".join(r["stages"])}'
                for code, m in models.items() for r in m["failures"]]
    yield "Numerical checks", (
        "Every retained 256 sample enters the open and stage checks, including zero-weight rows. "
        "B01 uses a paired numerical inverse and checks exact black and Highlights, positive slopes, "
        "the linear tail and the signed Follow profile. Those extra checks can fail even if every sample "
        "passes its round trip. Output is forward only. "
        + ("Failed checks include " + " • ".join(failures) + "." if failures else "All fits passed.")
    ), ("Model", "Stage", "Result", "Samples", "Failed samples", "Max sample error", "Tolerance"), rows

    rows = []
    for code in (FIXED, CONTINUOUS):
        checks = [fit["screens"]["tone"] for _, _, fit in a02_validation._fits(data["targets"], code)]
        bounds = []
        for key in ("max_endpoint_error", "max_inverse_error", "min_slope", "max_follow_error"):
            values = [check[key] for check in checks]
            extreme = min if key == "min_slope" else max
            bounds.append("nonfinite" if None in values else f"{extreme(values):.6g}")
        rows.append((code, f'{sum(check["single_bend_profile"] for check in checks)} / 18', *bounds))
    yield "Integrated Tone checks", (
        "A quadratic Follow response cannot change curvature sign inside a nominal interval. The profile check "
        "also requires continuity of value and slope across joins. The last column compares the signed profile "
        "with the response computed from the derivative of the forward table. Lower errors are better. "
        "The minimum slope must stay positive."
    ), ("Model", "Profile passes", "Max endpoint error", "Max inverse error", "Min slope", "Max Follow error"), rows

    rows = []
    for code, m in models.items():
        c = m["convergence"]
        rows.append((code, f'{c["extra_wins"]} / 18', _pct(c["mean_gain_pct"]), f'{c["iterations"]:.1f}',
                     f'{c["at_limit"]} / {c["starts"]}', str(sum(c["hits"].values())),
                     ", ".join(f"{reason} × {n}" for reason, n in c["termination"].items())))
    yield "Start sensitivity", (
        "Training gain measures the loss reduction from the first 32 starts to all 64 at the same "
        "1,500-step cap. Both include reset. The selected start and all terminations are in report.json."
    ), ("Model", "Wins after 32", "Mean gain", "Mean steps", "At limit", "Slider hits", "Stops"), rows


def _history(selection):
    winner = selection["winner"]
    rows = []
    for p in selection["placements"]:
        rows.append((str(p["seed"]), p["phase"], f'{p["ratio"]:.10f}', str(p["iterations"]),
                     "Yes" if p["converged"] else "No", ", ".join(p["boundaries"]) or "—", p["stop"]))
    yield "Placement history", (
        f'Seed {winner["seed"]} had the lowest training loss after refinement. '
        "The expand phase widens the search limits once where the controls permit it. "
        "Ratios divide each training loss by its matched A02-1000 training loss before averaging. "
        f'{len(selection["errors"])} placement attempts failed.'
    ), ("Seed", "Phase", "Mean ratio", "Steps", "Converged", "Boundary hits", "Stop"), rows

    finalists = {p["seed"]: p for p in selection["placements"] if p["phase"] != "seed"}
    if len(finalists) > 1:
        rows = []
        for i in (*_LEVELS, 5, 6, 10):
            values = [p["locations"][i] for p in finalists.values()]
            unit = "fraction" if i == 10 else "Jₐ"
            if i in _LEVELS:
                values = np.log2(control_toning.nits(values) / 203.)
                unit = "EV"
            rows.append((f9_layout.NAMES[i], unit, *(f"{v:.8g}" for v in values), f"{np.ptp(values):.6g}"))
        yield "Agreement between refinements", (
            "Each column uses the last successful placement for that seed. Differences show sensitivity to "
            "initialization. These two runs cannot establish a statistical confidence interval."
        ), ("Constant", "Unit", *(f"Seed {s}" for s in finalists), "Spread"), rows


def _sections(data):
    """One set of review tables for the downloadable summary and offline browser."""
    models, selection = data["models"], data["selection"]
    yield from _matched(models)
    yield from _positions(models, selection)
    yield from _comparisons(data)
    yield from _history(selection)
    rows = []
    for key in _TONE:
        for code, m in models.items():
            c = m["controls"][key]
            label = "Remap Fit" if key == "tone_tangent_stops" and code != REFERENCE else key
            rows.append((label, code, *(f'{c[k]:.6g}' for k in ("min", "q1", "median", "q3", "max")),
                         str(c["negative"]), str(c["positive"]), str(c["hits"])))
    yield "Winning controls", (
        "Each row summarizes the 18 winners. Remap Fit uses the former tangent coordinate. "
        "The JSON report retains distributions and individual settings for every active control."
    ), ("Control", "Model", "Min", "Q1", "Median", "Q3", "Max", "Negative", "Positive", "At bound"), rows


def _intro(data):
    model = data["models"][CONTINUOUS]
    s = model["scores"]
    return (f'B01-Continuous changed matched holdout loss by {_pct(s["holdout"]["joint_change_pct"])} and '
            f'independent validation loss by {_pct(s["validation"]["joint_change_pct"])} against A02-1000. '
            f'{model["passed_fits"]} of 18 B01-Continuous fits passed numerical checks. '
            "The study used the 256 training split to fit shared constants, then froze each layout and refit "
            "all controls per grade and weighting. The 512 chart scored frozen settings. "
            "The continuous result awaits review before rounding.")


def _tables(heading, intro, sections, *, study="B01"):
    lines = [f"# {study} · " + heading, "", intro]
    for title, note, columns, rows in sections:
        lines += ["", "## " + title, "", note, "", "| " + " | ".join(columns) + " |",
                  "|---|" + "---:|" * (len(columns) - 1)]
        lines += ["| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def markdown(data):
    return _tables("Continuous landmark study", _intro(data), _sections(data))


def placement_markdown(selection, grades):
    """Export the selected layout before either full-budget refit has returned."""
    models = {code: dict(landmarks=landmarks(design), input_ranges=input_ranges(design))
              for code, design in b01_replay.designs(selection).items()}
    winner = selection["winner"]
    pairs = np.asarray(winner["ratios"]).reshape((len(grades), len(run.OBJECTIVES)))
    intro = (f'The joint search changed mean matched training loss by {_pct(100. * (winner["ratio"] - 1.))} '
             'against A02-1000. These controls are provisional. The full study refits each grade from 64 starts '
             'at the frozen positions before scoring holdout and independent validation.')
    training = ("Joint training error", "Changes in modCAM16 UCS ΔE² against the matching A02 training winner.",
                ("Grade", *run.OBJECTIVES),
                [(grade, *map(_pct, 100. * (p - 1.))) for grade, p in zip(grades, pairs, strict=True)])
    return _tables("Training placement only", intro, [
        *_positions(models, selection), training, *_history(selection)])


_HEADER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>B01 · Continuous landmark study</title>
<style>
*{box-sizing:border-box}body{background:#14181d;color:#edf2f5;max-width:1540px;margin:auto;padding:2% 3%;
font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1{margin:0;font-size:clamp(24px,3vw,36px);letter-spacing:-.03em}p{color:#bcc9d3;max-width:105ch}
h2,summary{font-size:19px;margin:0;font-weight:600}summary{cursor:pointer}
section,details{background:#1d232a;border:1px solid #33414c;border-radius:12px;margin:18px 0;padding:18px}
div.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:6px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid #36414b}
th{color:#b3bdcd;font-weight:550}th:first-child,td:first-child{text-align:left}tr:hover{background:#26313b}
select{background:#28323b;color:inherit;border:1px solid #586777;border-radius:6px;padding:7px;font:inherit}
label{display:inline-block;margin:6px 10px 6px 0;color:#d8e3ee}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}figure{margin:0;min-width:0;background:#14191f;
border-radius:8px;padding:13px}figcaption{font-weight:600}svg{width:100%;display:block;font:13px system-ui;fill:#b3c3cf}
aside{display:flex;gap:16px;flex-wrap:wrap;margin:.7em 0}aside span:before{content:"";display:inline-block;
vertical-align:middle;width:18px;height:3px;background:currentColor;margin-right:6px}
small{display:block;color:#aab8c5;margin-top:10px}#values{margin-top:10px}
@media(max-width:850px){.grid{grid-template-columns:1fr}section,details{padding:12px}}
</style></head><body><h1>B01 · Integrated Tone</h1>"""

_EXPLORER = """
<section hidden id="explorer"><h2>Explore the frozen fits</h2>
<p>Choose a grade and the weights used to optimize it. Each line uses that model’s own winning controls.</p>
<label>Grade <select id="grade"></select></label>
<label>Weights <select id="weights"><option>photo</option><option>uniform</option></select></label>
<label>Follow <select id="follow"><option value="stops">Fitted gain in stops</option>
<option value="response">Response per stop</option></select></label>
<aside id="legend"></aside>
<div class="grid">
<figure><figcaption>Output vs input H–K brightness</figcaption><svg id="tone"></svg>
<small>Hollow points mark targets. Dots mark the achieved outputs. The lines continue through the shoulder.</small></figure>
<figure><figcaption>Color Follows Contrast vs output H–K brightness</figcaption><svg id="response"></svg>
<small id="units"></small></figure>
</div>
<div class="scroll" id="values"></div>
<h2 style="margin-top:20px">Toning influence</h2>
<p>The vertical axis gives each raw opponent pair’s interpolation weight against post-lift |Jₐ|. Beyond Highlights
the last interval continues linearly. Each trace ends at that model’s own Highlights level.</p>
<aside id="bands"></aside>
<div class="grid">
<figure><figcaption>A02-1000 and B01-Fixed</figcaption><svg id="original"></svg></figure>
<figure><figcaption>B01-Continuous</figcaption><svg id="placed"></svg></figure>
</div></section>"""

_SCRIPT = """
<script>
const el=id=>document.getElementById(id), study=JSON.parse(el('study').textContent);
const names=Object.keys(study.models), palette=['#b9c7e0','#56d1bf','#ffaf57','#c69eff','#f28198'];
function legend(id,labels){
  labels.forEach((label,i)=>{
    const span=document.createElement('span');
    span.style.color=palette[i];span.textContent=label;el(id).append(span);
  })
}
function chart(id,series,xmax,ymin,ymax){
  const svg=el(id);svg.setAttribute('viewBox','0 0 570 292');svg.replaceChildren();
  function add(tag,attrs,label){
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [name,value] of Object.entries(attrs))node.setAttribute(name,value);
    if(label!==undefined)node.textContent=label;
    svg.append(node);return node
  }
  const X=x=>52+488*x/xmax,Y=y=>255-235*(y-ymin)/(ymax-ymin);
  const grid={stroke:'#303d4a','stroke-width':1};
  for(let i=0;i<=4;i++){
    const x=xmax*i/4,y=ymin+(ymax-ymin)*i/4;
    add('path',{d:'M'+X(x)+' 20 V255 M52 '+Y(y)+' H540',...grid});
    add('text',{x:X(x),y:278,'text-anchor':'middle'},+x.toFixed(1));
    add('text',{x:42,y:Y(y)+4,'text-anchor':'end'},+y.toFixed(2))
  }
  if(ymin<0)add('path',{d:'M52 '+Y(0)+' H540',stroke:'#748294'});
  series.forEach(({x,y,marks=[],targets=[]},i)=>{
    const stroke=palette[i],points=x.map((v,j)=>X(v)+','+Y(y[j])).join(' ');
    add('polyline',{points,stroke,fill:'none','stroke-width':2.2,'stroke-linejoin':'round'});
    function dot([h,v],hollow){
      const circle=add('circle',{cx:X(h),cy:Y(v),r:hollow?4.8:2.4,stroke,fill:hollow?'none':stroke});
      const title=document.createElementNS(svg.namespaceURI,'title');
      title.textContent=names[i]+' · '+h.toPrecision(6)+' → '+v.toPrecision(6);circle.append(title)
    }
    targets.forEach(p=>dot(p,true));marks.forEach(p=>dot(p,false))
  })
}
function show(){
  const w=el('weights').value, rows=study.targets[el('grade').value].orders;
  const fits=names.map(name=>rows[name][w]), data=fits.map(fit=>fit.curves);
  const end=a=>a[a.length-1],field=el('follow').value;
  const ymax=Math.max(...data.map(d=>end(d.output)));
  chart('tone',data.map(d=>({x:d.input,y:d.output,marks:d.source.map((x,j)=>[x,d.actual[j]]),
    targets:d.source.map((x,j)=>[x,d.target[j]])})),Math.max(...data.map(d=>end(d.input))),0,ymax);
  const scale=Math.max(.05,...data.flatMap(d=>d[field].map(Math.abs)));
  chart('response',data.map(d=>({x:d.output,y:d[field],
    marks:d.target.map((x,i)=>[x,d[field][i*(d.output.length-1)/5]])})),ymax,-scale,scale);
  el('units').textContent=(field==='stops'?'Fitted saturation gain in stops':'Saturation stops per stop of Follow')
    +' before later Appearance adjustments. Dots mark nominal output levels. The vertical scale fits the data.';
  const table=document.createElement('table');
  function row(values,tag){
    const tr=table.insertRow();
    for(const value of values){const cell=document.createElement(tag);cell.textContent=value;tr.append(cell)}
  }
  row(['Model','256 holdout ΔE²','512 ΔE²','Checks','Tangent / Fit','Shadow contrast','Follow',
       'Shadows drift','Midtones drift','White drift'],'th');
  const score=(fit,part,i)=>{
    const loss=fit[part][w].loss,change=100*(loss/fits[0][part][w].loss-1);
    return loss.toFixed(5)+(i?' ('+(change>=0?'+':'')+change.toFixed(2)+'%)':'')
  };
  fits.forEach((fit,i)=>{
    const s=fit.settings,d=fit.curves,values=[s.tone_tangent_stops,s.shadow_contrast,s.color_follows_contrast,
      ...[1,2,3].map(j=>d.actual[j]-d.target[j])];
    row([names[i],score(fit,'holdout',i),score(fit,'validation',i),fit.passed?'Pass':'Failed',
         ...values.map(v=>v.toFixed(5))],'td')
  });
  el('values').replaceChildren(table)
}
legend('legend',names);legend('bands',['Shadows','Low midtones','Midtones','White','Highlights']);
const limit=Math.max(...names.map(name=>study.models[name].toning.j.at(-1)));
for(const [id,index] of [['original',0],['placed',2]]){
  const basis=study.models[names[index]].toning;
  chart(id,basis.weights.map(y=>({x:basis.j,y})),limit,0,1)
}
for(const key of Object.keys(study.targets))el('grade').add(new Option(key,key));
for(const id of ['grade','weights','follow'])el(id).addEventListener('change',show);
show();
el('explorer').hidden=false;
</script></body></html>"""


def html(data):
    fragments = [_HEADER, "<p>" + escape(_intro(data)) + "</p>", _EXPLORER]
    for i, (title, note, columns, rows) in enumerate(_sections(data)):
        fragments.append(('<details open>' if i < 2 else '<details>') + '<summary>' + escape(title)
                         + '</summary><p>' + escape(note) + '</p><div class="scroll"><table>')
        for tag, group in (("th", [columns]), ("td", rows)):
            for row in group:
                fragments.append("<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in row) + "</tr>")
        fragments.append("</table></div></details>")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return "".join(fragments) + '<script type="application/json" id="study">' + payload + '</script>' + _SCRIPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "chart", "validation", "validation-grades", "validation-profile",
                 "archive", "fixed", "continuous", "selection"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    args = parser.parse_args()
    run.pin(0, 16)
    selection = run.read(args.selection)
    result = b01_replay.replay(args, b01_replay.designs(selection))
    data = summarize(selection, **result)
    run.save(args.output_dir, data, "report.json")
    (args.output_dir / "summary.md").write_text(markdown(data), encoding="utf-8")
    (args.output_dir / "index.html").write_text(html(data), encoding="utf-8")


if __name__ == "__main__":
    main()
