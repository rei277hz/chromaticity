"""Offline comparison of frozen JMh rounding candidates and their three references."""
from html import escape
from math import isclose
from pathlib import Path

from . import ok_report


_REFS = ("fixed", "free", "pg")
_LABELS = ("Fixed JMh", "Free JMh", "PG")
_SPLITS = ("holdout", "validation")
_CONTRIBUTIONS = (("double", "All · float64"), ("single", "All · float32"),
                  ("nonnegative", "All channels ≥ 0"), ("signed", "Any channel < 0"),
                  ("below_minus_1e_5", "Subset below −0.00001"))
_PRECISION = (("inverse64", "float64"), ("inverse", "float32"))
_TITLE = "PG 0.1 JMh · Landmark rounding"


def _number(x):
    return "—" if x is None else f"{x:.7g}"


def _matched(report):
    """Do not present a partial comparison or mix unrelated replay data."""
    models = {m["id"]: m for m in report["models"]}
    if len(models) != len(report["models"]) or not models.keys() >= set(_REFS):
        raise ValueError("Expected distinct models including fixed, free and PG references")
    ranking = report["ranking"]
    if (len(set(ranking)) != len(ranking) or set(ranking) != models.keys() - set(_REFS)
            or report["selected"] is not None and report["selected"] not in ranking):
        raise ValueError("Unknown or repeated ranking entry")
    replay = report["replay"]
    grades = {name: grade["mode"] for name, grade in replay["grades"].items()}
    if sorted(grades.values()) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected two open and seven display grades")
    for key, model in models.items():
        fits = model["fits"]
        if (len(fits) != 9 or {r["grade"]: r["mode"] for r in fits} != grades
                or any(r["steps"] != 500 for r in fits)):
            raise ValueError(f"Unmatched grades or budget in {key}")
        for split in _SPLITS:
            total = replay["totals"][split]["balanced"]["double"][key]
            if not isclose(total, model["totals"]["both"][split]["mix"], rel_tol=1.e-6, abs_tol=1.e-9):
                raise ValueError(f"Unmatched balanced replay in {key}")
            for f in fits:
                part = replay["grades"][f["grade"]][split]["double"][key]
                if not isclose(part, f["losses"][split]["mix"], rel_tol=1.e-6, abs_tol=1.e-9):
                    raise ValueError(f'Unmatched {f["grade"]} replay in {key}')
    return models


def _grade_map(model):
    return {f["grade"]: f for f in model["fits"]}


def _number_pair(scores):
    return " / ".join(_number(scores[s]["mix"]) for s in _SPLITS)


def _change_pair(scores, base):
    return " / ".join(ok_report._delta(scores[s]["mix"], base[s]["mix"]) for s in _SPLITS)


def _per_grade(models, candidate):
    lookup = [_grade_map(models[key]) for key in _REFS]
    for row in candidate["fits"]:
        grade, scores = row["grade"], row["losses"]
        yield [grade, _number_pair(scores), *(_change_pair(scores, ref[grade]["losses"]) for ref in lookup)]


def _precision_rows(models, replay):
    for key, label in _PRECISION:
        for part, sign in ((None, "All"), ("nonnegative", "Nonnegative"), ("signed", "Negative")):
            for model in models.values():
                record = replay[key][model["id"]]
                r = record[part] if part else record
                yield [model["name"], label, sign, f'{r["samples"]:,}',
                       *(_number(r[k]) for k in ("photo_p99", "photo_p999", "supported_max", "maximum"))]


def _table(headers, rows):
    def join(cells):
        return "| " + " | ".join(str(c).replace("|", r"\|").replace("\n", " ") for c in cells) + " |"

    yield join(headers)
    yield "|---|" + "---:|" * (len(headers) - 1)
    for values in rows:
        yield join(values)
    yield ""


def _precision_markdown(models, replay):
    yield "## Signed AP1 and precision"
    yield ""
    yield ok_report._CONTRIBUTIONS
    yield ""
    names = [m["name"] for m in models.values()]
    rows = []
    for split in _SPLITS:
        for field, label in _CONTRIBUTIONS:
            record = replay["totals"][split]["balanced"][field]
            rows.append([split, label, f'{record["weight"]:.5%}', *(_number(record[k]) for k in models)])
    yield from _table(["Split", "Source AP1", "Weight", *names], rows)
    yield ok_report._PRECISION
    yield ""
    yield from _table(["Model", "Open inverse", "Source AP1", "Probes", "Photo p99", "Photo p99.9",
                       "Worst with weight", "Worst overall"], _precision_rows(models, replay))
    limits = []
    for key, label in _PRECISION:
        data = [replay[key][i]["thresholds"] for i in models]
        for t in data[0]:
            cells = [f'{d[t]["count"]:,} ({ok_report._percentage(d[t]["photo_fraction"])})' for d in data]
            limits.append([label, t, *cells])
    yield from _table(["Open inverse", "Above threshold (count and photo weight)", *names], limits)


def _checks(m):
    b = m["behavior"]
    probes = [q for f in m["fits"] for q in f["inverse"]]
    gamut = list(b["gamuts"].values())
    return [m["name"], *(_number(b[k]) for k in ("reset_error", "inverse_error", "reverse_error")),
            _number(max(q["error"] for q in probes)), sum(q["failures"] for q in probes),
            sum(q["supported_failures"] for q in probes), sum(row["negative"] for row in gamut),
            sum(row["chroma_reversals"] for row in gamut), ", ".join(b["failures"]) or "None"]


_CHECK_COLUMNS = ["Model", "Reset", "F → I", "I → F", "Fitted inverse", "Misses", "Photo misses",
                  "Negative RGB", "Reversals", "Probe issues"]


def _cost(m):
    b = m["behavior"]
    return [m["name"], *(f'{b["cost"][path]["median_ms"]:.3f}' for path in ("open", "inverse", "output")),
            _number(b["cost"]["open"]["flops"]), _number(b["cost"]["open"]["transcendentals"]),
            _number(b["table_bytes"] / 1024.)]


_COST_COLUMNS = ["Model", "Open ms", "Inverse ms", "Output ms", "Open FLOPs", "Open transcendental ops", "KiB"]


_METHOD = ("The PG reference uses its shipped landmarks. Free JMh optimizes all 14 positions. "
           "Fixed JMh and each rounded layout pin Tone Highlights, Toning Highlights and the regional "
           "peak at 1,000 nits. JMh uses native colorfulness M and J = 100 at 203 nits.")
_SELECTION = ("Eligibility uses the nine equally weighted percentage changes in photographic holdout "
              "mix against fixed JMh. The mean may rise by at most 2% and no grade by more than 10%. "
              "The regional response must be valid with four widths strictly above 5%, 5%, 10% and 10%. "
              "Validation and finite inverse errors are diagnostic. "
              "Negative changes mean lower error.")
_ORDER = ("Fewer active Grade endpoints and blocked edits take priority among eligible candidates. "
          "Within one percentage point of the best mean in a tied group, prefer fewer Output endpoints, "
          "fewer fine ticks, fewer refined ticks and more exact photographic anchors, in that order. "
          "The remaining ties use mean error and ID.")
_SENSITIVITY = ("Each row moves one landmark from the selected layout by one legal grid step. "
                "Absolute Tone input nits and Black lift stay fixed. Other controls are unchanged. "
                "Changes are percentages of photographic training error. "
                "The pivot is dimensionless.")
_FITTING = ("Each continuous placement used four starts of up to 300 iterations. Each grade used four "
            "starts of up to 500 iterations after 12-step pilots, with a travel penalty of 0.008. "
            "Scores omit the penalty. Hitting the iteration limit leaves convergence unconfirmed.")
_TRAVEL = ("Travel uses fractions of slider range. Near means at most 5% left in one direction. "
           "Active endpoints use a tolerance of 0.000001. Read inactive controls separately from blocked edits.")
_LAYOUT = ("Lightness positions use neutral-equivalent nits. The raw saturation pivot is dimensionless. "
           "The viewer also shows EV from 203 nits and native coordinates.")
_GRID = ("Primary, fine and local refinement steps are 0.5 / 0.25 / 0.125 EV for Tone and Toning, "
         "5 / 5 / 2.5 J for Black, 0.05 / 0.01 / 0.005 for the pivot and 0.05 / 0.025 / 0.0125 "
         "for regional positions. Fine counts include refined positions. The search also permits exact 18% gray.")
_BEHAVIOR = ("The synthetic mixed grade measures the RMS response to 1% of each slider’s travel in AP1. "
             "Overlap is the signed cosine with the most similar response by magnitude.")


def _verdict(report, models):
    selected = report["selected"]
    if selected is not None:
        c = report["comparisons"][selected]
        return (f'{models[selected]["name"]} selected. Mean holdout change was {c["mean"]:+.2f}% '
                f'and the worst grade was {c["worst_grade"]} at {c["worst"]:+.2f}% versus fixed JMh.')
    names = ", ".join(models[i]["name"] for i in report["ranking"][:2])
    return ("No rounded layout qualified. " +
            (f"Closest to the loss limits by combined excess were {names}." if names else "No finalist was available."))


def _decision(report, models):
    rows = []
    for index, key in enumerate(report["ranking"], start=1):
        m, c = models[key], report["comparisons"][key]
        status = "Selected" if report["selected"] == key else "Eligible" if c["eligible"] else ", ".join(c["reasons"])
        rows.append([index, m["name"], status, f'{c["mean"]:+.2f}%', f'{c["worst"]:+.2f}%', c["worst_grade"],
                     c["grade_hits"], c["blocked"], c["output_hits"], c["near"],
                     len(m["fine"]), len(m["refined"]), len(m["special"])])
    return (["Rank", "Rounded layout", "Decision", "Mean", "Worst", "Worst grade", "Grade hits", "Blocked",
             "Output hits", "Near", "Fine", "Refined", "Special"], rows)


def _ticks(report, models):
    headers = ["Layout", "Fine", "Refined", "Special"]
    return headers, [[models[key]["name"], *(", ".join(models[key][k]) or "—" for k in ("fine", "refined", "special"))]
                     for key in report["ranking"]]


def _regional(models):
    rows = []
    for m in models.values():
        g = m["regional"]
        rows.append([m["name"], *(_number(x) for x in g["widths"]), _number(g["peak_curvature"]),
                     *(_number(g[k]) for k in ("max_overshoot", "max_decrease", "max_wrong_bend", "c2_error")),
                     "Pass" if g["valid"] else "Fail"])
    return ["Layout", "Width 1", "Width 2", "Width 3", "Width 4", "Peak curvature",
            "Overshoot", "Decrease", "Wrong bend", "C² reference error", "Geometry"], rows


def _placements(report, models):
    rows = []
    for key in ("free", "fixed"):
        search = report["placements"][key]
        for r in search["seeds"]:
            rows.append([models[key]["name"], r["seed"], "Yes" if r["seed"] == search["seed"] else "—",
                         _number(r.get("objective", r["ratio"])), r["iterations"],
                         "Yes" if r["converged"] else "No", r["stop"],
                         ", ".join(r["boundaries"]) or "—"])
    return ["Layout", "Seed", "Selected", "Objective", "Steps", "Converged", "Termination", "Constraints"], rows


def _travel_rows(models):
    rows = []
    for m in models.values():
        for f in m["fits"]:
            groups = {name: [k for k, v in f["travel_status"].items() if v["status"] == name]
                      for name in ("endpoint", "blocked", "near", "inactive")}
            rows.append([m["name"], f["grade"], *(", ".join(names) or "—" for names in groups.values())])
    return ["Layout", "Grade", "Endpoints", "Blocked", "Near", "Inactive"], rows


def _landmarks(models):
    names = [m["name"] for m in models.values()]
    positions = []
    for label in models["fixed"]["landmarks"]:
        cells = [m["landmarks"][label] for m in models.values()]
        positions.append([label, *(_number(p["native"] if p["nits"] is None else p["nits"]) for p in cells)])
    return ["Landmark", *names], positions


def _sensitivity(report):
    rows = []
    for r in report["sensitivity"]:
        grade = max(r["grades"], key=r["grades"].get)
        rows.append([r["name"], r["direction"], _number(r["value"]), _number(r["nits"]),
                     f'{r["change"]:+.4f}%', grade, f'{r["grades"][grade]:+.4f}%'])
    return ["Landmark", "Step", "Native", "Nits", "Balanced", "Worst grade", "Worst change"], rows


def _summary(models):
    scores = []
    for m in models.values():
        totals = m["totals"]
        scores.append([m["name"], _number(totals["both"]["train"]["mix"]),
                       *(_number_pair(totals[mode]) for mode in ("both", "xyz", "aces")),
                       " / ".join(_number(totals["both"]["uniform_" + split]["mix"]) for split in _SPLITS)])
    return ["Layout", "Train", "Balanced", "Open XYZ", "Display", "Uniform"], scores


def _metrics(models):
    scores = []
    for m in models.values():
        totals = m["totals"]["both"]
        scores.append([m["name"], *(" / ".join(_number(totals[s][k]) for s in _SPLITS)
                                    for k in ok_report._METRICS[:3])])
    return ["Layout", "modCAM16-UCS", "Oklab", "Oklch+"], scores


def _markdown(report, models):
    yield "# " + _TITLE
    yield ""
    yield _verdict(report, models)
    yield ""
    yield _METHOD
    yield ""
    yield _SELECTION
    yield ""
    yield _ORDER
    yield ""
    yield from _table(*_decision(report, models))
    yield "## Frozen fits at 500 steps"
    yield ""
    yield ok_report._SCORING
    yield ""
    yield "Pairs give 256 holdout / independent 512 validation. Uniform rows use the same frozen controls."
    yield ""
    yield from _table(*_summary(models))
    yield from _table(*_metrics(models))
    for key in report["ranking"]:
        m = models[key]
        yield "### " + m["name"]
        yield ""
        yield from _table(["Grade", "Photographic error", *("Change vs " + n for n in _LABELS)], _per_grade(models, m))
    yield "## Landmarks"
    yield ""
    yield _LAYOUT
    yield ""
    yield from _table(*_landmarks(models))
    yield _GRID
    yield ""
    yield from _table(*_ticks(report, models))
    yield "Regional widths are fractions. Curvature is measured at the extreme regional stop settings."
    yield ""
    yield from _table(*_regional(models))
    yield "## Sensitivity"
    yield ""
    if report["selected"] is not None:
        yield _SENSITIVITY
        yield ""
        yield from _table(*_sensitivity(report))
    else:
        yield "No layout was selected, so there is no winner sensitivity sweep."
        yield ""
    yield "## Optimizer convergence and slider travel"
    yield ""
    yield _FITTING
    yield ""
    yield from _table(*_placements(report, models))
    for m in models.values():
        yield ok_report._optimizer_notes(m, None)
        yield ""
    yield _TRAVEL
    yield ""
    yield from _table(*_travel_rows(models))
    yield from _precision_markdown(models, report["replay"])
    yield "## Numerical checks and cost"
    yield ""
    yield ok_report._CHECKS
    yield ""
    yield from _table(_CHECK_COLUMNS, map(_checks, models.values()))
    yield ok_report._COST
    yield ""
    yield from _table(_COST_COLUMNS, map(_cost, models.values()))
    yield ("Open index.html offline to inspect individual settings, response plots, per-grade changes, "
           "precision by AP1 sign and numerical diagnostics.")
    yield ""
    yield ok_report._LIMITS
    yield ""


def _viewer(report, models):
    def compact(m):
        return dict(id=m["id"], name=m["name"], totals=m["totals"], behavior=m["behavior"],
                    landmarks=m["landmarks"], optimizer=ok_report._optimizer_notes(m, None),
                    fits={f["grade"]: {k: f[k] for k in ("losses", "controls", "travel_status", "mode")}
                          for f in m["fits"]})

    return dict(selected=report["selected"], ranking=report["ranking"], references=_REFS,
                models={key: compact(m) for key, m in models.items()}, replay=report["replay"],
                sensitivity=report["sensitivity"],
                tables=dict(decision=_decision(report, models), ticks=_ticks(report, models),
                            placement=_placements(report, models), regional=_regional(models),
                            checks=(_CHECK_COLUMNS, list(map(_checks, models.values()))),
                            cost=(_COST_COLUMNS, list(map(_cost, models.values())))))


def write(outdir, report):
    models = _matched(report)
    labels = dict(title=_TITLE, verdict=_verdict(report, models), method=_METHOD, selection=_SELECTION,
                  order=_ORDER, scoring=ok_report._SCORING, layout=_LAYOUT, grid=_GRID, fitting=_FITTING, travel=_TRAVEL,
                  sensitivity=_SENSITIVITY if report["selected"] else "No winner was selected for the sensitivity sweep.",
                  behavior=_BEHAVIOR, contributions=ok_report._CONTRIBUTIONS, precision=ok_report._PRECISION,
                  checks=ok_report._CHECKS, cost=ok_report._COST, limits=ok_report._LIMITS)
    page = _PAGE
    for token, value in labels.items():
        page = page.replace("@" + token + "@", escape(value))
    output = Path(outdir)
    output.mkdir(exist_ok=True, parents=True)
    (output / "index.html").write_text(page.replace("@data@", ok_report._embedded(_viewer(report, models))),
                                      encoding="utf-8")
    (output / "summary.md").write_text("\n".join(_markdown(report, models)), encoding="utf-8")


_PAGE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>@title@</title>
<style>
:root{color-scheme:dark;--bg:#0d141d;--ink:#eef4fc;--card:#172332;--head:#223349;--muted:#b5c3d4;
--border:#334456;--bright:#7be2c4;--warm:#ffbe76}
*{box-sizing:border-box}[hidden]{display:none!important}
body{background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif;margin:0 auto;max-width:1440px;padding:2rem 4vw}
h1{margin:.2rem 0;font-size:clamp(1.6rem,4vw,2.6rem);letter-spacing:-.035em}
h2{margin:2.2rem 0 .5rem;scroll-margin-top:6rem;font-size:1.45rem}h3{margin-top:1.7rem}
strong{color:var(--bright)}small{color:var(--muted);text-transform:uppercase;letter-spacing:.15em}
p{max-width:98ch;color:var(--muted);margin:.7rem 0}a{color:#aaccfa;text-underline-offset:.22em}
nav,.actions{display:flex;align-items:center;flex-wrap:wrap;gap:.65rem 1.15rem;margin:1rem 0}
.toolbar{position:sticky;top:0;z-index:5;background:var(--bg);padding:.5rem 0;border-block:1px solid var(--border)}
label{display:flex;align-items:center;gap:.5rem;max-width:100%;flex-wrap:wrap}
select,input,button{font:inherit;font-size:.9rem;padding:.45rem .55rem;background:var(--card);color:inherit;
border:1px solid #506479;border-radius:.45rem;max-width:100%}
select,input[type=range],button{cursor:pointer}#focus{border-color:var(--warm)}#focus-note{color:var(--warm)}
.panel{overflow:auto;border:1px solid var(--border);border-radius:.6rem;background:var(--card);margin:.85rem 0}
table{border-spacing:0;width:100%;font-size:.84rem;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;padding:.6rem .8rem}td{border-top:1px solid var(--border)}
th{background:var(--head);color:#d5e2f1;position:sticky;top:0;z-index:1}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:var(--head)}
th:first-child{z-index:2}tr:hover td{background:#253950}
#decision td:nth-child(3),#ticks td,#checks td:last-child,#placement td:last-child{
white-space:normal;min-width:10rem;text-align:left;overflow-wrap:anywhere}
#sliders{max-height:66vh}#probe{width:100%;display:block;touch-action:pan-y}#cursor{width:100%}
#legend{font-size:.9rem}.improve{color:var(--bright)}.regress{color:#ffad96}
@media(max-width:720px){body{padding:1rem .8rem}td:first-child,th:first-child,.toolbar{position:static}
td,th{padding:.45rem .55rem}h2{scroll-margin-top:1rem}}
</style>
<header><small>Perceptual Grade / LUT fit / 500 steps</small><h1>@title@</h1>
<strong id="verdict">@verdict@</strong><p>@method@</p></header>
<nav><a href="#fit">Error</a><a href="#layout">Landmarks</a><a href="#sweep">Sensitivity</a>
<a href="#controls">Controls</a><a href="#curves">Curves</a><a href="#search">Convergence</a>
<a href="#precision">Signed AP1 and precision</a><a href="#diagnostics">Diagnostics</a></nav>
<h2>Rounding decision</h2><p>@selection@</p><p>@order@</p>
<div class="panel" id="decision"></div>
<div class="toolbar actions"><label>Inspect layout<select id="focus"></select></label><span id="focus-note"></span></div>
<h2 id="fit">Fit errors</h2><p>@scoring@ Uniform scores reuse the frozen fits and normalizers.
Group changes compare the aggregate errors. The decision above averages the nine individual percentage
changes. Negative changes mean lower error. The metric and split selectors apply to both tables in this section.</p>
<div class="actions">
<label>Split<select id="split"><option value="holdout">256 holdout</option><option value="validation">512 validation</option>
<option value="train">256 training</option><option value="uniform_holdout">Uniform holdout</option>
<option value="uniform_validation">Uniform validation</option></select></label>
<label>Metric<select id="metric"><option value="mix">Mix</option><option value="cam">modCAM16-UCS</option>
<option value="oklch">Oklab</option><option value="oklch-plus">Oklch+</option></select></label>
<label>Group<select id="group"><option value="both">Balanced</option><option value="xyz">Open XYZ</option>
<option value="aces">Display</option><option value="equal">Equal grades</option></select></label></div>
<div class="panel" id="totals"></div>
<h3>Per-grade change</h3><div class="panel" id="grades"></div>
<h2 id="layout">Landmark positions</h2><p>@layout@</p>
<div class="actions"><label>Units<select id="units"><option value="nits">Neutral nits</option>
<option value="ev">EV from 203 nits</option><option value="native">Native</option></select></label></div>
<div class="panel" id="landmarks"></div>
<h3>Grid choices</h3><p>@grid@</p><div class="panel" id="ticks"></div>
<h3>Regional saturation</h3><p>Widths are fractions. Peak curvature describes the response at the extreme
regional stop settings.</p><div class="panel" id="regional"></div>
<h2 id="sweep">Selected layout sensitivity</h2><p>@sensitivity@</p>
<div id="sweep-options" class="actions"><label>Training error<select id="sweep-grade"></select></label></div>
<div class="panel" id="sensitivity"></div>
<h2 id="controls">Grade and Output controls</h2><p>@travel@ @behavior@</p>
<div class="actions"><label>Grade<select id="grade"></select></label>
<label>Show<select id="field"><option value="controls">Fitted values</option><option value="travel">Remaining ↓ / ↑</option>
<option value="status">Travel status</option><option value="rms">RMS response</option><option value="cosine">Closest response</option>
<option value="probe">Probe setting</option></select></label>
<label>Filter<input id="filter" type="search" placeholder="e.g. saturation"></label>
<label><input type="checkbox" id="pressure">Only near, blocked or at endpoint</label></div>
<p id="control-note"></p><div class="panel" id="sliders"></div>
<h2 id="curves">Response curves</h2>
<p>Common AP1 inputs at reset with the named adjustments. Wheel and saturation sweeps hold Y at 36 nits.
Blue highlight and compression sweeps use 98% saturation. Hue is measured around D65 in CIE u′v′.</p>
<div class="actions"><select id="curve" aria-label="Response curve"></select></div><div id="legend" class="actions"></div>
<div class="panel"><svg id="probe" viewBox="0 0 920 335" role="img" aria-label="Response curves"></svg></div>
<input id="cursor" aria-label="Curve sample" type="range" min="0" step="1"><div class="panel" id="values"></div>
<h2 id="search">Optimizer convergence</h2><p>@fitting@</p><div class="panel" id="placement"></div>
<div id="optimizer"></div>
<h2 id="precision">Signed AP1 and precision</h2><p>@contributions@ The tables below use the photographic mix.</p>
<div class="actions"><label>Group or grade<select id="population"></select></label></div>
<div class="panel" id="parts"></div>
<p>@precision@</p>
<div class="actions"><label>Grade<select id="sample"></select></label>
<label>Source AP1<select id="sign"><option value="all">All colors</option><option value="signed">Any channel &lt; 0</option>
<option value="nonnegative">All channels ≥ 0</option></select></label></div>
<div class="panel" id="roundtrip"></div><div class="panel" id="thresholds"></div>
<h2 id="diagnostics">Numerical checks and cost</h2><p>@checks@</p>
<div class="panel" id="checks"></div>
<p>Gamut entries show minimum channel divided by peak magnitude, negative sample count and chroma reversals.</p>
<div class="panel" id="gamuts"></div>
<p>@cost@</p><div class="panel" id="cost"></div><p>@limits@</p>
<script id="data" type="application/json">@data@</script>
<script>
"use strict";
const el=id=>document.getElementById(id), data=JSON.parse(el('data').textContent);
const {models,references,ranking,selected,replay}=data, refs=references.map(i=>models[i]);
const fixed=refs[0], all=Object.values(models), grades=Object.keys(fixed.fits);
const fmt=x=>x==null?'—':Number(x.toPrecision(7)).toString();
const pct=x=>x==null?'—':(x!==0&&Math.abs(x)<1e-6?(100*x).toPrecision(4):(100*x).toFixed(5))+'%';
const change=x=>(x>0?'+':'')+x.toFixed(3)+'%';
const focusModel=()=>models[el('focus').value];
const shown=()=>[...new Set([focusModel(),...refs])];
const names=()=>shown().map(m=>m.name);
function add(parent,tag,text){
  const n=document.createElement(tag); n.textContent=text;parent.append(n);return n;
}
function option(id,label,value=label){add(el(id),'option',label).value=value;}
function table(id,headers,rows){
  const panel=el(id);panel.replaceChildren();
  const node=add(panel,'table',''),head=node.createTHead().insertRow(),body=node.createTBody();
  headers.forEach(h=>add(head,'th',h));
  rows.forEach(values=>{
    const r=body.insertRow();
    values.forEach(v=>{const c=add(r,'td',v);
      if(typeof v==='string'&&v.endsWith('%')&&v.startsWith('+'))c.className='regress';
      if(typeof v==='string'&&v.endsWith('%')&&v.startsWith('-'))c.className='improve';
    });
  });
}
function scores(){
  const metric=el('metric').value,split=el('split').value,group=el('group').value;
  const active=grades.filter(g=>!['xyz','aces'].includes(group)||fixed.fits[g].mode===group);
  const fit=(m,g)=>m.fits[g].losses[split][metric];
  const total=(m,k)=>k==='equal'?grades.reduce((a,g)=>a+fit(m,g),0)/grades.length:m.totals[k][split][metric];
  const headers=['Δ vs fixed','Δ vs free','Δ vs PG'];
  const changes=(x,read)=>refs.map(ref=>read(ref)===0?'—':change(100*(x/read(ref)-1)));
  table('totals',['Layout','Group score',...headers,'Balanced','Open XYZ','Display','Equal grades'],all.map(m=>{
    const v=total(m,group);
    return [m.name,fmt(v),...changes(v,r=>total(r,group)),...['both','xyz','aces','equal'].map(k=>fmt(total(m,k)))];
  }));
  table('grades',['Grade',focusModel().name,...headers,...refs.map(r=>r.name)],active.map(g=>{
    const v=fit(focusModel(),g);
    return [g,fmt(v),...changes(v,r=>fit(r,g)),...refs.map(r=>fmt(fit(r,g)))];
  }));
}
function landmarks(){
  const units=el('units').value;
  table('landmarks',['Landmark',...names()],Object.keys(fixed.landmarks).map(k=>[k,...shown().map(m=>{
    const v=m.landmarks[k];return fmt(v.nits==null?v.native:v[units]);
  })]));
}
function sensitivity(){
  el('sweep-options').hidden=!selected;el('sensitivity').hidden=!selected;
  if(!selected)return;
  const grade=el('sweep-grade').value;
  table('sensitivity',['Landmark','Step','Native','Nits','Balanced','Chosen grade','Worst grade','Worst change'],
    data.sensitivity.map(r=>{
      const worst=grades.reduce((a,b)=>r.grades[a]>r.grades[b]?a:b);
      return [r.name,r.direction,fmt(r.value),fmt(r.nits),change(r.change),change(r.grades[grade]),worst,change(r.grades[worst])];
    }));
}
function controls(){
  const field=el('field').value, grade=el('grade').value, text=el('filter').value.trim().toLowerCase().replaceAll(' ','_');
  const probes=['rms','probe','cosine'].includes(field);
  el('grade').disabled=probes;el('pressure').disabled=probes;
  el('control-note').textContent=probes?'Synthetic probes are independent of the fitted grade.':
     grade+' · 500 steps. A dot (•) marks an endpoint or blocked edit.';
  const keys=Object.keys(fixed.behavior.responses).filter(k=>k.includes(text)&&
    (probes||!el('pressure').checked||shown().some(m=>['endpoint','near','blocked'].includes(m.fits[grade].travel_status[k]?.status))));
  table('sliders',['Control',...names()],keys.map(k=>[k,...shown().map(m=>{
    const f=m.fits[grade],status=f.travel_status[k],r=m.behavior.responses[k];
    if(field==='probe')return fmt(m.behavior.controls[k]);
    if(field==='rms')return fmt(r.rms);
    if(field==='cosine')return r.neighbor?fmt(r.cosine)+' · '+r.neighbor:'—';
    if(!status)return '—';
    if(field==='status')return status.status;
    if(field==='travel')return status.room.map(pct).join(' / ');
    return fmt(f.controls[k])+(['endpoint','blocked'].includes(status.status)?' •':'');
  })]));
}
function parts(){
  const id=el('population').value,rows=[];
  for(const split of ['holdout','validation']){
    const d=replay.grades[id]?.[split]||replay.totals[split][id];
    for(const [key,label] of [['double','All · float64'],['single','All · float32'],['nonnegative','All channels ≥ 0'],
        ['signed','Any channel < 0'],['below_minus_1e_5','Subset below −0.00001']]){
      rows.push([split,label,pct(d[key].weight),...shown().map(m=>fmt(d[key][m.id]))]);
    }
  }
  table('parts',['Split','AP1','Weight',...names()],rows);
}
function precision(){
  const sample=replay.grades[el('sample').value]||replay,sign=el('sign').value,rows=[],limits=[];
  for(const [key,label] of [['inverse64','float64'],['inverse','float32']]){
    const records=shown().map(m=>sample[key][m.id]).map(r=>sign==='all'?r:r[sign]);
    records.forEach((r,i)=>rows.push([label,names()[i],r.samples.toLocaleString('en-US'),
      ...[r.photo_p99,r.photo_p999,r.supported_max,r.maximum].map(fmt)]));
    for(const t of Object.keys(records[0].thresholds)){
      limits.push([label,t,...records.map(r=>{
        const q=r.thresholds[t];return q.count.toLocaleString('en-US')+' ('+pct(q.photo_fraction)+')';
      })]);
    }
  }
  table('roundtrip',['Open inverse','Layout','Probes','Photo p99','Photo p99.9','Worst with weight','Worst overall'],rows);
  table('thresholds',['Precision','Above threshold',...names()],limits);
}
const svg=el('probe'), cursor=el('cursor'), left=100, width=790;
const colors=['#ffbe76','#7be2c4','#9ab4ff','#ee94cb'];
function draw(tag,attrs,text=''){
  const item=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [k,v] of Object.entries(attrs))item.setAttribute(k,v);
  item.textContent=text;svg.append(item);
}
function legend(){
  el('legend').replaceChildren();
  shown().forEach((m,i)=>{
    const label=add(el('legend'),'label',''), toggle=add(label,'input','');
    toggle.type='checkbox';toggle.checked=true;toggle.onchange=graph;label.style.color=colors[i];add(label,'span',m.name);
  });
}
function graph(){
  const data=shown().map(m=>m.behavior.curves[el('curve').value]), first=data[0];
  const toggles=el('legend').querySelectorAll('input');
  const enabled=data.map((_,i)=>i).filter(i=>toggles[i].checked);
  if(!enabled.length){toggles[0].checked=true;enabled.push(0);}
  const ys=enabled.flatMap(i=>data[i].y), lo=Math.min(...ys), hi=Math.max(...ys);
  const span=hi-lo||1, y=v=>274-230*(v-lo)/span, n=first.x.length-1, x=i=>left+width*i/n;
  cursor.max=n;svg.replaceChildren();
  function label(x,y,text,anchor='middle'){draw('text',{x,y,'text-anchor':anchor,fill:'#cedae8','font-size':14},text);}
  label(12,23,first.y_label,'start');label(left+width/2,325,first.x_label);
  for(let i=0;i<=4;i++){
    const v=lo+span*i/4, j=Math.round(n*i/4);
    draw('line',{x1:left,x2:left+width,y1:y(v),y2:y(v),stroke:'#38495e'});
    label(left-9,y(v)+5,Number(v.toPrecision(4)),'end');label(x(j),297,Number(first.x[j].toPrecision(4)));
  }
  for(const i of [...enabled].reverse())draw('polyline',{points:data[i].y.map((v,j)=>x(j)+','+y(v)).join(' '),
    stroke:colors[i],fill:'none','stroke-width':2.6,'stroke-dasharray':i===0?'none':'6 4'});
  const at=Number(cursor.value);
  draw('line',{x1:x(at),x2:x(at),y1:36,y2:274,stroke:'#dce4ee'});
  for(const i of enabled)draw('circle',{cx:x(at),cy:y(data[i].y[at]),r:4,fill:colors[i]});
  table('values',[first.x_label,...enabled.map(i=>names()[i])],[[fmt(first.x[at]),...enabled.map(i=>fmt(data[i].y[at]))]]);
}
function point(event){
  const u=(event.clientX-svg.getBoundingClientRect().left)*920/svg.getBoundingClientRect().width;
  cursor.value=Math.round((u-left)/width*Number(cursor.max));graph();
}
function refresh(){
  el('focus-note').textContent=selected===null?'No winner · exploratory comparison':
     selected===focusModel().id?'Selected layout':'Selected layout is '+models[selected].name;
  scores();landmarks();controls();parts();precision();legend();graph();
}
for(const [id,[header,rows]] of Object.entries(data.tables))table(id,header,rows);
for(const m of all)add(el('optimizer'),'p',m.optimizer);
for(const key of [...ranking,...references])option('focus',models[key].name,key);
el('focus').value=selected??ranking[0]??references[0];
for(const label of Object.keys(replay.totals.holdout))option('population',label);
el('population').value='balanced';
option('sample','All grades','');
for(const grade of grades)for(const id of ['grade','sweep-grade','population','sample'])option(id,grade);
for(const curve of Object.keys(fixed.behavior.curves))option('curve',curve);
const gamuts=Object.keys(fixed.behavior.gamuts);
table('gamuts',['Layout',...gamuts],all.map(m=>[m.name,...gamuts.map(k=>{
  const g=m.behavior.gamuts[k];return fmt(g.minimum)+' / '+g.negative+' / '+g.chroma_reversals;
})]));
svg.onpointerdown=point;
svg.onpointermove=event=>{if(event.pointerType==='mouse'||event.buttons)point(event);};
cursor.oninput=graph;el('filter').oninput=controls;
for(const [callback,ids] of [[refresh,['focus']],[scores,['metric','split','group']],[landmarks,['units']],
    [sensitivity,['sweep-grade']],[controls,['field','grade','pressure']],[parts,['population']],
    [precision,['sample','sign']],[graph,['curve']]])for(const id of ids)el(id).onchange=callback;
refresh();sensitivity();
</script></html>'''
