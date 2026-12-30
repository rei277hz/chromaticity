"""Offline viewer and Markdown summary for the JMh shadow control study."""
from html import escape
from math import isclose
from pathlib import Path
from statistics import mean, median

from . import ok_report


_TITLE = "JMh shadow controls"
_METRICS = ("tone_unique", "tint_unique", "tone_reach", "tint_reach")
_METHOD = ("Each alternative changes the lower Tone controls, the first Toning pair or both. "
           "The reference uses the rounded JMh landmarks with freshly fitted controls. "
           "All nine grades use the same photographic profile. The screen used two starts of up to "
           "60 steps. Each finalist and the reference used four starts of up to 500 steps.")
_GATES = ("Each grade contributes one percentage change in the photographic 256 holdout mix. "
          "Against the reference, the mean increase must be at most 2% and the worst increase at most 10%. "
          "Active Grade endpoints plus blocked edits cannot increase. Either average uniqueness or "
          "average reach across Tone and Toning must improve by at least one percentage point, "
          "with no decrease in the mean of all four measures. The 512 validation chart and scene "
          "previews are diagnostic.")
_ORDER = ("Within one percentage point of the best passing usability score, prefer fewer Grade "
          "endpoints and blocked edits, fewer Output endpoints, fewer controls, lower mean error "
          "and finally the model ID. A lower error is better.")
_UNIQUE = ("Uniqueness is the fraction of a control’s local response energy left after projecting "
           "out the other measured controls in its family. The lightness group includes Black Level. "
           "Reach is the fraction of nonnegative AP1 shadows, −10 to −3 EV by "
           "input luminance, where the response magnitude reaches 10% of its weighted 99th percentile. "
           "For each measure, take the weakest active lower control per family and fitted grade, "
           "then the median across nine grades. Their four-way average is a proxy for usability. "
           "The result depends on the sampled colors and neighboring controls.")
_OCCUPANCY = ("Interval weights use the absolute J entering each stage and include the final open tail. "
              "Negative AP1 means any negative source channel. Negative J is measured after Linear "
              "or after Black, before Toning. These subsets can overlap. Their percentages use "
              "the full photographic weight of the chosen grade and split.")
_COMPENSATION = ("Move the reference Shadows anchor while keeping the fitted look. Compensation "
                 "sets its a and b to the original linear tint at the proposed height. For an anchor "
                 "moved upward, this preserves the segment from there to Low Midtones. Errors are "
                 "photographic RMS per open linear AP1 channel against the original look on the "
                 "holdout. A missing compensated value means the required pair exceeds its limits.")
_FROZEN = ("Start from the nine original rounded JMh looks. Reset one input or tint pair at a time, "
           "or raise the Shadows anchor with its tint fixed or compensated. The table shows the mean "
           "of the nine percentage changes in error and the largest absolute change. These measurements "
           "use the original sliders without optimization and have no role in selection.")
_SCENES = ("Use the same frame and look to compare each adjustment. The difference panel shows the "
           "absolute change in sRGB code values multiplied by eight and clipped. The statistics use "
           "the full sampled frame before JPEG encoding. Distances are 100 times Euclidean Oklab "
           "distance from the unedited OpenDRT result. Changed means a distance of at least one. "
           "This threshold does not establish visibility or preference. Shadow reach uses the same "
           "−10 to −3 EV band as the chart and a threshold of 10% of the frame’s 99th percentile "
           "of open AP1 changes. A dash indicates an unavailable edit or no supported shadows.")
_PRECISION = ("Both precision checks invert the open Grade after storing the intermediate AP1 result. "
              "Output and OpenDRT are forward only. Errors use the largest absolute channel difference "
              "divided per channel by one plus the absolute source value. The tails cover both charts "
              "including training colors. Counts include zero-weight pixels. Percentiles use the "
              "photographic weights within the indicated group. A missing statistic means no support.")


def _models(report):
    """Match every displayed score and preview to its physical model and grade."""
    models = {m["id"]: m for m in report["models"]}
    ranking, selected = report["ranking"], report["selected"]
    if (len(models) != len(report["models"]) or "current" not in models
            or set(ranking) != models.keys() - {"current"} or len(ranking) != len(models) - 1
            or set(report["comparisons"]) != models.keys()
            or selected is not None and (not ranking or selected != ranking[0]
                                         or not report["comparisons"][selected]["eligible"])):
        raise ValueError("Inconsistent shadow decision")
    replay = report["replay"]
    grades = {k: v["mode"] for k, v in replay["grades"].items()}
    if sorted(grades.values()) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected two open and seven display grades")
    for key, model in models.items():
        fits = model["fits"]
        if (len(fits) != 9 or {r["grade"]: r["mode"] for r in fits} != grades
                or set(model["coverage"]) != grades.keys()
                or set(model["probes"]["coverage"]) != grades.keys()):
            raise ValueError(f"Unmatched grades or coverage in {key}")
        for split in ("holdout", "validation"):
            for fit in fits:
                value = replay["grades"][fit["grade"]][split]["double"][key]
                if not isclose(value, fit["losses"][split]["mix"], rel_tol=1.e-6, abs_tol=1.e-9):
                    raise ValueError(f"Unmatched {key} {split} replay")
    scenes = report["scenes"]
    looks = {r["id"] for r in scenes["looks"]}
    if ({m["id"] for m in scenes["models"]} != models.keys() or scenes["selected"] != selected
            or not scenes["frames"] or len(looks) != len(scenes["looks"]) or not looks):
        raise ValueError("Mismatched or missing shadow scenes")
    expected = {(key, look) for key in models for look in looks}
    for frame in scenes["frames"]:
        rows = frame["rows"]
        if len(rows) != len(expected) or {(r["model"], r["look"]) for r in rows} != expected:
            raise ValueError(f'Missing scene previews in {frame["id"]}')
        for row in rows:
            for edit in row["edits"]:
                path = Path(edit["preview"])
                if path.parts[:1] != ("scenes",) or ".." in path.parts:
                    raise ValueError("Expected a relative preview inside scenes/")
    return {k: models[k] for k in ("current", *ranking)}


def _verdict(report, models):
    key = report["selected"]
    if key is None:
        return "Keep the rounded JMh controls. No alternative passed all selection rules."
    row = report["comparisons"][key]
    return (f'{models[key]["name"]} passed and ranked first. Mean holdout error changed by '
            f'{row["mean"]:+.2f}% and the worst change was {row["worst"]:+.2f}% on {row["worst_grade"]}.')


def _number(x):
    return "—" if x is None else f"{x:.6g}"


def _percent(x):
    return "—" if x is None else f"{100*x:.3g}%" if 0. < abs(x) < .0001 else f"{x:.2%}"


def _ablation(measured):
    labels = {"reset-input": "Reset Low Midtones input", "reset-contrast": "Reset Shadow Contrast",
              "reset-shadows": "Zero Shadows tint", "reset-low-tint": "Zero Low Midtones tint"}
    rows = []
    for key in measured["holdout"]["stats"]:
        if key == "current":
            continue
        label = labels.get(key)
        if label is None:
            position = key.split("-")[0][1:].replace("p", ".")
            label = f"Shadows −{position} EV " + ("compensated" if "-" in key else "fixed")
        cells = []
        for split in ("train", "holdout", "validation"):
            r = measured[split]["stats"][key]
            cells.extend([f'{r["mean"]:+.4g}%', f'{r["largest_abs"]:.4g}%'])
        rows.append([label, *cells])
    return ["Edit", "Mean training Δ", "Max |Δ|", "Mean holdout Δ", "Max |Δ|", "Mean validation Δ", "Max |Δ|"], rows


def _decision(report, models):
    rows = []
    for key, m in models.items():
        r = report["comparisons"][key]
        verdict = ("Reference" if key == "current" else "Selected" if key == report["selected"] else
                   "Eligible" if r["eligible"] else " · ".join(r["reasons"]))
        rows.append([m["name"], verdict, _percent(r["usability"]), f'{r["mean"]:+.2f}%',
                     f'{r["worst"]:+.2f}%', r["worst_grade"], r["grade_hits"], r["blocked"],
                     r["output_hits"], r["near"], m["control_count"]])
    return ["Model", "Decision", "Usability", "Mean Δ", "Worst Δ", "Worst grade", "Grade hits", "Blocked",
            "Output hits", "Near", "Controls"], rows


def _usability(report, models):
    return (["Model", "Tone unique", "Tint unique", "Tone reach", "Tint reach", "Mean"],
            [[m["name"], *(_percent(m["probes"][k]) for k in _METRICS),
              _percent(report["comparisons"][key]["usability"])] for key, m in models.items()])


def _screen(report):
    return (["Model", "Shortlist", "Mean Δ", "Worst Δ", "Grade hits", "Blocked", "Output hits"],
            [[m["name"], "Yes" if m["shortlisted"] else "No", f'{m["mean"]:+.2f}%', f'{m["worst"]:+.2f}%',
              m["grade_hits"], m["blocked"], m["output_hits"]] for m in report["screen"]])


def _scene_totals(report, models):
    scenes = report["scenes"]
    count = len(scenes["frames"]) * len(scenes["looks"])
    values = {}
    for frame in scenes["frames"]:
        for row in frame["rows"]:
            for edit in row["edits"]:
                group = edit["control"], edit["delta"]
                values.setdefault(group, {}).setdefault(row["model"], []).append(edit)
    rows = []
    for (control, delta), responses in sorted(values.items()):
        for key, model in models.items():
            edits = responses.get(key)
            if not edits:
                continue
            reach = [e["reach"] for e in edits if e["reach"] is not None]
            rows.append([f"{control.replace('_', ' ')} {delta:+g}", model["name"], f"{len(edits)} / {count}",
                         _number(median(e["rms"] for e in edits)), _number(median(e["p95"] for e in edits)),
                         _percent(median(e["changed"] for e in edits)), _percent(median(reach) if reach else None)])
    return ["Edit", "Model", "Frame and look pairs", "RMS", "p95", "Changed", "Shadow reach"], rows


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", r"\|").replace("\n", " ") for c in cells) + " |"
    yield line(headers)
    yield "|---|" + "---:|" * (len(headers) - 1)
    yield from map(line, rows)
    yield ""


def _markdown(report, models, tables):
    yield "# " + _TITLE
    yield ""
    yield _verdict(report, models)
    yield ""
    yield _METHOD
    yield ""
    yield _GATES
    yield ""
    yield _ORDER
    yield ""
    yield from _table(*tables["decision"])
    yield "## Control response"
    yield ""
    yield _UNIQUE
    yield ""
    yield from _table(*tables["usability"])
    for m in models.values():
        yield f'- **{m["name"]}** {m["description"]}'
    yield ""
    if "ablation" in tables:
        yield "## Can the original looks be preserved?"
        yield ""
        yield _FROZEN
        yield ""
        yield from _table(*tables["ablation"])
    yield "## Photographic error"
    yield ""
    yield ok_report._SCORING
    yield ""
    yield "Each cell gives the holdout and validation mix, in that order. Balanced scores use the group weighting above."
    yield ""
    names = [m["name"] for m in models.values()]
    rows = []
    for label, group in (("Balanced", "both"), ("Open XYZ", "xyz"), ("Display", "aces")):
        rows.append([label, *(" / ".join(_number(m["totals"][group][s]["mix"])
                                          for s in ("holdout", "validation")) for m in models.values())])
    for grade, fit in report["replay"]["grades"].items():
        rows.append([grade, *(" / ".join(_number(fit[s]["double"][k])
                                         for s in ("holdout", "validation")) for k in models)])
    yield from _table(["Group or grade", *names], rows)
    yield "## Shadow coverage on validation"
    yield ""
    yield _OCCUPANCY
    yield ""
    yield "These columns average the nine grade percentages equally. The first intervals end at the first interior knot."
    yield ""
    rows = []
    for m in models.values():
        coverage = list(m["coverage"].values())
        rows.append([m["name"], *(_percent(mean(g[k] for g in coverage)) for k in (
            "tone_low", "toning_low", "negative_ap1", "negative_linear_j", "negative_toning_j"))])
    yield from _table(["Model", "First Tone", "First Toning", "Negative AP1", "Negative Linear J", "Negative Toning J"], rows)
    yield "## Forward contributions and inverse precision"
    yield ""
    yield ok_report._CONTRIBUTIONS
    yield ""
    replay = report["replay"]
    parts = replay["totals"]["validation"]["balanced"]
    yield from _table(["Validation AP1", "Weight", *names], [
        [label, _percent(parts[k]["weight"]), *(_number(parts[k][m]) for m in models)]
        for label, k in (("All", "double"), ("Nonnegative", "nonnegative"), ("Signed", "signed"),
                         ("Below −0.00001", "below_minus_1e_5"))])
    yield _PRECISION
    yield ""
    rows = []
    for p in ("inverse64", "inverse"):
        for key, m in models.items():
            r = replay[p][key]
            rows.append([m["name"], "64" if p == "inverse64" else "32",
                         *(_number(r[k]) for k in ("photo_p99", "photo_p999", "supported_max", "maximum"))])
    yield from _table(["Model", "Bits", "Photo p99", "Photo p99.9", "Worst supported", "Worst overall"], rows)
    yield "## Scene review"
    yield ""
    yield report["scenes"]["method"]
    yield ""
    yield _SCENES
    yield ""
    yield "Each statistic is the median over available frame and look pairs. Reach excludes pairs without supported shadows. The sets can differ when a control reaches its limit."
    yield ""
    yield from _table(*_scene_totals(report, models))
    yield "Open [the viewer](index.html#scenes) with its adjacent scenes folder for matched images and response plots."
    yield ""
    yield "## Initial screen"
    yield ""
    yield from _table(*tables["screen"])
    yield "## Full fit convergence"
    yield ""
    for m in models.values():
        yield "- " + ok_report._optimizer_notes(m, None)
    yield ""
    yield ok_report._LIMITS
    yield ""


def write(outdir, report):
    models = _models(report)
    tables = dict(decision=_decision(report, models), usability=_usability(report, models), screen=_screen(report))
    if "ablation" in report:
        tables["ablation"] = _ablation(report["ablation"])
    labels = dict(title=_TITLE, verdict=_verdict(report, models), method=_METHOD, gates=_GATES,
                  order=_ORDER, unique=_UNIQUE, occupancy=_OCCUPANCY, compensation=_COMPENSATION,
                  scenes=_SCENES, source=report["scenes"]["method"], precision=_PRECISION,
                  scoring=ok_report._SCORING, limits=ok_report._LIMITS, frozen=_FROZEN)
    summary = "\n".join(_markdown(report, models, tables))
    compact = {}
    for key, m in models.items():
        fits = {f["grade"]: {k: f[k] for k in ("mode", "controls", "travel_status", "losses")} for f in m["fits"]}
        compact[key] = dict(name=m["name"], description=m["description"], landmarks=m["landmarks"],
                            fits=fits, totals=m["totals"], probes=m["probes"], coverage=m["coverage"],
                            convergence=ok_report._optimizer_notes(m, None))
    data = dict(models=compact, selected=report["selected"], ranking=report["ranking"],
                scenes=report["scenes"], tables=tables, replay=report["replay"])
    page = _PAGE
    for key, value in labels.items():
        page = page.replace("@" + key + "@", escape(value))
    page = page.replace("@data@", ok_report._embedded(data))
    folder = Path(outdir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.md").write_text(summary, encoding="utf-8")
    (folder / "index.html").write_text(page, encoding="utf-8")


_PAGE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>@title@</title>
<style>
:root{color-scheme:dark;--bg:#101317;--panel:#191e23;--line:#343c46;--text:#f2f2ef;
--soft:#b6c0ca;--ref:#8cd4ce;--alt:#ffbe7a;--mast:#20272f}
*{box-sizing:border-box}
body{margin:0 auto;max-width:1480px;padding:2rem clamp(14px,4.6vw,80px) 6rem;background:var(--bg);color:var(--text);
font:15px/1.53 system-ui,sans-serif;font-variant-numeric:tabular-nums}
small,.eyebrow{font-size:.77rem;letter-spacing:.14em;text-transform:uppercase;color:var(--soft)}
header{display:grid;grid-template-columns:1fr 1fr;gap:2rem;align-items:end;padding-block:1.55rem}
h1,h2,h3{line-height:1.13;margin:.45rem 0;font-weight:600;letter-spacing:-.03em}
h1{font-size:clamp(2rem,4.5vw,4.8rem)}h2{font-size:clamp(1.5rem,2.4vw,2.2rem)}
h3{font-size:1.16rem;margin:1.5rem 0 .65rem}
p{color:var(--soft);max-width:100ch;margin:.7rem 0}#verdict{font-size:1.14rem;color:var(--alt);line-height:1.42}
a{color:var(--ref);text-underline-offset:.25rem}
section{padding:1.7rem 0 .6rem;scroll-margin-top:5rem;border-top:1px solid var(--line);margin-top:2rem}
nav,.row,.pair{display:flex;flex-wrap:wrap;gap:.7rem 1rem;align-items:center;margin:.9rem 0}
.pair{display:grid;grid-template-columns:1fr 1fr;align-items:start}
.pair>div{min-width:0}nav{margin:0;padding:1rem 0;border-top:1px solid var(--line)}
label{display:flex;flex-wrap:wrap;align-items:center;gap:.45rem;color:var(--soft);max-width:100%;font-size:.875rem}
button,select,input{font:inherit;color:var(--text);border-radius:6px;border:1px solid #49515d;min-height:36px;
background:var(--panel);padding:.38rem .55rem;max-width:100%;accent-color:var(--alt)}button,select{cursor:pointer}
input[type=range]{width:100%;padding:0;cursor:crosshair;margin:0}button:hover,select:hover{border-color:var(--alt)}
:focus-visible{outline:2px solid var(--alt);outline-offset:3px}
#picker{position:sticky;top:0;z-index:5;background:var(--bg);padding:.75rem 0;border-block:1px solid var(--line)}
#focus{border-color:var(--alt)}#focus-note{font-size:.86rem;color:var(--soft)}
.ref,.alt{color:var(--ref)}.alt{color:var(--alt)}
.panel{overflow:auto;max-height:68vh;border:1px solid var(--line);border-radius:8px;margin:.7rem 0;
background:var(--panel);overscroll-behavior-inline:contain}
table{width:100%;font-size:.84rem;white-space:nowrap;border-spacing:0}
th,td{padding:.62rem .8rem;text-align:right}td{border-top:1px solid var(--line)}
th{font-weight:550;position:sticky;top:0;background:var(--mast);color:var(--soft);z-index:2}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:var(--mast)}
th:first-child{z-index:3}
tr:hover td{background:#26303b}tr.active td{color:var(--alt);background:#30271f}
#decision td:nth-child(2){min-width:9rem;max-width:24rem;white-space:normal;text-align:left}
#decision button,#all-frames button{color:inherit;text-align:left;border:0;background:none;text-decoration:underline;
text-underline-offset:.25rem;padding:0;min-height:0}
details{border-block-start:1px solid var(--line);padding:.7rem 0}summary{cursor:pointer}
.card{background:var(--panel);border-radius:9px;padding:1rem;border:1px solid var(--line)}
.card h3{margin:.25rem 0 .5rem}.card p{margin-bottom:0}
#graph{display:block;width:100%;touch-action:pan-y;cursor:crosshair}
#line-readout{display:flex;justify-content:space-between;gap:.6rem;flex-wrap:wrap;font-size:.93rem}
#frames{display:grid;gap:1.4rem;margin:1rem 0}
figure{margin:0;min-width:0}figcaption{font-size:1rem;font-weight:600;margin:.3rem 0}
.columns{display:grid;grid-template-columns:repeat(3,1fr);font-size:.85rem;color:var(--soft);text-align:center;padding:.5rem 0}
.preview{display:flex;position:relative;overflow:hidden;background:#08090b;border-radius:4px}
.preview img{display:block;width:100%;height:auto;max-width:none;flex:none}
.preview img.half{position:absolute;top:0;left:0}
.preview img.bottom{top:-100%}
.preview img.one{width:300%}
#frames.compact .columns{display:none}#frames.compact{grid-template-columns:1fr 1fr}
#frames .missing{background:var(--panel);padding:1rem;color:var(--soft)}
#scene-note,#plot-note{font-size:.9rem}
#dots{display:flex;flex-wrap:wrap;gap:.35rem}
#dots button{min-width:2.1rem;min-height:2.1rem;padding:.2rem .4rem;font-size:.78rem}
#dots [aria-current=true]{border-color:var(--alt);color:var(--alt)}
#scene-meta{overflow-wrap:anywhere}
@media(max-width:780px){
body{padding-top:.6rem}header,.pair,#frames.compact{grid-template-columns:1fr;gap:.6rem}
header{padding:.65rem 0}nav{gap:.65rem}#picker{position:static}section{scroll-margin-top:0}
th,td{padding:.52rem .6rem}td:first-child,th:first-child{position:static}
.card{padding:.65rem}input[type=range]{min-height:30px}
#curve{max-width:calc(100vw - 3rem)}
}
</style>
<header><div><small>Perceptual Grade &nbsp; / &nbsp; LUT fit</small><h1>@title@</h1></div>
<div id="verdict">@verdict@</div></header>
<nav><a href="#selection">Decision</a><a href="#curves">Response</a><a href="#scenes">Scenes</a>
<a href="#fit">Fit errors</a><a href="#coverage">Coverage</a><a href="#controls">Settings</a>
<a href="#precision">Precision</a><a href="#screening">Screen</a></nav>
<div class="row" id="picker"><label>Compare with rounded JMh<select id="focus"></select></label>
<span id="focus-note"></span></div>
<section id="selection"><small>01 &nbsp; / &nbsp; Nine grades</small><h2>Which controls qualify?</h2>
<p>@method@</p><p>@gates@</p>
<div id="decision" class="panel"></div>
<p>@order@</p>
<div class="pair" id="descriptions"></div>
<h3>What each control adds</h3><p>@unique@</p>
<div id="usability" class="panel"></div></section>
<section id="curves"><small>02 &nbsp; / &nbsp; Interactive probes</small><h2>Shadow response</h2>
<p>The Tone curves use native J. The luminance sweeps show the open AP1 output with Y = 1 at 203 nits.
The three input rays in linear AP1 are neutral (1, 1, 1), blue (0.15, 0.3, 1) and signed blue (−0.24, −0.1, 1).
For tint, the first active pair may differ between models.</p>
<div class="row"><label>Look<select id="look"></select></label><label>Curve<select id="curve"></select></label>
<label>Horizontal range<select id="zoom"><option value="all">Full</option><option value="low">Shadows</option></select></label></div>
<div class="card"><div class="row" id="legend"></div>
<svg id="graph" role="img" aria-label="Response by model"></svg>
<input type="range" id="crosshair" min="0" max="1000" value="200" aria-label="Probe coordinate">
<div id="line-readout"></div></div>
<p id="plot-note">Move across the graph or use the slider. Readouts interpolate between the measured samples.
Lower peak is the highest absolute curvature between black and Midtones. Curvature uses White = 1.</p>
<div class="panel" id="geometry"></div>
<h3>Local derivatives</h3>
<p>RMS is the change per physical unit in native JMh for each stage and linear AP1 through the open Grade.
A cosine near ±1 indicates similar or opposite local edits. Reach uses nonnegative shadows.</p>
<div class="row"><label>Stage<select id="stage"><option value="grade">Open Grade</option>
<option value="tone">Tone</option><option value="black">Through Black</option>
<option value="toning">Through Toning</option></select></label></div>
<div id="derivatives" class="panel"></div>
<details><summary>Can a tint adjustment compensate for moving the Shadows anchor?</summary>
<p>@compensation@</p><div class="row"><label>Proposed position<select id="compensation"></select></label></div>
<div id="comp-table" class="panel"></div></details>
<div id="original" hidden><h3>Can the original looks be preserved?</h3>
<p>@frozen@</p><div id="ablation" class="panel"></div></div></section>
<section id="scenes"><small>03 &nbsp; / &nbsp; Real EXRs</small><h2>Inspect the same change in a scene</h2>
<p>@source@</p>
<div class="row"><button id="prev" aria-label="Previous frame">←</button><label>Frame<select id="scene"></select></label>
<button id="next" aria-label="Next frame">→</button><label>Look<select id="scene-look"></select></label></div>
<div id="dots"></div>
<div class="row"><label>Adjustment<select id="edit"></select></label>
<label>Area<select id="area"><option value="full">Whole frame</option><option value="crop">Shadow crop</option>
<option value="all">Frame and crop</option></select></label>
<label>View<select id="view"><option value="all">Before / after / difference</option>
<option value="0">Before</option><option value="1">After</option><option value="2">Difference ×8</option></select></label></div>
<p id="scene-meta"></p>
<div id="frames"></div><p id="scene-note">@scenes@</p><div id="scene-stats" class="panel"></div>
<details><summary>Same adjustment across all frames</summary>
<p>Choose a frame name to inspect it. Each measurement compares the edited image to the same model’s starting point.</p>
<div id="all-frames" class="panel"></div></details>
<details><summary>Scene coverage</summary>
<p>Tone measures |J| entering Tone up to its Low Midtones input. Toning measures |J| after Black up to
the Shadows and Low Midtones knots. A dash means the knot is absent. Signed marks a negative input channel.</p>
<div id="scene-coverage" class="panel"></div></details></section>
<section id="fit"><small>04 &nbsp; / &nbsp; Paired scores</small><h2>Fit errors</h2>
<p>@scoring@ Balanced scores compare the group means. The selection rule averages the nine individual
percentage changes. Negative changes indicate lower error. Uniform splits reuse the fitted settings.</p>
<div class="row"><label>Split<select id="split"><option value="holdout">256 holdout</option>
<option value="validation">512 validation</option><option value="train">256 training</option>
<option value="uniform_holdout">Uniform holdout</option><option value="uniform_validation">Uniform validation</option></select></label>
<label>Metric<select id="metric"><option value="mix">Mix</option><option value="cam">modCAM16-UCS</option>
<option value="oklch">Oklab</option><option value="oklch-plus">Oklch+</option></select></label></div>
<div class="panel" id="totals"></div><div class="panel" id="grades"></div></section>
<section id="coverage"><small>05 &nbsp; / &nbsp; Photographic weight</small><h2>Which colors reach these controls?</h2>
<p>@occupancy@</p>
<div class="row"><label>Split<select id="mass-split"><option value="validation">Validation</option>
<option value="holdout">Holdout</option></select></label><label>Grade<select id="mass-grade"></select></label>
<label>Stage<select id="mass-stage"><option value="tone">Tone</option><option value="toning">Toning</option></select></label></div>
<div id="fractions" class="panel"></div><div id="intervals" class="panel"></div>
<h3>Signed AP1 contribution to mixed error</h3>
<p>Nonnegative and signed contributions include their share of the total mass and add to the full score.
The subset below −0.00001 separates clearly negative values from numbers close to zero.</p>
<div class="panel" id="signed"></div></section>
<section id="controls"><small>06 &nbsp; / &nbsp; Model details</small><h2>Landmarks and fitted settings</h2>
<div id="landmarks" class="panel"></div>
<div class="row"><label>Grade<select id="grade"></select></label>
<label>Filter<input id="filter" type="search" placeholder="e.g. low midtones"></label>
<label><input type="checkbox" id="limits">Only near a limit, blocked or at endpoint</label></div>
<p>Remaining travel is shown as lower and upper percentages of physical slider range. Near marks 5% or
less left in either direction. Default endpoints and inactive controls are counted separately.</p>
<div id="sliders" class="panel"></div><details><summary>Convergence and slider limits</summary>
<p>Reaching the iteration limit leaves convergence unconfirmed.</p><div id="convergence"></div></details></section>
<section id="precision"><small>07 &nbsp; / &nbsp; Numerical checks</small><h2>Signed open round trips</h2>
<p>@precision@</p>
<div class="row"><label>Grade<select id="precision-grade"></select></label>
<label>Source AP1<select id="sign"><option value="all">All samples</option><option value="nonnegative">All channels ≥ 0</option>
<option value="signed">Any channel &lt; 0</option></select></label></div>
<div id="errors" class="panel"></div><div id="thresholds" class="panel"></div></section>
<section id="screening"><small>08 &nbsp; / &nbsp; All variants</small><h2>Initial screen</h2>
<p>Two starts of up to 60 steps per grade. These short fits determine which alternatives receive the longer comparison.</p>
<div id="screen" class="panel"></div><p>@limits@</p></section>
<script id="data" type="application/json">@data@</script>
<script>
"use strict";
const get=id=>document.getElementById(id), value=id=>get(id).value;
const {models,selected,ranking,tables,scenes,replay}=JSON.parse(get('data').textContent);
const base=models.current, keys=['current',...ranking], grades=Object.keys(base.fits);
const shown=()=>[...new Set(['current',value('focus')])];
const names=()=>shown().map(k=>models[k].name);
const fmt=x=>x==null?'—':Number.isFinite(x)?Number(x.toPrecision(6)).toString():String(x);
const pct=x=>x==null?'—':(x!==0&&Math.abs(x)<.0001?(x*100).toPrecision(3):(x*100).toFixed(2))+'%';
const delta=(x,y)=>y?(x>y?'+':'')+(100*(x/y-1)).toFixed(3)+'%':'—';
const union=rows=>[...new Set(rows.flatMap(r=>Object.keys(r)))];
const human=k=>k.replaceAll('_',' ');
function add(parent,tag,text=''){
  const node=document.createElement(tag);node.textContent=text;parent.append(node);return node;
}
function option(id,key,title=key){add(get(id),'option',title).value=key;}
function table(id,header,rows){
  const panel=get(id);panel.replaceChildren();
  const t=add(panel,'table'),head=t.createTHead().insertRow(),body=t.createTBody();
  for(const column of header)add(head,'th',column);
  for(const row of rows){
    const tr=body.insertRow();
    for(const text of row)add(tr,'td',text??'—');
  }
  return body;
}
function chooseFocus(key){
  get('focus').value=key;refresh();
}
function overview(){
  get('focus-note').textContent=selected?'Selected · '+models[selected].name:'No alternative qualified';
  get('descriptions').replaceChildren();
  shown().forEach((key,i)=>{
    const card=add(get('descriptions'),'div');card.className='card';
    add(card,'small',i?'Comparison':'Reference');
    add(card,'h3',models[key].name).className=i?'alt':'ref';
    add(card,'p',models[key].description);
  });
  const body=table('decision',...tables.decision);
  keys.forEach((key,i)=>{
    const row=body.rows[i];
    if(key===value('focus'))row.className='active';
    if(key!=='current'){
      row.cells[0].replaceChildren();
      add(row.cells[0],'button',models[key].name).onclick=()=>chooseFocus(key);
    }
  });
  table('landmarks',['Position',...names()],union(shown().map(k=>models[k].landmarks)).map(label=>
    [label,...shown().map(k=>fmt(models[k].landmarks[label]))]));
}
function scores(){
  const metric=value('metric'),split=value('split');
  const fit=(k,g)=>models[k].fits[g].losses[split][metric];
  function total(k,group){
    if(group==='equal')return grades.reduce((a,g)=>a+fit(k,g),0)/grades.length;
    return models[k].totals[group][split][metric];
  }
  table('totals',['Model','Balanced','Δ balanced','Open XYZ','Display','Equal grades'],keys.map(k=>
    [models[k].name,fmt(total(k,'both')),delta(total(k,'both'),total('current','both')),
     ...['xyz','aces','equal'].map(group=>fmt(total(k,group)))]));
  table('grades',['Grade','View',...names(),'Δ vs reference'],grades.map(g=>[
    g,base.fits[g].mode==='xyz'?'Open XYZ':'Display',...shown().map(k=>fmt(fit(k,g))),
    delta(fit(value('focus'),g),fit('current',g))]));
}
function controls(){
  const grade=value('grade'),fits=shown().map(k=>models[k].fits[grade]);
  const filter=value('filter').toLowerCase().trim().replaceAll(' ','_');
  const relevant=key=>!get('limits').checked||
    fits.some(f=>['endpoint','blocked','near'].includes(f.travel_status[key]?.status));
  table('sliders',['Control',...names().flatMap(n=>[n,'Room ↓ / ↑','Status'])],
    union(fits.map(f=>f.controls)).filter(k=>k.includes(filter)&&relevant(k)).map(k=>[
      human(k),...fits.flatMap(f=>{
        const row=f.travel_status[k];
        return [fmt(f.controls[k]),row?row.room.map(pct).join(' / '):'—',row?.status];
      })]));
}
function coverage(){
  const split=value('mass-split'),grade=value('mass-grade'),stage=value('mass-stage');
  const groups=shown().map(k=>(split==='validation'?models[k].coverage:models[k].probes.coverage)[grade]);
  table('fractions',['Model','First Tone','First Toning','Negative AP1','Negative Linear J','Negative Toning J'],
    groups.map((r,i)=>[names()[i],...[r.tone_low,r.toning_low,r.negative_ap1,r.negative_linear_j,r.negative_toning_j].map(pct)]));
  table('intervals',['Model','Lower |J|','Upper |J|','Weight','Negative AP1','Negative Linear J','Negative Toning J'],
    groups.flatMap((r,i)=>r.intervals[stage].map(p=>[names()[i],fmt(p.low),p.high==null?'Open tail':fmt(p.high),
      ...[p.weight,p.negative_ap1,p.negative_linear_j,p.negative_toning_j].map(pct)])));
  const part=replay.grades[grade][split];
  table('signed',['Source group','Weight',...names()],[['double','All · float64'],['single','All · float32'],
    ['nonnegative','All channels ≥ 0'],['signed','Any channel < 0'],['below_minus_1e_5','Below −0.00001']].map(([key,title])=>
      [title,pct(part[key].weight),...shown().map(k=>fmt(part[key][k]))]));
}
function precision(){
  const group=replay.grades[value('precision-grade')]||replay,sign=value('sign'),rows=[],counts=[];
  for(const [key,bits] of [['inverse64',64],['inverse',32]]){
    const stats=shown().map(k=>sign==='all'?group[key][k]:group[key][k][sign]);
    stats.forEach((r,i)=>rows.push([names()[i],bits,r.samples.toLocaleString('en-US'),
      ...[r.photo_p99,r.photo_p999,r.supported_max,r.maximum].map(fmt)]));
    for(const t of Object.keys(stats[0].thresholds))counts.push([bits,t,...stats.map(r=>{
      const a=r.thresholds[t];return a.count.toLocaleString('en-US')+' · '+pct(a.photo_fraction);
    })]);
  }
  table('errors',['Model','Bits','Pixels','Photo p99','Photo p99.9','Worst supported','Worst overall'],rows);
  table('thresholds',['Bits','Above error',...names().map(n=>n+' · pixels and weight')],counts);
}
function interpolate(series,x){
  const first=series.x.findIndex(a=>a>=x);
  if(first<0||x<series.x[0])return null;
  if(!first||series.x[first]===x)return series.y[first];
  const a=first-1,ratio=(x-series.x[a])/(series.x[first]-series.x[a]);
  return series.y[a]+ratio*(series.y[first]-series.y[a]);
}
function graph(looks){
  const svg=get('graph'),curve=value('curve'),data=looks.map(p=>p.curves[curve]);
  svg.replaceChildren();get('legend').replaceChildren();
  const narrow=svg.clientWidth<600,W=narrow?390:980,H=narrow?294:352,left=76,right=W-28,top=46,bottom=H-62;
  svg.setAttribute('viewBox','0 0 '+W+' '+H);
  function draw(tag,attrs,text){
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
    if(text!=null)node.textContent=text;
    svg.append(node);
    return node;
  }
  const label=(x,y,text,align='middle')=>draw('text',{x,y,fill:'var(--soft)','font-size':14,'text-anchor':align},text);
  const line=(x1,y1,x2,y2,stroke='var(--line)')=>draw('line',{x1,y1,x2,y2,stroke});
  const allX=data.flatMap(c=>c.x);
  let minX=Math.min(...allX),maxX=Math.max(...allX);
  if(value('zoom')==='low'){
    if(curve==='tint'){minX=-25;maxX=25;}
    else if(minX<0)maxX=-3;
    else maxX=25;
  }
  const visible=data.map(c=>{
    const points=c.x.flatMap((x,i)=>x>=minX&&x<=maxX?[[x,c.y[i]]]:[]);
    for(const x of [minX,maxX]){
      const y=interpolate(c,x);
      if(y!=null&&!c.x.includes(x))points[x===minX?'unshift':'push']([x,y]);
    }
    return points;
  });
  const ys=visible.flatMap(points=>points.map(a=>a[1]));
  const minY=Math.min(...ys),maxY=Math.max(...ys);
  const pad=.06*(maxY-minY||1);
  const X=x=>left+(right-left)*(x-minX)/(maxX-minX);
  const Y=y=>bottom-(bottom-top)*(y-minY+pad)/(maxY-minY+2*pad);
  const axis=x=>Number(x.toPrecision(3)).toString();
  const ticks=narrow?4:8;
  for(let i=0;i<=ticks;i++){
    const x=minX+(maxX-minX)*i/ticks;
    line(X(x),top,X(x),bottom);label(X(x),bottom+22,axis(x));
  }
  for(let i=0;i<=4;i++){
    const y=minY-pad+(maxY-minY+2*pad)*i/4;
    line(left,Y(y),right,Y(y));label(left-9,Y(y)+5,axis(y),'end');
  }
  if(minY<0&&maxY>0)line(left,Y(0),right,Y(0),'#82909c');
  label(left,25,data[0].y_label,'start');label((left+right)/2,H-9,data[0].x_label);
  visible.forEach((points,i)=>{
    const attrs={points:points.map(p=>[X(p[0]),Y(p[1])].join(',')).join(' '),
      fill:'none',stroke:i?'var(--alt)':'var(--ref)','stroke-width':2.5,'stroke-linejoin':'round'};
    if(i)attrs['stroke-dasharray']='7 4';
    draw('polyline',attrs);
    add(get('legend'),'span',(i?'╌╌  ':'━━  ')+names()[i]).className=i?'alt':'ref';
  });
  const cursor=line(0,top,0,bottom,'var(--soft)');
  const dots=data.map((c,i)=>draw('circle',{r:4.5,stroke:'var(--panel)',fill:i?'var(--alt)':'var(--ref)'}));
  function readout(){
    const x=minX+(maxX-minX)*Number(value('crosshair'))/1000,panel=get('line-readout');
    cursor.setAttribute('x1',X(x));cursor.setAttribute('x2',X(x));
    panel.replaceChildren();
    add(panel,'span',data[0].x_label+' · '+fmt(x));
    data.forEach((c,i)=>{
      const y=interpolate(c,x),dot=dots[i];
      dot.style.display=y===null?'none':'';
      if(y!==null){dot.setAttribute('cx',X(x));dot.setAttribute('cy',Y(y));}
      add(panel,'span',names()[i]+' · '+fmt(y)).className=i?'alt':'ref';
    });
  }
  svg.onpointermove=svg.onpointerdown=e=>{
    const x=(e.clientX-svg.getBoundingClientRect().left)*W/svg.clientWidth;
    get('crosshair').value=1000*(x-left)/(right-left);readout();
  };
  get('crosshair').oninput=readout;readout();
}
function diagnostics(){
  const looks=shown().map(k=>models[k].probes.looks[value('look')]);
  graph(looks);
  table('geometry',['Model','Peak curvature','At input J','Lower peak','Min slope','Max slope','Input J knots','Output J knots'],
    looks.map(({geometry:g},i)=>[names()[i],...[g.peak_curvature,g.peak_input_j,g.low_peak_curvature,
      g.minimum_slope,g.maximum_slope].map(fmt),g.source.map(fmt).join(' · '),g.target.map(fmt).join(' · ')]));
  const stats=looks.map(p=>p.derivatives[value('stage')]);
  table('derivatives',['Control','Model','RMS','Unique','Reach','Closest control','Cosine'],
    union(stats).flatMap(name=>stats.flatMap((s,i)=>{
      const r=s[name];
      return r?[[human(name),names()[i],fmt(r.rms),pct(r.unique),pct(r.reach),r.neighbor?human(r.neighbor):'—',
        fmt(r.cosine)]]:[];
    })));
}
function compensation(){
  const rows=base.probes.compensation[value('compensation')];
  table('comp-table',['Grade','Fixed RMS','Compensated RMS','Required a','Required b','Inside limits'],grades.map(g=>{
    const r=rows[g];return [g,fmt(r.fixed_rms),fmt(r.compensated_rms),...r.pair.map(fmt),r.reachable?'Yes':'No'];
  }));
}
const frame=()=>scenes.frames[get('scene').selectedIndex];
const sceneRows=(f=frame())=>shown().map(k=>f.rows.find(r=>r.model===k&&r.look===value('scene-look')));
const editID=e=>e.control+'|'+e.delta;
const editName=e=>human(e.control)+' '+(e.delta>0?'+':'')+e.delta;
function tile(figure,edit){
  if(!edit){
    add(figure,'div','This exact edit is unavailable for this model and look.').className='missing';
    return;
  }
  const area=value('area'),view=value('view'),one=view!=='all',half=area!=='all';
  const columns=add(figure,'div');columns.className='columns';
  for(const name of ['Before','After','Difference ×8'])add(columns,'span',name);
  const box=add(figure,'div'),img=new Image();
  box.className='preview';box.textContent='Loading…';
  img.alt=figure.querySelector('figcaption').textContent+' · '+editName(edit)+' · '+
    get('area').selectedOptions[0].text+' · '+get('view').selectedOptions[0].text;
  img.onerror=()=>{box.className='missing';box.textContent='Cannot open '+edit.preview+'. Check the adjacent scenes folder.'};
  img.onload=()=>{
    if(!img.naturalWidth||img.naturalWidth%3||img.naturalHeight%2){img.onerror();return;}
    const width=img.naturalWidth/(one?3:1),height=img.naturalHeight/(half?2:1);
    box.style.aspectRatio=width+'/'+height;
    if(half||one)img.classList.add('half');
    if(area==='crop')img.classList.add('bottom');
    if(one){img.classList.add('one');img.style.left=(-100*Number(view))+'%';}
    box.replaceChildren(img);
  };
  img.src=edit.preview;
}
function previews(){
  const panels=get('frames');panels.replaceChildren();
  panels.classList.toggle('compact',value('view')!=='all');
  const chosen=row=>row.edits.find(e=>editID(e)===value('edit'));
  const results=sceneRows().map((row,i)=>{
    const edit=chosen(row);
    const figure=add(panels,'figure');
    add(figure,'figcaption',names()[i]).className=i?'alt':'ref';
    tile(figure,edit);
    return [names()[i],...[edit?.rms,edit?.p95].map(fmt),pct(edit?.changed),pct(edit?.reach),row.coverage.shadow_samples];
  });
  table('scene-stats',['Model','RMS','p95','Changed','Shadow reach','Shadow samples'],results);
  const body=table('all-frames',['Frame',...names().flatMap(n=>[n+' · RMS','Changed','Shadow reach'])],
    scenes.frames.map(f=>[f.title,...sceneRows(f).map(chosen).flatMap(e=>[fmt(e?.rms),pct(e?.changed),pct(e?.reach)])]));
  scenes.frames.forEach((f,i)=>{
    const row=body.rows[i],cell=row.cells[0];cell.replaceChildren();
    add(cell,'button',f.title).onclick=()=>{move(i);get('frames').scrollIntoView({block:'center'});};
    if(f===frame())row.className='active';
  });
}
function gallery(){
  const rows=sceneRows(),f=frame(),[x,y,w,h]=f.crop;
  const prev=value('edit');
  get('edit').replaceChildren();
  const edits=new Map(rows.flatMap(r=>r.edits.map(e=>[editID(e),e])));
  const common=id=>rows.every(r=>r.edits.some(t=>editID(t)===id));
  for(const [id,e] of [...edits].sort(([a],[b])=>common(b)-common(a)))
    option('edit',id,editName(e)+(common(id)?'':' · one model'));
  if(edits.has(prev))get('edit').value=prev;
  const index=get('scene').selectedIndex;
  [...get('dots').children].forEach((btn,i)=>btn.setAttribute('aria-current',String(i===index)));
  get('prev').disabled=index===0;get('next').disabled=index===scenes.frames.length-1;
  get('scene-meta').textContent=[f.source,f.cohort,f.width+' × '+f.height,'crop '+w+' × '+h+' at ('+x+', '+y+')',
    f.samples.toLocaleString('en-US')+' samples'].join(' · ');
  table('scene-coverage',['Model','Tone J','Below Tone','Shadows J','Below Shadows','Low J','Below Low',
    'Signed AP1','Negative Linear J','Negative pre-Toning J'],rows.map(({coverage:c},i)=>
      [names()[i],fmt(c.tone_j),pct(c.below_tone),fmt(c.tint_j),pct(c.below_tint),fmt(c.low_j),pct(c.below_low),
       pct(c.signed),pct(c.negative_linear_j),pct(c.negative_j)]));
  previews();
}
function move(index){
  get('scene').selectedIndex=index;gallery();
}
function refresh(){
  overview();scores();controls();coverage();precision();diagnostics();gallery();
}
function on(ids,fn){
  for(const id of ids.split(' '))get(id).onchange=fn;
}
for(const k of ranking.length?ranking:['current'])option('focus',k,models[k].name);
get('focus').value=selected??ranking[0]??'current';
option('precision-grade','','All grades');
for(const g of grades)for(const id of ['grade','precision-grade','mass-grade'])option(id,g);
for(const k of ['mixed','reset',...grades])option('look',k,k==='mixed'?'Mixed grade':k==='reset'?'Reset':k);
for(const [k,c] of Object.entries(base.probes.looks.reset.curves))option('curve',k,c.title);
get('curve').value='tone';
for(const k of Object.keys(base.probes.compensation))option('compensation',k,'−'+k.slice(1).replace('p','.')+' EV');
for(const look of scenes.looks)option('scene-look',look.id,look.name);
scenes.frames.forEach((f,i)=>{
  option('scene',f.id,(i+1)+' · '+f.title);
  const btn=add(get('dots'),'button',i+1);btn.title=f.title;btn.onclick=()=>move(i);
});
get('prev').onclick=()=>move(get('scene').selectedIndex-1);
get('next').onclick=()=>move(get('scene').selectedIndex+1);
on('focus',refresh);on('metric split',scores);on('grade limits',controls);
get('filter').oninput=controls;on('mass-split mass-stage mass-grade',coverage);
on('precision-grade sign',precision);on('look stage curve zoom',diagnostics);
on('compensation',compensation);on('scene scene-look',gallery);on('edit view area',previews);
for(const id of ['screen','usability'])table(id,...tables[id]);
if(tables.ablation){get('original').hidden=false;table('ablation',...tables.ablation);}
for(const k of keys)add(get('convergence'),'p',models[k].convergence);
compensation();refresh();
window.addEventListener('resize',diagnostics);
</script></html>'''
