"""Offline control inspection on two real photographs, synthetic ramps and every selected fit."""
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from . import aces, alt_order_knots, b02_color, b02_model, b02_tone, b06_appearance
from . import b06_model, f9_model, generate_photo_weights as weights, linear, stages


# Use the same demanding grade for every model, independent of the results.
_GRADE = "evm2-rgc-5219-evp2-rgc-2383fix"
_WIDTH, _HEIGHT = 216, 144
_ROLES = ("ergonomic", "best", "simpler", "baseline", "reference")


def _crop(channels, x, y, block, height):
    """Average pixels in scene light before applying the Grade."""
    def average(channel):
        crop = channel[y:y + block * height, x:x + block * _WIDTH]
        return crop.reshape(height, block, _WIDTH, block).mean(axis=(1, 3), dtype=np.float64)

    return np.stack([average(c) for c in channels], axis=-1)


def _photo(path, detail=None):
    """Use the largest integer box filter that fits a 3:2 center crop."""
    channels = weights._read_rgb(path)
    h, w = channels[0].shape
    block = min(w // _WIDTH, h // _HEIGHT)
    if block < 1:
        raise ValueError(f"Small preview source {path}")
    x, y = (w - block * _WIDTH) // 2, (h - block * _HEIGHT) // 2
    thumbnail = _crop(channels, x, y, block, _HEIGHT)
    if detail is None:
        return thumbnail
    return np.vstack([thumbnail, detail(channels, thumbnail, x, y, block)])


def _scene(folder, *, detail=None):
    pair = weights.photo_paths(folder)
    if len(pair) != 2:
        raise ValueError("Preview needs two different EXRs")
    photos = np.hstack([_photo(path, detail) for path in pair])
    # Render each ramp once. Repeat its rows after grading so the strip stays legible.
    levels = .18 * np.exp2(np.linspace(-10., 6., 2 * _WIDTH))
    colors = np.r_[np.ones((1, 3)), .12 + .88 * np.eye(3)]
    ramps = colors[:, None, :] * levels[None, :, None]
    scene = np.vstack((photos, ramps)).reshape(-1, 3) @ (linear.XYZ_D65_TO_AP1 @ weights.REC2020_TO_XYZ).T
    if not np.isfinite(scene).all():
        raise ValueError("Nonfinite preview input")
    return jnp.asarray(scene), [p.name for p in pair]


def _jpeg(rgb, *, quality=92, subsampling=0):
    """The numerical audit and plots never read these 8-bit previews."""
    data = np.rint(np.clip(rgb, 0., 1.) * 255.).astype(np.uint8).reshape(-1, 2 * _WIDTH, 3)
    sheet = np.vstack([data[:-4], np.repeat(data[-4:], 8, axis=0)])
    stream = BytesIO()
    Image.fromarray(sheet).save(stream, "JPEG", quality=quality, subsampling=subsampling)
    return b64encode(stream.getvalue()).decode("ascii")


def _tone_series(prepared):
    source = prepared[0]
    x = jnp.r_[jnp.linspace(source[:-1], source[1:], 40, endpoint=False, axis=1).ravel(),
               source[-1], 1.25 * source[-1]]
    y = b02_tone.remap(x, prepared, 12)
    return dict(tone=jnp.stack([x, y]))


def _program(design, model, series, guide_series=None):
    knots = alt_order_knots.knots(design.locations)
    levels = np.r_[0., design.saturation, 1.]
    v = jnp.asarray(np.unique(np.r_[np.linspace(levels[:-1], levels[1:], 24, endpoint=False).ravel(), 1.]))
    h = b02_color.height(v, knots[0][-1])
    black = jnp.linspace(-knots[3][0], knots[3][0], 129)
    sat = jnp.linspace(0., .98, 129)
    values = jnp.stack([jnp.full_like(sat, 50.), 50. * stages._decode_saturation(sat), jnp.zeros_like(sat)], axis=-1)

    @jax.jit
    def sample(unit, scene):
        theta = model.decode(unit, design.mask("aces"), design)
        tone, color = prepared = model.prepare(theta, knots, design)
        rgb = model.grade(theta, scene, prepared, design=design, display=True, knots=knots)
        display = aces.display_linear(rgb)
        srgb = jnp.where(display <= .0031308, 12.92 * display, 1.055 * display**(1. / 2.4) - .055)

        physical = f9_model.settings(theta, knots, design)
        points = jnp.zeros((len(black), 3)).at[:, 0].set(black)
        lifted = b02_model.advance("B", physical, points, knots, design)
        if guide_series is None:
            guides = b06_appearance.guides(theta, knots, h, color, design)
            appearance = dict(guides=jnp.vstack([v, guides]))
        else:
            appearance = guide_series(design, theta, knots, color)
        result = b06_appearance.compress(physical, values, knots, design)
        return physical, srgb, dict(**series(tone), **appearance,
                                    black=jnp.stack([black, lifted[:, 0]]),
                                    compression=jnp.stack([sat, b02_color.saturation(result), result[:, 0]]))
    return sample


def _sweeps(design, fit, scene, *, model=b06_model, series=_tone_series, jpeg=_jpeg, controls=None,
            guide_series=None):
    """Precompute actual edits. Only the selected physical control can change."""
    sample = _program(design, model, series, guide_series)
    active = design.mask("aces")
    ids = model.controls(design) if controls is None else controls
    names = design.names()
    frames = []
    starts = {}

    def evaluate(unit, reference=None):
        physical, rgb, traces = jax.device_get(sample(jnp.asarray(unit), scene))
        if not all(np.isfinite(a).all() for a in (physical, rgb, *traces.values())):
            raise ValueError(f"Invalid preview for {design.key}")
        frame = dict(image=jpeg(rgb))
        for key, curve in traces.items():
            packed = np.round(curve, 7).tolist()
            if reference is None or frames[reference][key] != packed:
                frame[key] = packed
        frames.append(frame)
        return physical, len(frames) - 1

    for state, origin in (("fit", fit["unit"]), ("reset", design.origin)):
        unit = np.asarray(origin)
        native, before = evaluate(unit)
        edits = {}
        for index in ids:
            count = 9 if index in (*getattr(design, "shadow_indices", ()), *getattr(design, "regional_indices", ())) else 5
            candidates = [model.edit(design, unit, index, x) for x in np.linspace(0., 1., count)]
            # Clamping an input against its neighbor may collapse several positions.
            steps = []
            for moved in sorted([unit, *candidates], key=lambda z: z[index]):
                if steps and abs(moved[index] - steps[-1]["unit"]) < 1.e-10:
                    continue
                if abs(moved[index] - unit[index]) < 1.e-10:
                    values, frame = native, before
                else:
                    values, frame = evaluate(moved, before)
                    other = active.copy()
                    other[index] = False
                    if not np.allclose(values[other], native[other], rtol=1.e-8, atol=1.e-9):
                        raise ValueError(f"Edit changed a neighbor of {names[index]}")
                steps.append(dict(unit=float(moved[index]), value=float(values[index]), frame=frame))
            edits[names[index]] = steps
        starts[state] = dict(before=before, edits=edits)
    return dict(frames=frames, starts=starts)


def _rows(data, code):
    """One cell per active control and selected fit, preserving disabled endpoint classifications."""
    result = []
    for grade, row in data["targets"].items():
        for weight in ("photo", "uniform"):
            fit = row["orders"][code][weight]
            audit = fit["audit"]
            result.append(dict(grade=grade, weight=weight, cells=audit["controls"], starts=audit["starts"]))
    return result


def _payload(data, photos):
    scene, files = _scene(photos)
    picks = {role: data[role] for role in _ROLES if data[role]}
    sweeps = {}
    for code in dict.fromkeys([*picks.values(), *data["ranking"]]):
        m = data["models"][code]
        fit = data["targets"][_GRADE]["orders"][code]["photo"]
        if m["passed_fits"] == 18 and m["reset"]["passed"] and fit["passed"]:
            design = b06_model.Design.read(m["effective_design"])
            sweeps[code] = _sweeps(design, fit, scene)
    models = {}
    for code, model in data["models"].items():
        if "audit" not in model:
            continue
        models[code] = dict(rows=_rows(data, code), controls=model["controls"],
                            passed=model["passed_fits"], reset=model["reset"]["passed"],
                            **{part: model["scores"][part]["joint_change_pct"] for part in ("holdout", "validation")})
    return dict(files=files, grade=_GRADE, picks=picks, models=models, sweeps=sweeps)


def _html(page, data, widgets=""):
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    script = Path(__file__).with_name("b06_browser.js").read_text(encoding="utf-8")
    return (page + '<script type="application/json" id="study">' + payload
            + '</script><script>' + widgets + '\n' + script + '</script></body></html>')


def render(report, photos):
    return _html(_PAGE, _payload(report, photos))


_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
"""

_STYLE = """
:root{color-scheme:dark;--base:#101418;--panel:#181e24;--line:#36424c;--fg:#edf3f7;--dim:#a9b5c3;
--cool:#80e7d7;--warm:#ffc785}
*{box-sizing:border-box}
body{margin:auto;max-width:1376px;padding:clamp(14px,3vw,40px);font:14px/1.5 system-ui,sans-serif;
color:var(--fg);background:var(--base);font-variant-numeric:tabular-nums}
[hidden]{display:none!important}
h1,h2,h3,p,figure{margin:0}
h1{font-size:clamp(28px,3vw,40px);letter-spacing:-.04em}
h2{font-size:21px;letter-spacing:-.025em}
h3{font-size:16px}
.kicker{font-size:12px;letter-spacing:.14em;text-transform:uppercase}
p,label,small,figcaption,th{color:var(--dim)}p{max-width:110ch;margin:4px 0}
a,.cool,.kicker{color:var(--cool)}.warm{color:var(--warm)}
nav,.row,.pair,header{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
header{justify-content:space-between;margin-bottom:24px}
nav a{text-underline-offset:4px}
section{margin-top:18px;border:1px solid var(--line);border-radius:16px;padding:clamp(12px,2vw,24px);background:var(--panel)}
.row{margin:12px 0}
.fields label,.pair figure{flex:1;min-width:min(100%,210px)}
.pair,.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));align-items:start}
.plots{grid-template-columns:repeat(3,minmax(0,1fr));gap:22px;border-top:1px solid var(--line);margin-top:16px;padding-top:16px}
button,select{background:#242d36;color:var(--fg);font:inherit;border:1px solid #485666;cursor:pointer;border-radius:7px;padding:6px 10px}
button:hover,select:hover{border-color:var(--cool)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--cool);outline-offset:2px}
select{display:block;width:100%;margin-top:4px;font-size:14px;text-overflow:ellipsis}
input{accent-color:var(--cool);cursor:pointer}input[type=range]{margin:0;min-width:80px;flex:auto}
output{font-weight:550;min-width:8ch;color:var(--fg)}
label,figcaption,small{font-size:13px}figcaption{overflow-wrap:anywhere}
img{display:block;width:100%;margin:7px 0;background:#14181b;aspect-ratio:432/176}
svg{display:block;width:100%;font:12px system-ui,sans-serif;fill:var(--dim);margin:7px auto;max-width:400px}
.scroll{overflow:auto;margin-top:14px}
table{width:100%;border-collapse:separate;border-spacing:0;text-align:right;font-size:13px}
th,td{font-weight:450;border-bottom:1px solid var(--line);white-space:nowrap;padding:9px}
th{text-align:right}th:first-child,td:first-child{text-align:left}
tbody tr:last-child>*{border-bottom:none}
td button{font-size:13px;padding:3px 7px}.selected{background:#243637}
#matrix{max-height:610px}
#matrix button{border:1px solid transparent;font-size:12px;background:#232d36;font-weight:600;min-width:36px;width:100%;font-variant-numeric:tabular-nums}
#matrix .near{background:#5e4930;color:#ffdfa9}
#matrix .exact{background:#93482e;color:#fff4db}
#matrix .inactive,#matrix .neutral{background:#37465a;color:#c4d5e8}
#matrix .old_limit{background:#593a62;color:#ffdaff}
#matrix button:is(:hover,:focus-visible,.current){border-color:var(--cool);outline:none}
#matrix td{padding:3px;text-align:center}
#matrix tbody th{color:var(--fg);padding:6px 7px 6px 0;font-weight:500;max-width:min(40vw,260px);white-space:normal}
#matrix thead th{padding:6px;font-size:12px;position:sticky;top:0;background:var(--panel);z-index:2;text-align:center}
#matrix tr th:first-child{position:sticky;left:0;background:var(--panel);z-index:1;text-align:left}
#matrix thead tr th:first-child{z-index:3}
#matrix td:nth-child(2n){border-left:1px solid var(--line)}
#info{min-height:4.7em;padding:11px 14px;border:1px solid var(--line);background:var(--base);
border-radius:9px;overflow-wrap:anywhere;line-height:1.75}
#info strong{color:var(--cool)}
#failure{color:#ffb9a2}#detail{color:var(--dim)}
#picks{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}
#picks button{text-align:left;overflow-wrap:anywhere;flex:1;min-width:min(210px,100%);padding:10px 12px}
#picks strong{display:block;font-size:15px}
#picks .selected{border-color:var(--cool)}
@media(max-width:770px){.pair,.plots{grid-template-columns:minmax(0,1fr)}.row{gap:7px}
#info{font-size:13px}.fields label{min-width:100%}#matrix td{padding:2px}body{font-size:13px}}
"""

_EDIT_CONTROLS = """
<div class="row fields">
<label>Preview model<select id="model"></select></label>
<label>Starting point<select id="state"><option value="fit">Fitted grade</option>
<option value="reset">Reset all controls</option></select></label>
<label>Control<select id="control"></select></label>
<label>Compare against<select id="compare"><option value="">Same model before edit</option></select></label></div>
<div class="row"><small id="minimum"></small><input type="range" id="step" min="0" step="1" aria-label="Edit position">
<small id="maximum"></small><output for="step" id="position"></output>
<button id="restore">Undo edit</button></div>
<p id="intent"></p><p id="setting"></p>
<div class="pair">
<figure><figcaption class="warm" id="beforeLabel"></figcaption><img id="before" alt="Unedited photos and ramps"></figure>
<figure><figcaption class="cool" id="afterLabel"></figcaption><img id="after" alt="Photos and ramps after one edit"></figure>
</div>
<p><small id="files"></small></p>
"""

_AUDIT_CONTROLS = """
<label>Fit<select id="trial"><option value="">Selected fit</option>
<option value="0">Start 0</option><option value="1">Start 1</option></select></label>
<label>Rows<select id="filter"><option value="all">All selected controls</option>
<option value="near">At or near limits</option><option value="flagged">Flagged limits</option></select></label></div>
<p>Cells show position within the optimizer range, from 0 to 100%. Each grade has a photo column (P)
and a uniform column (U). A × indicates a rejected start. Select a cell in a fitted column to inspect
how moving inward changes the loss and which controls have similar effects.</p>
"""

_PAGE = _HEAD + "<title>B06 · Tone and Appearance</title><style>" + _STYLE + """</style></head>
<body><header><div><div class="kicker">B06 &nbsp; / &nbsp; Short continuous fits</div>
<h1>Tone and Appearance</h1></div>
<nav aria-label="Sections"><a href="#preview">One-control edits</a>
<a href="#results">Scores</a><a href="#limits">Control limits</a></nav></header>
<p id="failure" hidden role="alert"></p>
<main id="workbench" hidden>
<p>Explore where the fitter runs out of travel, then try the same controls on photographs.
The ergonomic and simpler selections allow up to 5% higher mean paired holdout error than the archived B05 winner.</p>
<div id="picks"></div>
<section id="preview">
<h2>One-control edits</h2>
<p>Choose any passing model. Codes list Tone, regional saturation and Appearance in order.
“no-mid” drops Midtone Contrast. “peak” adds Peak Contrast. “h10” reserves at least 10% of the plot
for the last highlight fade. “odds3” lets each regional control multiply saturation odds by up to eight.
“pivot” adds a contrast pivot and “rational” changes the compression curve.</p>
<p id="grade"></p>
""" + _EDIT_CONTROLS + """
<p><small>Scene-linear Rec.2020 crops and neutral, red, green and blue ramps from −10 to +6 EV around 18% gray.
Full Grade, ACES 2 SDR and sRGB display encoding. JPEG previews are illustrative. No preview pixels enter the scores.</small></p>
<div class="plots">
<figure><h3 id="axisTitle"></h3><svg id="tone" role="img" aria-label="Tone or Black Level map"></svg>
<label><input type="checkbox" id="zoom"> Inspect shadows</label>
<figcaption id="axisNote"></figcaption></figure>
<figure><h3>Appearance Distribution</h3><svg id="guides" role="img" aria-label="Saturation guides by output lightness"></svg>
<figcaption>Input saturation of 25%, 50% and 75% after regional and global edits, before compression.
Lightness follows each model’s normalized plot axis.</figcaption></figure>
<figure><h3>Compression</h3><svg id="compression" role="img" aria-label="Compressed saturation by input saturation"></svg>
<figcaption>Output saturation at Jₐ = 50, with the other stages bypassed.
<span id="density"></span></figcaption></figure>
</div>
<p><small><span class="warm">Dashed lines</span> show the comparison.
<span class="cool">Solid lines</span> show the selected edit. Each plot isolates the named stages.</small></p>
</section>
<section id="results"><h2>Matched fits</h2>
<p>Each error averages 18 paired changes in modCAM16 UCS ΔE² against the archived B05 winner.
Lower is better. The 512 validation chart plays no role in selection. Counts cover Tone and Appearance
in the selected fits. Near counts exclude exact hits.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Open / display</th><th>Checks</th>
<th>Holdout</th><th>Validation</th><th>Exact</th><th>Near</th><th>Flagged</th></tr></thead>
<tbody id="ranking"></tbody></table></div></section>
<section id="limits"><h2>Control limits</h2>
<div class="row fields"><label>Audited model<select id="audit"></select></label>
<label>Panel<select id="scope"><option value="main">Tone and Appearance</option>
<option value="all">All active controls</option><option value="other">Linear, Warp, Toning and Output</option></select></label>
""" + _AUDIT_CONTROLS + """
<p id="detail"><span style="color:#ffa077">Orange</span> marks exact limits,
<span class="warm">amber</span> the outer 5%, <span style="color:#efc0f7">violet</span> the previous range
and <span style="color:#b6c8e7">blue</span> inactive or neutral endpoints. An asterisk marks a flagged control.
Blank cells indicate unavailable controls.</p>
<div id="info" role="status"></div>
<div id="matrix" class="scroll"></div>
</section></main>
"""
