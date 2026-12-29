"""Offline B07 viewer of isolated Shadow edits, paired fit limits and original pixels."""
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import b02_tone, b06_view as view, b07_model, b07_tone, generate_photo_weights as weights, tone


def _detail(channels, thumbnail, x, y, block):
    """Pick a textured dark patch once from input light, then sample the original EXR."""
    ev = np.log2(np.maximum(thumbnail @ weights.REC2020_TO_XYZ[1], 1.e-8) / .18)
    texture = np.hypot(*np.gradient(ev))
    score = np.exp(-.5 * ((ev + 4.) / 1.5)**2) * np.minimum(texture, 2.)
    stride = max(1, block // 4)
    h, w = (int(np.ceil(n * stride / block)) for n in (80, view._WIDTH))
    integral = np.pad(score.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    patches = integral[h:, w:] + integral[:-h, :-w] - integral[h:, :-w] - integral[:-h, w:]
    row, col = np.unravel_index(np.argmax(patches), patches.shape)
    return view._crop(channels, x + col * block, y + row * block, stride, 80)


def _ev(h):
    return jnp.log2(jnp.maximum(tone._nits_from_j(h / 100.) / tone.INPUT_WHITE_NITS, 2.**-40))


def _tone_series(prepared):
    """Sample the actual remap and its derivatives even on very narrow supports."""
    source, _, _, _, edits = prepared
    grid = [100. * tone._neutral_j(tone.INPUT_WHITE_NITS * jnp.exp2(jnp.linspace(-16., 0., 97))),
            jnp.linspace(source[:-1], source[1:], 25, axis=1).ravel()]
    spans = []
    for edit in edits:
        samples = jnp.linspace(edit.source[:-1], edit.source[1:], 25, axis=1)
        inputs = b02_tone.remap(samples, prepared[:4], 12, inverse=True)
        spans.append(jnp.r_[inputs[:, 0], inputs[-1, -1]])
        grid.append(inputs.ravel())
    spans = jnp.stack(spans or [source[:3]])
    x = jnp.sort(jnp.concatenate(grid))
    y, slope = jax.jvp(lambda h: b07_tone.remap(h, prepared), (x,), (jnp.ones_like(x),))

    # For neutrals, dH/dEV is proportional to H(1−r), where r is the
    # normalized receptor response. The positive linear toe has unit EV slope at zero.
    def derivative(h):
        return h * (1. - tone._WHITE_RESPONSE * (h / 100.)**(1. / tone.GAMMA))

    contrast = jnp.where(x > 0., slope * derivative(x) / jnp.where(y > 0., derivative(y), 1.), 1.)
    return dict(tone=jnp.stack([x, y, slope, _ev(x), _ev(y), contrast]),
                spans=jnp.stack([spans, _ev(spans)]))


def _ordered(data):
    picks = {role: data[role] for role in view._ROLES if data[role]}
    first = [picks[k] for k in ("ergonomic", "best", "simpler") if k in picks]
    first.extend(code for code in data["ranking"]
                 if data["models"][code]["effective_design"]["shadow_id"] not in ("current", "off"))
    return picks, list(dict.fromkeys([*first, *data["ranking"]]))


def previews(data, photos, index, lanes):
    scene, files = view._scene(photos, detail=_detail)
    picks, order = _ordered(data)
    models, sweeps = {}, {}
    for code in order[index::lanes]:
        m = data["models"][code]
        design = b07_model.Design.read(m["effective_design"])
        shadow = m["audit"]["shadow"]
        names = design.names()
        models[code] = dict(rows=view._rows(data, code), controls=m["controls"],
                            passed=m["passed_fits"], reset=m["reset"]["passed"],
                            reasons=m["reasons"], law=design.shadow_id,
                            shadow=shadow, pressure=m["audit"]["pressure"],
                            inputs=names[9], sliders=[names[i] for i in design.shadow_indices],
                            **{part: m["scores"][part]["joint_change_pct"] for part in ("holdout", "validation")})
        fit = data["targets"][view._GRADE]["orders"][code]["photo"]
        if m["passed_fits"] == 18 and m["reset"]["passed"] and fit["passed"]:
            cells = fit["audit"]["controls"]
            ids = [i for i in b07_model.controls(design)
                   if code in picks.values() or cells[names[i]]["scope"] == "tone"]
            controls = tuple(dict.fromkeys([*design.shadow_indices, *ids]))
            sweeps[code] = view._sweeps(design, fit, scene, model=b07_model, series=_tone_series,
                                        jpeg=partial(view._jpeg, quality=85, subsampling=2), controls=controls)
    return dict(files=files, models=models, sweeps=sweeps)


def render(report, parts):
    picks, order = _ordered(report)
    files, = {tuple(p["files"]) for p in parts}
    models = {k: v for part in parts for k, v in part["models"].items()}
    sweeps = {k: v for part in parts for k, v in part["sweeps"].items()}
    if set(models) != set(order) or sum(len(p["models"]) for p in parts) != len(order):
        raise ValueError("Incomplete B07 previews")
    payload = dict(files=files, grade=view._GRADE, picks=picks, models=models,
                   sweeps={k: sweeps[k] for k in order if k in sweeps},
                   order=report["ranking"], minimumStrength=report["minimum_strength"])
    script = Path(__file__).with_name("b07_browser.js").read_text(encoding="utf-8")
    return view._html(_PAGE, payload, script)


_STYLE = view._STYLE + """
img{aspect-ratio:432/256}
#ranking td:last-child{min-width:260px;max-width:350px;white-space:normal;text-align:left}
#decision{font-size:16px;color:var(--fg)}
#preview h2{display:inline}
#verdict{overflow-wrap:anywhere}
"""

_PHOTOS = view._EDIT_CONTROLS + """
<p><small>Scene-linear Rec.2020 photos above, enlarged shadow details at the same exposure below.
Neutral, red, green and blue ramps run from −10 to +6 EV around 18% gray. Each JPEG shows the full Grade
through ACES 2 SDR in sRGB. No preview pixels enter the scores.</small></p>
"""

_TONE_OPTIONS = """
<div class="row" id="toneOptions">
<label><input type="checkbox" id="ev" checked> Neutral EV relative to 203 nits</label>
<label><input type="checkbox" id="zoom"> Inspect shadows</label>
</div>
"""

_TONE_PLOTS = """
<figure><h3 id="axisTitle"></h3><svg id="tone" role="img" aria-label="Tone or Black Level map"></svg>
<figcaption id="axisNote"></figcaption></figure>
<figure id="slopePanel"><h3>Tone slope</h3><svg id="slope" role="img" aria-label="Tone slope in H–K"></svg>
<figcaption>Output H–K change per unit of input H–K. Sharp peaks reveal concentrated edits.</figcaption></figure>
<figure id="contrastPanel"><h3>Local contrast</h3><svg id="contrast" role="img" aria-label="Neutral EV derivative"></svg>
<figcaption>Output stops per input stop on neutral rays. One preserves local exposure differences.</figcaption></figure>
"""

_PAGE = view._HEAD + "<title>B07 · Shadow Contrast</title><style>" + _STYLE + """
</style></head>
<body><header><div><div class="kicker">B07 &nbsp; / &nbsp; Short continuous fits</div>
<h1>Shadow Contrast</h1></div>
<nav aria-label="Sections"><a href="#preview">One-control edits</a>
<a href="#results">Scores</a><a href="#limits">Control limits</a></nav></header>
<p id="failure" hidden role="alert"></p>
<main id="workbench" hidden>
<p id="decision"></p>
<p>Across 18 fits a redesign can have at most two exact shadow limits and four hits within 5% of either end,
including exact hits. Both sliders share this budget. Mean paired holdout error may rise by at most 10% against B06.</p>
<div id="picks"></div>
<section id="preview">
<h2>One-control edits</h2>
<p id="verdict"></p>
<p id="grade"></p>
<p><small>Every numerically valid design includes Tone controls. The choices and references above also include Appearance.</small></p>
""" + _PHOTOS + _TONE_OPTIONS + """
<div class="plots">
""" + _TONE_PLOTS + """
<figure id="guidesPanel"><h3>Appearance Distribution</h3><svg id="guides" role="img" aria-label="Saturation guides"></svg>
<figcaption>Input saturation of 25%, 50% and 75% after regional and global edits, before compression.</figcaption></figure>
<figure id="compressionPanel"><h3>Compression</h3><svg id="compression" role="img" aria-label="Saturation compression"></svg>
<figcaption>Output saturation at Jₐ = 50. <span id="density"></span></figcaption></figure>
</div>
<p><small><span class="warm">Dashed lines</span> show the comparison.
<span class="cool">Solid lines</span> show the selected edit. Shading marks the selected shadow control’s
input range. A vertical line marks its pivot. Each plot isolates the named stage.</small></p>
</section>
<section id="results"><h2>Matched fits</h2>
<p>Each error averages 18 paired changes in modCAM16 UCS ΔE² against the archived B06 winner.
Lower is better. The independent 512 chart plays no role in selection. Exact and near counts combine all
shadow sliders. “Both starts” counts repeated exact hits on the same side. Click a model code to inspect
every fit below.</p>
<p>Across both optimizer starts, allow at most four exact hits with one repeated hit. Other controls can
have up to 34 flags, with fewer than 44 in total. A shadow slider needs at least
<span id="strengthFloor"></span> median H–K RMS response, a quarter of the B06 reference. Mean overlap
with Input Shadows or a second shadow slider must stay at or below 90%.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Preview</th><th>Holdout</th><th>512 check</th>
<th>Exact</th><th>Near incl.</th><th>Both starts</th><th>Flags other / all</th><th>Open / display</th><th>Checks</th>
<th>Decision</th></tr></thead><tbody id="ranking"></tbody></table></div></section>
<section id="limits"><h2>Control limits</h2>
<p id="summary"></p>
<div class="row fields"><label>Audited model<select id="audit"></select></label>
<label>Panel<select id="scope"><option value="main">Tone and Appearance</option>
<option value="shadow">Shadow sliders</option><option value="all">All active controls</option>
<option value="other">Linear, Warp, Toning and Output</option></select></label>
""" + view._AUDIT_CONTROLS + """
<p id="detail"><span style="color:#ffa077">Orange</span> marks exact limits,
<span class="warm">amber</span> the outer 5% and <span style="color:#b6c8e7">blue</span> inactive or neutral endpoints.
An asterisk marks a flagged control. Shadow limits count either slider position or remaining response.
Response travel accumulates RMS changes over 65 slider positions and 257 neutral samples from −16 to 0 EV.
Overlap measures how similar two small edits look, ignoring direction.</p>
<div id="info" role="status"></div>
<div id="matrix" class="scroll"></div>
</section></main>
"""
