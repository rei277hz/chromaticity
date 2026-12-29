"""Offline B08 comparison of regional landmarks, curvature, photos and slider travel."""
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp

from . import b02_color, b06_view as view, b07_view as shadow, b08_model


def _guides(design, theta, knots, color):
    """Evaluate both derivatives on the actual plot axis, following the edited bends."""
    levels = color.levels
    grid = jnp.linspace(levels[:-1], levels[1:], 48, axis=1, endpoint=False)
    v = jnp.r_[0., grid.ravel(), levels[-1], 1.]

    def sample(x):
        h = b02_color.height(x, knots[0][-1])
        return design.guides(theta, knots, h, color)

    # Positions are independent, so the all-ones tangent gives one derivative per sample.
    def values_and_slope(x):
        return jax.jvp(sample, (x,), (jnp.ones_like(x),))

    (x, first), (_, second) = jax.jvp(values_and_slope, (v,), (jnp.ones_like(v),))
    curvature = jnp.abs(second) / (1. + first**2)**1.5
    return dict(guides=jnp.vstack([v, x]), curvature=jnp.vstack([v, curvature]), levels=levels)


def _ordered(data):
    picks = {key: data["picks"][key] for key in ("ergonomic", "best", "simpler") if data["picks"][key]}
    candidates = [code for code in data["ranking"] if code != data["reference"]]
    # A near miss can still be inspected without calling it a winner.
    order = list(dict.fromkeys([*picks.values(), *candidates, data["reference"]]))
    return dict(picks, reference=data["reference"]), order


def previews(data, photos, index, lanes):
    scene, files = view._scene(photos, detail=shadow._detail)
    _, order = _ordered(data)
    models, sweeps = {}, {}
    for code in order[index::lanes]:
        m = data["models"][code]
        design = b08_model.Design.read(m["effective_design"])
        names = design.names()
        audit = m["audit"]
        models[code] = dict(
            rows=view._rows(data, code), controls=m["controls"], passed=m["passed_fits"],
            reset=m["reset"]["passed"], reasons=m["reasons"], law=design.shadow_id,
            regional=audit["regional"], shadow=audit["shadow"], pressure=audit["pressure"],
            inputs=names[9], sliders=[names[i] for i in design.shadow_indices],
            region=[names[i] for i in design.regional_indices], odds=design.odds,
            levels=design.saturation, ending=design.ending, centered=design.centered,
            fullSpan=design.full_span, beta=design.beta, geometry=design.geometry_values,
            constants=m["constants"], headroom=m["headroom"],
            peak=m["fitted"]["max_curvature"] if m["fitted"] else None,
            standard=m["standardized"]["max_curvature"],
            **{part: m["scores"][part]["joint_change_pct"] for part in ("holdout", "validation")})
        fit = data["targets"][view._GRADE]["orders"][code]["photo"]
        if m["passed_fits"] == 18 and m["reset"]["passed"] and fit["passed"]:
            controls = tuple(dict.fromkeys([*design.regional_indices, *b08_model.controls(design)]))
            sweeps[code] = view._sweeps(design, fit, scene, model=b08_model, series=shadow._tone_series,
                                        jpeg=partial(view._jpeg, quality=85, subsampling=2), controls=controls,
                                        guide_series=_guides)
    return dict(files=files, models=models, sweeps=sweeps)


def render(report, parts):
    picks, order = _ordered(report)
    files, = {tuple(p["files"]) for p in parts}
    models = {k: v for part in parts for k, v in part["models"].items()}
    sweeps = {k: v for part in parts for k, v in part["sweeps"].items()}
    expected = {k for k, v in models.items() if v["passed"] == 18 and v["reset"]}
    if (set(models) != set(order) or sum(len(p["models"]) for p in parts) != len(order)
            or set(sweeps) != expected):
        raise ValueError("Incomplete B08 previews")
    payload = dict(files=files, grade=view._GRADE, picks=picks, models=models, order=report["ranking"],
                   sweeps={k: sweeps[k] for k in order if k in sweeps})
    script = "\n".join(Path(__file__).with_name(f"b{i}_browser.js").read_text(encoding="utf-8")
                       for i in ("07", "08"))
    return view._html(_PAGE, payload, script)


_PAGE = view._HEAD + "<title>B08 · Regional Saturation</title><style>" + shadow._STYLE + """
#modelNote,#decision,#summary{overflow-wrap:anywhere}
#readout{margin-top:12px;color:var(--fg)}
#geometry th,#geometry td{text-align:right}
#geometry th:first-child,#geometry td:first-child{text-align:left}
</style></head>
<body><header><div><div class="kicker">B08 &nbsp; / &nbsp; Continuous landmarks</div>
<h1>Regional Saturation</h1></div>
<nav aria-label="Sections"><a href="#preview">One-control edits</a>
<a href="#results">Scores and geometry</a><a href="#limits">Control limits</a></nav></header>
<p id="failure" hidden role="alert"></p>
<main id="workbench" hidden>
<p id="decision"></p>
<p>Compare how the highlight fade reaches full strength and how much room remains at the ends of
each slider. Every model uses the same 18 grade and weighting pairs.</p>
<div id="picks"></div>
<section id="preview">
<h2>One-control edits</h2><p id="verdict"></p><p id="modelNote"></p><p id="grade"></p>
""" + shadow._PHOTOS + """
<div class="row">
<label><input type="checkbox" id="high"> Magnify the top quarter of the lightness axis</label></div>
<p id="readout"></p>
<div class="plots">
<figure><h3>Appearance Distribution</h3><svg id="guides" role="img" aria-label="Saturation guides by lightness"></svg>
<figcaption>Input saturation of 25%, 50% and 75% after regional and global controls, before compression.
Horizontal marks locate both ends, both bends and the selected crossover in teal.</figcaption></figure>
<figure><h3>Guide curvature</h3><svg id="curvature" role="img" aria-label="Curvature by lightness"></svg>
<figcaption>Farther right means a tighter turn. This plot samples the same three guides at the chosen setting.
<span id="curvatureNote"></span></figcaption></figure>
<figure><h3>Compression</h3><svg id="compression" role="img" aria-label="Saturation compression"></svg>
<figcaption>Output saturation at Jₐ = 50. <span id="density"></span></figcaption></figure>
</div>
""" + shadow._TONE_OPTIONS + """
<div class="plots">""" + shadow._TONE_PLOTS + """</div>
<p><small><span class="warm">Dashed curves</span> show the comparison.
<span class="cool">Solid curves</span> show the selected edit. For Shadow Contrast the shading shows
the affected input range and the vertical line marks the pivot.</small></p>
</section>
<section id="results"><h2>Matched fits</h2>
<p>Each percentage averages 18 paired changes in modCAM16 UCS ΔE² relative to the matched B07 fit.
Lower is better. The independent 512 chart has no role in selection.
Near counts include exact hits and cover the outer 5% by slider position or remaining response.
Select a model code to review all its controls.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Preview</th><th>Holdout</th><th>512 check</th>
<th>Regional exact / near</th><th>Shadow exact / near</th><th>All flags</th><th>Open / display</th>
<th>Checks</th><th>Decision</th></tr></thead><tbody id="ranking"></tbody></table></div>
<h3>Continuous layout</h3>
<p>Heights use the normalized lightness axis at reset. The last interval runs from the upper bend to the high
endpoint. Headroom measures how far Input Shadows can move down from reset. Fitted curvature is the maximum
over all 18 selected fits, including any crossover movement. The separate full-strength curvature check
uses the same midpoint shift of 22.5 percentage points at reset and at every fitted crossover, with a
limit of 20.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Free</th><th>Low</th><th>Lower bend</th>
<th>Crossover</th><th>Upper bend</th><th>High</th><th>Last interval</th><th>Headroom</th>
<th>Fitted curvature</th><th>Full strength</th></tr></thead><tbody id="geometry"></tbody></table></div></section>
<section id="limits"><h2>Control limits</h2><p id="summary"></p>
<div class="row fields"><label>Audited model<select id="audit"></select></label>
<label>Panel<select id="scope"><option value="main">Tone and Appearance</option>
<option value="regional">Regional Saturation</option><option value="shadow">Shadow Contrast</option>
<option value="all">All active controls</option><option value="other">Linear, Warp, Toning and Output</option></select></label>
""" + view._AUDIT_CONTROLS + """
<p id="detail"><span style="color:#ffa077">Orange</span> marks exact limits,
<span class="warm">amber</span> the outer 5% and <span style="color:#b6c8e7">blue</span> inactive or neutral endpoints.
An asterisk marks a flagged control. Remaining response integrates RMS changes over 65 positions, on the three
saturation guides for regional controls or on neutral rays for Shadow Contrast.</p>
<div id="info" role="status"></div><div id="matrix" class="scroll"></div>
</section></main>
"""
