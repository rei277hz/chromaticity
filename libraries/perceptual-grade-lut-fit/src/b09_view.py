"""Publish an offline comparison of the selected S3, Peak and B09 grade settings."""
import argparse
import json
import os
from pathlib import Path
import shutil

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import aces, alt_order_knots, alt_order_run as run, b06_view, b07_view, b08_model, b08_view, b09_model, tone


def _program(design, model):
    """Use the same physical decode for the plots and the two photographs."""
    knots = alt_order_knots.knots(design.locations)
    shadow = 100. * tone._neutral_j(tone.INPUT_WHITE_NITS * jnp.exp2(jnp.linspace(-20., 0., 201)))

    @jax.jit
    def sample(unit, active, scene):
        theta = model.decode(unit, active, design)
        remap, color = prepared = model.prepare(theta, knots, design)
        curves = b08_view._guides(design, theta, knots, color)
        # Sample directly on a common EV grid in the shadows, including the new lower range.
        curves["shadow"] = jnp.stack([b07_view._ev(shadow), b07_view._ev(design.tone_curve.remap(shadow, remap))])
        curves["tone"] = b07_view._tone_series(remap)["tone"][:2]
        if scene is None:
            return curves, None
        rgb = model.grade(theta, scene, prepared, design=design, display=True, knots=knots)
        linear = aces.display_linear(rgb)
        srgb = jnp.where(linear <= .0031308, 12.92 * linear, 1.055 * linear**(1. / 2.4) - .055)
        return curves, srgb

    return sample


def _pairs(data, code):
    for grade, row in data["targets"].items():
        for weight in run.OBJECTIVES:
            yield grade, weight, row["mode"], row["orders"][code][weight]


def _inputs(data, code):
    """Keep the saved settings with each shard to reject previews from another fit."""
    item = data["models"][code]
    return dict(design=item["effective_design"], reset=item["reset"],
                fits=[[g, w, mode, f["passed"], f["unit"]] for g, w, mode, f in _pairs(data, code)])


def previews(data, photos, index, lanes):
    scene, files = b06_view._scene(photos, detail=b07_view._detail)
    models = {}
    for code in data["ranking"][index::lanes]:
        model = b08_model if code in (data["reference"], data["peak"]) else b09_model
        inputs = _inputs(data, code)
        design = model.Design.read(inputs["design"])
        sample = _program(design, model)
        frames = []
        for grade, weight, mode, passed, unit in inputs["fits"]:
            if not (passed and inputs["reset"]):
                frames.append(None)
                continue
            curves, rgb = jax.device_get(sample(jnp.asarray(unit), design.mask(mode),
                                                scene if mode == "aces" else None))
            if (not all(np.isfinite(v).all() for v in curves.values())
                    or (rgb is not None and not np.isfinite(rgb).all())):
                raise ValueError(f"Nonfinite B09 preview for {code}, {grade}, {weight}")
            frame = {key: np.round(value, 7).tolist() for key, value in curves.items()}
            if rgb is not None:
                frame["image"] = b06_view._jpeg(rgb)
            frames.append(frame)
        models[code] = dict(inputs=inputs, frames=frames)
    return dict(files=files, models=models)


def _row(grade, weight, mode, fit, frame):
    if frame is not None and ("image" in frame) != (mode == "aces"):
        raise ValueError(f"Wrong preview mode for {grade}")
    keys = ("value", "unit", "scope", "status", "near", "problematic", "travel", "effective_travel",
            "stage_travel", "chart_travel", "chart_missing", "chart_rows", "old_limit", "old_exhausted",
            "blocked", "repeat", "inward")
    cells = {key: {k: cell[k] for k in keys if k in cell}
             for key, cell in fit["audit"]["controls"].items()}
    return dict(grade=grade, weight=weight, mode=mode, frame=frame, cells=cells,
                holdout=fit["holdout"][weight]["loss"], validation=fit["validation"][weight]["loss"])


def render(data, parts):
    files, = {tuple(p["files"]) for p in parts}
    order = data["ranking"]
    shards = {code: m for p in parts for code, m in p["models"].items()}
    if (len(files) != 2 or set(shards) != set(order) or len(shards) != len(order)
            or sum(len(p["models"]) for p in parts) != len(order) or len(order) < 3):
        raise ValueError("Incomplete B09 previews")
    models = {}
    keys = ("label", "pressure", "near", "penalty", "passed_fits", "reset", "eligible", "reasons",
            "holdout", "validation", "photo", "headroom", "curvature", "width")
    for code in order:
        shard = shards[code]
        item = data["models"][code]
        if shard["inputs"] != _inputs(data, code):
            raise ValueError(f"Stale B09 preview for {code}")
        pairs = list(_pairs(data, code))
        frames = shard["frames"]
        if (len(pairs) != 18 or sum(f["passed"] for *_, f in pairs) != item["passed_fits"]
                or any((frame is not None) != (item["reset"] and pair[-1]["passed"])
                       for pair, frame in zip(pairs, frames, strict=True))):
            raise ValueError(f"Missing or unchecked B09 preview for {code}")
        models[code] = {k: item[k] for k in keys}
        models[code]["rows"] = [_row(*pair, frame) for pair, frame in zip(pairs, frames, strict=True)]
    payload = dict(files=files, models=models, order=order,
                   **{k: data[k] for k in ("reference", "peak", "picks", "budget")})
    script = Path(__file__).with_name("b09_browser.js").read_text(encoding="utf-8")
    packed = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return _PAGE + '<script type="application/json" id="study">' + packed + '</script><script>' + script + '</script>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--photos", type=Path)
    inputs.add_argument("--preview", type=Path, action="append")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    args = parser.parse_args()
    report = run.read(args.report)
    if args.photos:
        run.pin(args.index, args.lanes)
        run.save(args.output_dir, previews(report, args.photos, args.index, args.lanes))
    else:
        html = render(report, [run.read(p) for p in args.preview])
        args.output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.report, args.output_dir / "report.json")
        (args.output_dir / "summary.md").write_text(report["summary"], encoding="utf-8")
        (args.output_dir / "index.html").write_text(html, encoding="utf-8")


_PAGE = b06_view._HEAD + "<title>B09 · Fit comparison</title><style>" + b06_view._STYLE + """
body{max-width:1490px}
.compare{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.compare>*{min-width:0}
.compare article{border-top:2px solid var(--accent);padding-top:10px}
article h3{font-size:19px;color:var(--accent)}
article p,.status,#files,#selection{overflow-wrap:anywhere}
article img{aspect-ratio:432/256}
article .metric{display:flex;justify-content:space-between;font-size:13px;gap:12px}
.metric strong{color:var(--fg)}
#selection{margin-top:8px;color:var(--fg)}
#scores td:last-child{white-space:normal;min-width:220px;text-align:left}
#matrix tr th:first-child{padding-left:6px;min-width:100px}
#matrix button{text-align:left;padding:7px;min-width:105px;display:flex;justify-content:space-between;gap:5px}
#matrix button span:last-child{opacity:.82}
#matrix .group{background:var(--base);text-align:left;letter-spacing:.06em}
#matrix thead th{width:25%}
#matrix tr td{border-left:none}
#info{margin:8px 0}
#scoreNote{margin-bottom:12px}
.plotHeader{margin:18px 0 6px;padding-top:12px;border-top:1px solid var(--line);display:flex;
align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
#preview svg{max-width:360px}
#preview figure{text-align:center}
@media(max-width:750px){
  .compare{display:flex;overflow-x:auto;scroll-snap-type:x mandatory}
  .compare>*{flex:0 0 min(82vw,345px);scroll-snap-align:start}
}
</style></head>
<body><header><div><div class="kicker" id="budget"></div><h1>Fit comparison</h1></div>
<nav aria-label="Sections"><a href="#preview">Pixels and curves</a><a href="#results">Scores</a>
<a href="#limits">Control limits</a></nav></header>
<p id="failure" hidden role="alert"></p>
<main id="workbench" hidden>
<p id="selection"></p>
<section id="preview">
<h2>Matched grade</h2>
<div class="row fields">
<label>Grade<select id="grade"></select></label>
<label>Fit weights<select id="weight"><option value="photo">Photographic</option>
<option value="uniform">Uniform</option></select></label>
<label>B09 design<select id="model"></select></label>
</div>
<p id="scoreNote">Each column uses the frozen settings for this grade and weighting. Lower ΔE² is better.</p>
<div class="compare" id="photos"></div>
<p id="files"></p>
<div class="plotHeader"><h3>Tone Curve</h3><label><input id="shadows" type="checkbox">
Inspect shadows in EV relative to 203 nits</label></div>
<p>Input and output brightness on neutral rays before Black Level. The diagonal marks identity.</p>
<div id="tone" class="compare"></div>
<div class="plotHeader"><h3>Appearance Distribution</h3><label><input id="high" type="checkbox">
Magnify the top quarter of the lightness axis</label></div>
<p>Input saturations of <span style="color:#86c7ff">25%</span>, <span class="warm">50%</span> and
<span class="cool">75%</span> after regional and global adjustments, before compression.
The dashed lines mark the fitted landmarks. The longer dashes mark the neutral crossover.</p>
<div id="guides" class="compare"></div>
<div class="plotHeader"><h3>Guide curvature</h3></div>
<p>The same three guides share a curvature scale. A larger value indicates a tighter bend.
The plots sample this fit. The results table reports the model’s full range.</p>
<div id="curvature" class="compare"></div>
</section>
<section id="results"><h2>All fitted grades</h2>
<p>Changes in modCAM16 UCS ΔE² relative to S3 average 18 pairs for holdout and independent 512,
and nine photographic pairs for photo holdout. The scores exclude fit penalties. A zero penalty
means a raw fit. Select a B09 model to compare it alongside both references.</p>
<div class="scroll"><table><thead><tr><th>Design</th><th>Penalty</th><th>Holdout</th>
<th>Photo holdout</th><th>512</th><th>Flags</th><th>Near only</th><th>Shadows ↓</th>
<th>Final fade</th><th>Curvature</th><th>Checks</th><th>Decision</th></tr></thead>
<tbody id="scores"></tbody></table></div></section>
<section id="limits"><h2>Control limits</h2>
<div class="row fields">
<label>Grade<select id="inspectGrade"></select></label>
<label>Fit weights<select id="inspectWeight"></select></label>
<label>Panel<select id="scope"><option value="all">All active controls</option></select></label>
<label>Show<select id="filter"><option value="all">All rows</option>
<option value="flagged">Flagged in this fit</option><option value="near">At or near limits in this fit</option>
<option value="ever">Flagged in any fit</option></select></label>
</div>
<p>Each cell shows slider position and the number of flagged fits across all 18 pairs.
An asterisk marks a flagged control. The target is zero. Near only counts unflagged controls
with at most 5% of position or response left on either side. Orange marks exact limits,
amber marks near limits and blue marks inactive controls or neutral endpoints.
Select a cell to inspect the physical value
and remaining travel. A dash means the control is absent.</p>
<div id="info" role="status"></div>
<div class="scroll" id="matrix"><table><thead><tr id="columns"></tr></thead><tbody id="controls"></tbody></table></div>
</section></main>
"""


if __name__ == "__main__":
    main()
