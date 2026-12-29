"""Matched B09-024 and A02_1000 fit scores, plots and display previews."""
import argparse
from collections import Counter
from html import escape
import json
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import aces, alt_order_run as run, b06_view, b07_view, b09_model, b09_starts, f9_model
from .a02_highlights import A02_1000, CODE


CANDIDATE = "B09-024"
PARTS = ("fit", "holdout", "validation")


def compare(a, b):
    """Pair only identical targets and score with each fit's own training weights."""
    if (a["code"] != CODE or a["design"] != A02_1000.fields() or b["code"] != CANDIDATE
            or b["penalty"] != 0. or a["budget"] != b["budget"] or tuple(a["budget"]) != (4, 200)
            or a["chart"] != b["chart"] or a["validation_chart"] != b["validation_chart"]
            or a["chart"] == a["validation_chart"] or a["targets"].keys() != b["targets"].keys()
            or sorted(t["mode"] for t in a["targets"].values()) != ["aces"] * 7 + ["xyz"] * 2):
        raise ValueError("Expected matched B09 confirmation and fixed A02_1000")
    design = b09_model.Design.read(b["design"])
    if design.key != CANDIDATE:
        raise ValueError("Wrong B09 design")
    rows = []
    for grade, left in a["targets"].items():
        right = b["targets"][grade]
        if any(left[k] != right[k] for k in ("mode", "validation_sha256", "validation_retained")):
            raise ValueError(f"Grade mismatch for {grade}")
        for weight in run.OBJECTIVES:
            pair = dict(grade=grade, weight=weight, mode=left["mode"])
            for data, d in ((a, A02_1000), (b, design)):
                fit = data["targets"][grade]["values"][weight]
                if not fit["passed"] or not data["reset"]["passed"]:
                    raise ValueError(f"Cannot publish unchecked {data['code']} / {grade} / {weight}")
                draws = b09_starts.starts_for([d], left["mode"], starts=4)
                for trial, (_, i, unit) in zip(fit["starts"], draws, strict=True):
                    if (trial["start"] != i or trial["iterations"] > 200
                            or (data is b and not np.allclose(trial["initial_unit"], unit, atol=1.e-12, rtol=0.))):
                        raise ValueError(f"Unmatched start for {grade} / {weight}")
                z = np.asarray(fit["unit"])
                hits = [d.names()[i] for i in np.flatnonzero(d.mask(left["mode"])
                        & (np.minimum(z, 1. - z) <= 1.e-6) & (np.abs(z - d.origin) > 1.e-6))]
                pair[data["code"]] = dict(hits=hits, start=fit["start"],
                    rejected=sum(not s["feasibility"]["passed"] for s in fit["starts"]),
                    open_error=fit["screens"]["open_roundtrip"]["max_error"],
                    **{k: fit[k][weight]["loss"] for k in PARTS})
            pair["change"] = {k: 100. * (pair[CANDIDATE][k] / pair[CODE][k] - 1.) for k in PARTS}
            rows.append(pair)
    return rows


def summarize(rows):
    result = {}
    for key in ("all", *run.OBJECTIVES):
        group = [row for row in rows if key == "all" or row["weight"] == key]
        result[key] = {k: dict(a02=fmean(r[CODE][k] for r in group), b09=fmean(r[CANDIDATE][k] for r in group),
                               change=fmean(r["change"][k] for r in group),
                               wins=sum(r["change"][k] < 0. for r in group)) for k in PARTS}
    for code in (CODE, CANDIDATE):
        hits = Counter(h for row in rows for h in row[code]["hits"])
        result[code] = dict(hits=hits, total=sum(hits.values()), affected=sum(bool(r[code]["hits"]) for r in rows),
                            rejected=sum(r[code]["rejected"] for r in rows),
                            open_error=max(r[code]["open_error"] for r in rows))
    return result


def preview(d, model):
    @jax.jit
    def sample(unit, scene):
        theta = model.decode(unit, d.mask("aces"), d)
        rgb = model.grade(theta, scene, design=d, display=True)
        linear = aces.display_linear(rgb)
        return jnp.where(linear <= .0031308, 12.92 * linear, 1.055 * linear**(1. / 2.4) - .055)

    return sample


def plot(curves, limit, diagonal=False):
    parts = ['<svg viewBox="-4 -4 208 208" aria-hidden="true">',
             '<rect width="200" height="200" fill="#101418"/>',
             '<path d="M0 50H200 M0 100H200 M0 150H200 M50 0V200 M100 0V200 M150 0V200" stroke="#36424c"/>']
    if diagonal:
        parts.append('<path d="M0 200L200 0" stroke="#778591" stroke-dasharray="4 4"/>')
    for x, y, color in curves:
        points = " ".join(f"{200*u/limit:.3f},{200*(1-v/limit):.3f}" for u, v in zip(x, y, strict=True))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.6"/>')
    return "".join(parts) + "</svg>"


def page(a, b, rows, scores, photos):
    scene, files = b06_view._scene(photos, detail=b07_view._detail)
    programs = (preview(A02_1000, f9_model), preview(b09_model.Design.read(b["design"]), b09_model))
    yield b06_view._HEAD + "<title>A02_1000 and B09-024</title><style>" + b06_view._STYLE + """
    body{max-width:1100px}summary{cursor:pointer;padding:14px 0;overflow-wrap:anywhere}
    details{border-top:1px solid var(--line)}details[open]{padding-bottom:18px}
    img{aspect-ratio:432/256}.pair>*{min-width:0}.pair{gap:20px}
    @media(max-width:650px){article.pair{grid-template-columns:1fr}}
    </style></head><body><div class="kicker">Nine grades · Four starts · 200 steps per start</div>
    <h1><span class="warm">A02_1000</span> and <span class="cool">B09-024</span></h1>
    <p>Each grade has photographic and uniform fits. Lower modCAM16 UCS ΔE² is better.
    Negative changes favor B09. Each percentage averages the changes within pairs.
    The two error columns show arithmetic means.</p>
    <section><h2>Matched scores</h2><div class="scroll"><table>
    <thead><tr><th>Chart</th><th>Weights</th><th>A02_1000</th><th>B09-024</th>
    <th>Mean change</th><th>B09 wins</th></tr></thead><tbody>"""
    for part, label in (("holdout", "256 holdout"), ("validation", "Independent 512")):
        for weight in ("all", *run.OBJECTIVES):
            s = scores[weight][part]
            yield (f'<tr><td>{label}</td><td>{weight}</td><td>{s["a02"]:.4f}</td><td>{s["b09"]:.4f}</td>'
                   f'<td>{s["change"]:+.2f}%</td><td>{s["wins"]}/{18 if weight == "all" else 9}</td></tr>')
    yield "</tbody></table></div>"
    yield (f'<p>Exact slider stops away from reset across 18 fits · A02 {scores[CODE]["total"]} · '
           f'B09 {scores[CANDIDATE]["total"]}. This excludes response and travel tests.</p></section>')
    yield """<section><h2>Inspect a fit</h2>
    <p>Open a row to compare the same two photographs, shadow crops and exposure ramps.
    Open-output grades have curves only. Tone plots share a brightness scale within each pair.
    Appearance plots show the 25%, 50% and 75% saturation guides before compression.
    Lightness rises to each model’s own peak.</p>"""
    yield f'<p>Source images · {escape(" · ".join(files))}</p>'
    for r in rows:
        g, w = r["grade"], r["weight"]
        fits = [data["targets"][g]["values"][w] for data in (a, b)]
        limit = max(max(fit["curves"][k]) for fit in fits for k in ("input", "output"))
        opened = " open" if g == b06_view._GRADE and w == "photo" else ""
        yield (f'<details{opened}><summary>{escape(g)} · {w} &nbsp; '
               f'Holdout {r["change"]["holdout"]:+.2f}% · 512 {r["change"]["validation"]:+.2f}%'
               '</summary><article class="pair">')
        for fit, sample, code, color in zip(fits, programs, (CODE, CANDIDATE), ("warm", "cool"), strict=True):
            yield (f'<div><h3 class="{color}">{code.replace("A02-1000", "A02_1000")}</h3>'
                   f'<p>Holdout {r[code]["holdout"]:.5f} · 512 {r[code]["validation"]:.5f}</p>')
            if r["mode"] == "aces":
                rgb = np.asarray(sample(jnp.asarray(fit["unit"]), scene))
                if not np.isfinite(rgb).all():
                    raise ValueError(f"Nonfinite preview for {code} / {g} / {w}")
                yield f'<img alt="{code} grade preview" src="data:image/jpeg;base64,{b06_view._jpeg(rgb)}">'
            c = fit["curves"]
            guides = c["guides"]
            yield f'<div class="pair"><div>Tone · 0–{limit:.1f} J'
            yield plot([(c["input"], c["output"], f"var(--{color})")], limit, diagonal=True)
            yield '</div><div>Appearance · 0–1'
            yield plot([(x, guides["v"], col) for x, col in zip(
                guides["x"], ("#86c7ff", "#ffc785", "#80e7d7"), strict=True)], 1.)
            yield '</div></div><small>Exact stops · ' + escape(", ".join(r[code]["hits"]) or "none") + '</small></div>'
        yield "</article></details>"
    yield "</section></body></html>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("a02", "confirmed", "photos", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run.pin(0, 1)
    a = run.read(args.a02)
    b, = [data for path in args.confirmed.glob("*.json") if (data := run.read(path))["code"] == CANDIDATE]
    rows = compare(a, b)
    scores = summarize(rows)
    html = "\n".join(page(a, b, rows, scores, args.photos))
    report = dict(chart=a["chart"], validation_chart=a["validation_chart"], budget=a["budget"],
                  factors=b09_starts.FACTORS, summary=scores, pairs=rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
