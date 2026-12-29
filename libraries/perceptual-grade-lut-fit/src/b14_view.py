"""Offline comparison of the sampled T12 and T14 curves and paired chart errors."""
import argparse
from html import escape
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, alt_order_run as run, alt_tone, b02_tone, b13_model, b14_model
from .b14_report import BASE, MATCHED, PLACED, LABELS


COLORS = {BASE: "#ffbb75", MATCHED: "#6ddacc", PLACED: "#b2adff"}


def samples(row, controls, grid):
    baseline = row["code"] == BASE
    backend = b13_model if baseline else b14_model
    d = backend.Design(**row["design"], variant=row["variant"])
    theta = d.reset.copy()
    for i, name in enumerate(("shadows", "midtones", "highlights"), 9):
        theta[i] *= 2. ** controls.get(f"input_{name}_ev", 0.)
    theta[alt_tone.SHADOW] = controls["shadow_contrast" if baseline else "toe_contrast"]
    theta[alt_tone.FIT] = controls.get("midtone_contrast", 0.)
    curve = backend.prepare(jnp.asarray(theta), alt_order_knots.knots(d.locations)[0], d.variant)
    y = b02_tone.remap(grid, curve, 12) if baseline else b14_model.remap(grid, curve)
    return np.asarray(y), np.asarray(curve[0]), np.asarray(curve[1])


def plot(curves, grid, limit):
    def pos(value):
        return 40 + 400 * value / limit

    def point(x, y):
        return f"{pos(x):.2f},{480 - pos(y):.2f}"

    yield '<svg viewBox="0 0 468 490" role="img" aria-label="Output versus input brightness">'
    for v in np.linspace(0., limit, 5):
        yield f'<path stroke="#3b4650" d="M40 {pos(v)}h400 M{pos(v)} 40v400"/>'
        yield f'<text x="{pos(v)}" y="461">{v:g}</text><text x="20" y="{485-pos(v)}">{v:g}</text>'
    yield '<path stroke="#8996a2" stroke-dasharray="4 5" d="M40 440L440 40"/>'
    yield '<text x="240" y="23">Output H–K brightness</text><text x="240" y="485">Input H–K brightness</text>'
    for code, (y, xs, ys) in curves.items():
        # Include the actual intersection with the top of the zoomed view.
        stop = min(limit, np.interp(limit, y, grid))
        x = np.r_[grid[grid < stop], stop]
        points = " ".join(point(a, b) for a, b in zip(x, np.interp(x, grid, y)))
        dash = 'stroke-dasharray="7 4"' if code == BASE else ""
        yield f'<polyline fill="none" stroke="{COLORS[code]}" stroke-width="2.6" {dash} points="{points}"/>'
        for a, b in zip(xs, ys):
            if a <= limit and b <= limit:
                yield f'<circle cx="{pos(a)}" cy="{480-pos(b)}" r="4" fill="{COLORS[code]}"/>'
    yield "</svg>"


def page(models):
    yield """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>T14 · Toe Slope</title>
<style>
body{margin:32px auto;padding:0 16px;max-width:1024px;background:#13191f;color:#eff4f2;
font:15px/1.5 system-ui;font-variant-numeric:tabular-nums}p,text{color:#b8c6cc;fill:#b8c6cc}
h1,h2{letter-spacing:-.04em;margin-bottom:0}input{position:absolute;opacity:0}label{
display:inline-block;background:#26313a;cursor:pointer;padding:6px 13px;border-radius:6px;margin:4px}
input:checked+label{background:#b8f7ec;color:#152326}input:focus-visible+label{outline:2px solid white}
figure{display:none;margin:16px 0}svg{width:100%;text-anchor:middle;font-size:14px}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px}div{overflow:auto}
table{width:100%;white-space:nowrap;text-align:right;border-collapse:collapse}
td,th{padding:8px;border-bottom:1px solid #36424a}td:first-child,th:first-child{text-align:left}
@media(max-width:680px){section{grid-template-columns:1fr}}
"""
    steps = range(-3, 4)
    for i, _ in enumerate(steps):
        yield f"#s{i}:checked~#v{i}{{display:block}}"
    yield """</style><body><h1>What changes when the Shadows anchor goes away?</h1>
<p>Compare equal edits in stops with all other controls at reset. Both curves use T12’s Midtones and
Highlights destinations. The second chart magnifies the first eight brightness units.</p>
<b style="color:#ffbb75">T12 · Shadow Contrast</b> &nbsp; <b style="color:#6ddacc">T14 · Toe Slope</b>
<p>The dashed diagonal is identity. The dots mark the knots. Choose a slope adjustment.</p>"""
    for i, v in enumerate(steps):
        checked = "checked" if v == 1 else ""
        yield f'<input type="radio" name="edit" id="s{i}" {checked}><label for="s{i}">{v:+d}</label>'
    grid = np.unique(np.r_[np.linspace(0., 8., 401), np.linspace(0., 100., 501)])
    for i, v in enumerate(steps):
        controls = dict(shadow_contrast=v, toe_contrast=v)
        curves = {k: samples(models[k], controls, grid) for k in (BASE, MATCHED)}
        yield f'<figure id="v{i}"><section>'
        for limit in (100., 8.):
            yield from plot(curves, grid, limit)
        yield "</section></figure>"
    yield """<h2>Short fits against T12</h2><p>Each row compares the full fitted Grade. Negative percentages
favor T14. The refit moves Midtones and Highlights independently. Transition is free on display looks.
Open looks bypass Capacity. Each weighting counts equally.</p>"""
    for code in (MATCHED, PLACED):
        r = models[code]["free"]["vs_t12"]
        yield f'<h3 style="color:{COLORS[code]}">{LABELS[code]}</h3>'
        yield (f'<p>Holdout {r["holdout"]:+.2f}% · Independent {r["validation"]:+.2f}% · '
               f'{r["wins"]} of {r["count"]} holdout wins</p>')
        yield '<details><summary>All paired changes</summary><div><table>'
        yield '<tr><th>Look</th><th>Weight</th><th>Holdout</th><th>Independent</th></tr>'
        for item in r["pairs"]:
            yield (f'<tr><td>{escape(item["grade"])}</td><td>{item["weight"]}</td>'
                   f'<td>{item["holdout"]:+.2f}%</td><td>{item["validation"]:+.2f}%</td></tr>')
        yield '</table></div></details>'
    yield '</body></html>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run.pin(0, 4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "index.html").write_text("\n".join(page(run.read(args.study)["models"])))


if __name__ == "__main__":
    main()
