"""Private, matched comparisons. Nothing generated here goes on the review server."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from xml.sax.saxutils import escape

import numpy as np

from . import charts as c
from .metrics import HUES, NITS, RADII, STEP

COLORS = ("#2166ac", "#c33e06", "#009071", "#995dac", "#876510", "#606770")
LOOKS = ("full", "bright", "dark", "early", "late")
NAMES = dict(off="Off", full="D 0", bright="D −0.6", dark="D +1", early="K 0", late="K 0.99999")


def svg(path, title, panels):
    """Keep extrema within every pixel column. Hue increases from 0 to 360."""
    height = 62 + 237 * len(panels)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 {height}" width="1240" height="{height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<style>text {font:15px sans-serif; fill:#213041} .title {font:bold 22px sans-serif}</style>',
           f'<text class="title" x="28" y="34">{escape(title)}</text>']
    for i, (caption, lines) in enumerate(panels):
        top = 94 + 237 * i
        high = max(float(max(y)) for _, y in lines) or 1.
        out.append(f'<text x="28" y="{top-15}" font-weight="bold">{escape(caption)}</text>')
        for t in range(3):
            y = top + 78*t
            out.append(f'<path stroke="#d4dce5" d="M85 {y}h1080"/>')
            out.append(f'<text x="76" y="{y+5}" text-anchor="end">{high*(1-t/2):.3g}</text>')
        for t in range(0, 361, 30):
            x = 85 + 3*t
            out.append(f'<path stroke="#e4e9ee" d="M{x} {top}v156"/>')
            out.append(f'<text x="{x}" y="{top+177}" text-anchor="middle">{t}°</text>')
        for k, (label, series) in enumerate(lines):
            color = COLORS[k]
            x = 435 + 133*k
            out.append(f'<path stroke="{color}" stroke-width="3" d="M{x} {top-20}h20"/>')
            out.append(f'<text x="{x+25}" y="{top-15}">{escape(label)}</text>')
            # Bucket min and max in occurrence order, with one extra wrap point.
            buckets = series.reshape(-1, 8)
            points = np.sort([buckets.argmin(axis=1), buckets.argmax(axis=1)], axis=0)
            idx = np.unique(points + 8 * np.arange(len(buckets)))
            coords = " ".join(f"{85+3*HUES[p]:.2f},{top+156-156*series[p]/high:.2f}" for p in idx)
            out.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.4" '
                       f'points="{coords} 1165,{top+156-156*series[0]/high:.2f}"/>')
    path.write_text("\n".join([*out, "</svg>"]) + "\n")


def geometry_summary(data):
    rows, bounds = data["rows"], data["boundaries"]
    peak = max(bounds, key=lambda b: max(b["loss"], b["excess"]))
    kinds = Counter(r[k]["kind"] for r in rows for k in ("refinement", "step_refinement") if k in r)
    def edge_peak(is_primary):
        edges = [(abs(e["atlas"][0]), b["nits"], e)
                 for b in bounds for e in b["edges"] if e["primary"] == is_primary]
        _, nits, e = max(edges, key=lambda item: item[0])
        return dict(nits=nits, **e)
    def worst(look):
        subset = [r for r in rows if r["setting"] == look]
        return dict(step=max(subset, key=lambda r: r["step"]["peak"]), bend=subset[0],
                    max_gain=max(r["max_gain"] for r in subset))
    return dict(rings=len(rows), excluded=data["excluded"], rays=sum(b["rays"] for b in bounds),
                reentries=sum(b["reentries"] for b in bounds), grazing=sum(b["grazing"] for b in bounds),
                error_nits=peak["nits"], error_hue=peak["worst_hue"], max_loss=max(b["loss"] for b in bounds),
                max_excess=max(b["excess"] for b in bounds), primary=edge_peak(True), cell=edge_peak(False),
                direct_kinds=Counter(b["direct_refinement"]["kind"] for b in bounds),
                atlas_kinds=Counter(b["atlas_refinement"]["kind"] for b in bounds),
                max_hue_drift=max(r["hue_drift"] for r in rows), max_gain=max(r["max_gain"] for r in rows),
                reversals=sum(r["reversals"] for r in rows), kinds=kinds, worst=rows[0],
                limits=data["limits"], looks={k: worst(k) for k in c.LOOKS})


def comparison(a, b):
    """One observation per common (J, M) ring. Exclude out-of-contract rings symmetrically."""
    def index(rows):
        return {(r["nits"], r["radius"]): r for r in rows if .1 <= r["nits"] <= 1000.}
    left, right = index(a), index(b)
    shared = sorted(left.keys() & right.keys())
    if not shared:
        raise ValueError("No matched rings")
    def compare(fn):
        x = [fn(left[k]) for k in shared]
        y = [fn(right[k]) for k in shared]
        return dict(median_a=median(x), median_b=median(y), median_change=median(j-i for i, j in zip(x, y)),
                    max_a=max(x), max_b=max(y), increased=sum(j>i for i, j in zip(x, y)),
                    decreased=sum(j<i for i, j in zip(x, y)))
    return dict(rings=len(shared), step=compare(lambda r: r["png"]["step"]["peak"]),
                bend=compare(lambda r: r["png"]["bend"]["peak"]),
                plateau=compare(lambda r: r["png"]["plateau"]), travel=compare(lambda r: r["png"]["travel"]),
                pre=compare(lambda r: r["before"]["step"]["peak"]))


def display_summary(rows):
    panel = [r for r in rows if .1 <= r["nits"] <= 1000.]
    reverse = sum(r["before"]["reversals"] for r in panel)
    valid = sum(r["before"]["valid_hues"] for r in panel)
    return dict(rings=len(rows), panel_rings=len(panel), reversals=reverse, chromatic=valid,
                pre_peak=max(panel, key=lambda r: r["before"]["step"]["peak"]),
                png_peak=max(panel, key=lambda r: r["png"]["step"]["peak"]),
                pre_refined=next(r for r in rows if "step_refinement" in r),
                max_encoding=max(r["rounding"]["peak"] for r in panel),
                plateau=mean(r["png"]["plateau"] for r in panel),
                **{k: mean(r[k] for r in panel) for k in ("floor","ceiling","negative","black","white")})


def plots(space, folder, output):
    with np.load(folder / "curves.npz") as curves:
        panels = [("M at first RGB exit and atlas capacity",
                   [("Exit", curves["direct"]), ("Atlas", curves["atlas"])]),
                  ("Absolute relative error (%)", [("Atlas", abs(curves["atlas"] / curves["direct"] - 1.) * 100.)])]
        for col, metric, looks in ((0, "Output J / input J", LOOKS[:3]), (1, "M / E(J)", LOOKS)):
            panels.append((metric + "   ·   32×", [(NAMES[k], curves[f"{k}_32.0"][:, col]) for k in looks]))
        svg(output / f"{space}.svg", space + "   /   36.54 nits   /   PG geometry by input hue", panels)
    if space == "rec2020":
        return
    traces = {}
    for look in c.LOOKS:
        with np.load(folder.parent / (space + "-" + look) / "display.npz") as v:
            traces[look] = dict(v)
    for view, native in c.NATIVE.items():
        if native != space:
            continue
        units = "ΔEITP" if view in c.HDR else "100 × Oklab"
        panels = []
        for radius in (.5, 32.):
            for k, title in enumerate(("Step", "Second difference")):
                key = f"{view}_{radius}"
                panels.append((f"{title}   ·   {radius:g}×", [(NAMES[l], traces[l][key][k]) for l in LOOKS]))
        svg(output / f"{view}.svg", f"{view}   /   36.54 nits   /   {units}   /   RGB16 at 0.05°", panels)
    if space == "ap1":
        panels = []
        for names, units in ((c.SDR, "100 × Oklab"), (c.HDR, "ΔEITP")):
            for look in ("off", "full"):
                panels.append((f"{look.title()}   ·   {units}", [(v.removesuffix("_HDR"), traces[look][v+"_32.0"][0])
                                                                  for v in names]))
        svg(output / "matched.svg", "AP1   /   36.54 nits   /   32×   /   Matched display steps", panels)


def markdown(summary):
    lines = ["# PG-Hue-001 · Private gradient audit", "",
             "Study " + summary["study_id"], "",
             "## How to read this report", "",
             "PG 0.1.3 Output alone receives positive J and signed opponent coordinates. "
             "Each ring fixes J and M while h increases through 360° in 0.05° steps including the wrap. "
             "E(J) bounds all three interpolated capacities at that J. Radius is M/E(J). "
             "No clipping precedes the display transform. Negative scene channels are intentional.",
             "", "## Scene geometry", "",
             "Step measures distance between adjacent points in (J′/J, M′/E(J)). "
             "Bend measures the norm of the vector second difference. "
             "Rings that would query either atlas above 10,000 neutral-equivalent nits are excluded in full.",
             "", "| Space | Rings | Excluded | Exit probes | Re-entries | Grazing | Max shortfall | Max excess | Worst nits / hue |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    spaces = summary["spaces"]
    for space, s in spaces.items():
        lines.append(f"| [{space}]({space}.svg) | {s['rings']} | {s['excluded']} | {s['rays']} | "
                     f"{s['reentries']} | {s['grazing']} | {s['max_loss']:.4%} | {s['max_excess']:.4%} | "
                     f"{s['error_nits']:g} / {s['error_hue']:.4f}° |")
    lines += ["", "The exit reference traces signed RGB until the first channel reaches zero. "
              "It also checks for later re-entry. The table interpolates reciprocal capacity. "
              "Cells share endpoints, so one-sided values agree there even if their slopes differ. "
              "At positive J and finite M, the shoulder, gain, density shift and second lookup "
              "compose continuous functions when capacities are positive. Hue is preserved for M′ > 0. "
              "At zero Density the lookup uses fixed J. At other settings J changes with the compressed fraction.",
              "", "For full Strength and M → ∞, J′ = J·2^(−2D) and M′ = B(J′,h). "
              "Partial strength leaves an unbounded M term. The finite 32× diagnostic is distinct from that limit.", ""]
    for space, s in spaces.items():
        top = s["worst"]
        lines += [f"### {space}", "",
                  f"Maximum hue drift {s['max_hue_drift']:.3g}°. Reversals {s['reversals']}. "
                  f"Maximum M′/M {s['max_gain']:.9g}. "
                  f"Largest bend {top['bend']['peak']:.5g} at {top['bend']['hue']:.2f}°, "
                  f"{top['nits']:g} nits and {top['radius']:g}× with {top['setting']}.",
                  "", "Refined step and bend witnesses · " +
                  ", ".join(f"{n} {kind}" for kind, n in sorted(s["kinds"].items())) + ".",
                  "", "Largest change of slope at ±0.0001°, expressed in E(J) per degree. "
                  "The direct value is evaluated at the same hue as the table knot. "
                  "A shifted primary can give a much smaller direct value here.", ""]
        for label in ("primary", "cell"):
            p = s[label]
            lines.append(f"- {label.title()} at {p['hue']:.5f}°, {p['nits']:g} nits · "
                         f"atlas {p['atlas'][0]:.5g}, direct {p['direct'][0]:.5g}")
        lines += ["", "| Setting | Peak step | Peak bend | Bend hue | Nits | Radius | Refined bend |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for name, look in s["looks"].items():
            r = look["bend"]
            lines.append(f"| {name} | {look['step']['step']['peak']:.5g} | {r['bend']['peak']:.5g} | "
                         f"{r['bend']['hue']:.2f}° | {r['nits']:g} | {r['radius']:g}× | {r['refinement']['kind']} |")
        limits = [r for r in s["limits"] if r["nits"] == 36.54]
        lines += ["", "Maximum relative M gap from the limit at 36.54 nits, 32× and Knee 0.65 · " +
                  ", ".join(f"D {r['density']:g} → {r['peak_relative_m_gap']:.2%}" for r in limits) + ".", ""]
    lines += ["## Display behavior", "",
              "The following comparisons use common lightness levels from 0.1 to 1,000 nits. "
              "Distances are 100 × Euclidean Oklab for sRGB and ΔEITP for PQ. Compare only within a range. "
              "Pre is the largest step after the display transform and before PNG encoding. "
              "PNG is the largest reconstructed RGB16 step. Round is the largest displacement from encoding. "
              "Plateau counts identical neighboring pixels. Rail counts any channel at zero or the ceiling, separately. "
              "Black and white count all channels together. Negative counts scene pixels with a channel below zero. "
              "Reverse counts float display hue steps below −0.01° with both chromas above 1 metric unit. "
              "ICtCp hue here uses the weighted Cp and −Ct axes. These counts depend on the coordinate system.",
              "", "| View | Space | Setting | Pre | PNG | Nits / radius / hue at PNG peak | Round | Plateau | "
              "Rail low / high | Black / white | Negative | Reverse / valid |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, s in sorted(summary["display"].items(), key=lambda kv: kv[0].split("/")[::-1]):
        space, look, view = label.split("/")
        r = s["png_peak"]
        link = view if space == c.NATIVE[view] else "matched"
        lines.append(f"| [{view}]({link}.svg) | {space} | {look} | {s['pre_peak']['before']['step']['peak']:.4g} | "
                     f"{r['png']['step']['peak']:.4g} | {r['nits']:g} / {r['radius']:g}× / {r['png']['step']['hue']:.2f}° | "
                     f"{s['max_encoding']:.3g} | {s['plateau']:.2%} | {s['floor']:.1%} / {s['ceiling']:.1%} | "
                     f"{s['black']:.2%} / {s['white']:.2%} | {s['negative']:.2%} | {s['reversals']} / {s['chromatic']} |")
    lines += ["", "## Actual chart pixels", "",
              "The largest horizontal step in each image, omitting panel edges and gutters. "
              "Coordinates start at (0,0) in the upper left and identify the first pixel. "
              "The last column follows the local curvature near that pair before RGB16 encoding. "
              "The JSON retains each panel separately with scene RGB, output J and M, float display "
              "values, final codes and five refinement scales.", "",
              "| Rendition | Panel | x / y | Input hue | Nits | Radius | Float step | PNG step | Refinement |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, panels in sorted(summary["panels"].items()):
        panel = max(panels, key=lambda p: panels[p]["peak"])
        w = panels[panel]
        lines.append(f"| {name} | {panel} | {w['x']} / {w['y']} | {w['hues'][0]:.3f}° | {w['nits']:.4g} | "
                     f"{w['radius']:.3g}× | {w['float_step']:.4g} | {w['peak']:.4g} | {w['refinement']['kind']} |")
    lines += ["", "### Local checks on persistent step candidates", "",
              "Divide the original pixel interval by four six times, following the largest display step. "
              "The following columns use the finest interval whose endpoints still differ at float32 input. "
              "PG measures (J′/J, a′/E, b′/E) distance. Relative RGB divides the scene step by the larger "
              "endpoint norm. Peer steps use the exact same scene colors, at the same display range. "
              "A large display step alongside a small scene step localizes the change downstream. "
              "Finite precision or a very steep continuous response can mimic a value jump.", "",
              "| Rendition | Panel | Width (°) | PG | Relative RGB | Display | Peers |",
              "|---|---|---:|---:|---:|---:|---|"]
    for name, panels in sorted(summary["panels"].items()):
        for label, w in panels.items():
            if "probe" not in w:
                continue
            usable = [r for r in w["probe"] if r["distinct_float32"]]
            if not usable:
                continue
            r = usable[-1]
            peers = ", ".join(f"{k} {v:.3g}" for k, v in r["peers"].items())
            lines.append(f"| {name} | {label} | {r['end']-r['start']:.3g} | {r['pg_step']:.3g} | "
                         f"{r['relative_rgb_step']:.3g} | {r['display_step']:.3g} | {peers} |")
    lines += ["", "## Paired differences", "",
              "Each line uses the same input rings on both sides. Each Δ is the median right minus left "
              "within rings. Travel sums perceptual steps around a ring. Collapsing to a single color "
              "reduces step size at the cost of travel. These diagnostics do not rank visual preference.",
              "", "| First | Second | Rings | Peak step Δ | Peak bend Δ | Plateau Δ | Travel Δ |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary["comparisons"]:
        lines.append(f"| {row['left']} | {row['right']} | {row['rings']} | {row['step']['median_change']:+.4g} | "
                     f"{row['bend']['median_change']:+.4g} | {row['plateau']['median_change']:+.3%} | "
                     f"{row['travel']['median_change']:+.4g} |")
    lines += ["", "## Limits of the evidence", "",
              "On the uniform sweeps, refinement follows the strongest local second difference from 0.025° to 0.00009765625°. "
              "On the charts it starts at half a pixel and uses the panel’s own angular pitch. "
              "Orders near 0 suggest a persistent step, near 1 a change in slope, and near 2 smooth curvature. "
              "The refinement floor is 1e−11 for scene geometry and 0.001 for float display buffers. "
              "Finite precision and nearby features limit this classification. A jump candidate requires inspection. "
              "The chart stresses extreme signed RGB, including values that do not occur in photographs. "
              "The display audit measures source codes. Hardware, browser color management, zoom and viewing "
              "conditions can all change what a viewer sees.", ""]
    return "\n".join(lines)


def report(inputs, key, output):
    if key["chart"] != c.contract() or key["atlas"] != sha256(c.TABLE.tobytes()).hexdigest():
        raise ValueError("Report and review have different inputs")
    output.mkdir(parents=True, exist_ok=True)
    spaces, display, panels = {}, {}, {}
    for space in c.SPACES:
        folder = inputs / space
        geometry = json.loads((folder / "geometry.json").read_text())
        spaces[space] = geometry_summary(geometry)
        plots(space, folder, output)
    for folder in sorted(inputs.glob("*-*")):
        data = json.loads((folder / "display.json").read_text())
        if data["pipeline"] != key["pipeline"]:
            raise ValueError("Inconsistent review and display audit pipelines")
        for view, rows in data["views"].items():
            name = "/".join((data["gamut"], data["look"], view))
            display[name] = rows
            panels[name] = data["panels"][view]
    if set(display) != set(key["sources"]):
        raise ValueError("Missing display measurements")
    pairs = []
    for hdr in (False, True):
        for factor, a, b in c.comparisons(hdr):
            left, right = "/".join(a), "/".join(b)
            pairs.append(dict(left=left, right=right, factor=factor, **comparison(display[left], display[right])))
    summary = dict(study_id=key["study_id"], model=key["chart"], pipeline=key["pipeline"], atlas=key["atlas"],
                   degrees=STEP, nits=NITS, radii=RADII, spaces=spaces,
                   display={k: display_summary(v) for k, v in display.items()}, panels=panels, comparisons=pairs)
    (output / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    (output / "report.md").write_text(markdown(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("key", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report(args.measurements, json.loads(args.key.read_text()), args.output_dir)
