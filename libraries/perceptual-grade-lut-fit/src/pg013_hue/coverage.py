"""Check what the review and public test images actually ask scene compression to do."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import jax
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw
import PyOpenColorIO as ocio

from .. import b21_render, review_render
from . import charts as c, render

TO_AP1 = review_render.XYZ_TO_RGB["ap1"]
FROM_AP1 = np.linalg.inv(TO_AP1)
TO_709 = review_render.XYZ_TO_RGB["rec709"]
ENTER = jax.jit(c.model.enter)


def outside(rgb):
    # Ignore tiny signed values from rounding half-float AP0 primaries.
    return rgb.min(-1) < -1.e-4 * np.abs(rgb).max(-1)


def stats(rgb, points):
    rgb = rgb.reshape(-1, 3)
    mask = np.abs(rgb).max(-1) > 1.e-7
    p = points.reshape(-1, 3)[mask]
    j = p[:, 0]
    xyz = rgb[mask] @ FROM_AP1.T
    valid = (j > 0.) & (j <= c.spec.neutral(10000.))
    h = np.degrees(np.arctan2(p[valid, 2], p[valid, 1]))
    ratio = np.hypot(p[valid, 1], p[valid, 2]) / c.capacity("ap1", j[valid], h)
    return dict(total=len(mask), nonblack=int(mask.sum()), measured=int(valid.sum()),
                outside_709=float(outside(xyz @ TO_709.T).mean()), negative_xyz=float(outside(xyz).mean()),
                outside_ap1=float(outside(rgb[mask]).mean()), nonpositive_j=float((j <= 0.).mean()),
                above_10000=float((j > c.spec.neutral(10000.)).mean()),
                above_twice=float((ratio > 2.).mean()), above_knee=float((ratio > .65).mean()),
                median=float(np.median(ratio)), p99=float(np.percentile(ratio,99)), peak=float(ratio.max()))


def reference_gamut_compression():
    # This OCIO fixed function acts directly in AP1. The surrounding ACES
    # look adds AP0 conversions. Do not hard-clip residual negative channels.
    transform = ocio.FixedFunctionTransform(
        style=ocio.FIXED_FUNCTION_ACES_GAMUT_COMP_13,
        params=[1.147, 1.264, 1.312, .815, .803, .880, 1.2])
    return ocio.Config.CreateRaw().getProcessor(transform).getDefaultCPUProcessor()


def source(name, path):
    with OpenEXR.File(str(path), separate_channels=True) as image:
        rgb = np.stack([image.channels()[k].pixels for k in "RGB"], axis=-1).astype(float)
        if len(image.parts) != 1 or not np.isfinite(rgb).all():
            raise ValueError("Expected a single-part, finite RGB image")
        header = image.header()
        chroma = header.get("chromaticities")
        info = dict(chromaticities=list(chroma) if chroma is not None else None,
                    display=np.asarray(header["displayWindow"]).tolist(),
                    data=np.asarray(header["dataWindow"]).tolist(),
                    size=list(rgb.shape[:2][::-1]))
    if name.startswith("aces-"):
        info["space"] = "ACES2065-1"
        rgb = rgb @ (TO_AP1 @ b21_render.AP0_TO_XYZ).T
    elif name == "wide":
        info["space"] = "Linear Rec.709"
        rgb = rgb @ (TO_AP1 @ np.linalg.inv(TO_709)).T
    elif name == "xy":
        info["space"] = "ACEScg"
    else:
        raise ValueError(f"Unknown EXR basis for {name}")
    return rgb, info


def scene(rgb, q, controls, rgc):
    if controls == "RGC":
        out = np.ascontiguousarray(rgb, dtype=np.float32).copy()
        rgc.applyRGB(out.reshape(-1, 3))
        return out
    if controls == "off":
        return rgb
    return c.decode(c.compress(q, c.LOOKS[controls], "ap1"), "ap1")


def treatment(rgb, q, out):
    # Evaluate protected colors separately from those needing compression.
    j = q[..., 0]
    valid = (np.abs(rgb).max(-1) > 1.e-7) & (j > 0.) & (j <= c.spec.neutral(10000.))
    inside = ~outside(rgb) & valid
    chromatic = inside & (np.hypot(q[..., 1], q[..., 2]) > .1 * j)
    redressed = outside(rgb) & valid
    m = np.linalg.norm(q[chromatic, 1:], axis=-1)
    adjusted = np.asarray(ENTER(out))
    new_m = np.linalg.norm(adjusted[chromatic, 1:], axis=-1)
    return dict(inside_colored=int(m.size), outside=int(redressed.sum()),
                remaining=int((outside(out) & redressed).sum()),
                retained=float(np.median(new_m / m)) if m.size else None)


def preview(rgb, display, path):
    # Run the same display transform after each scene operator. Downsample
    # in display-linear light only after rendering the original pixels.
    codes = display.codes("ACES", "ap1", rgb)
    path.write_bytes(render.encode_sdr(render.quantize(codes, False), display.profile))
    light = np.where(codes <= .04045, codes / 12.92, ((codes + .055) / 1.055)**2.4)
    size = np.array(codes.shape[:2][::-1])
    dims = tuple(np.maximum(1, np.rint(size * min([380, 212] / size))).astype(int))
    scaled = np.stack([np.asarray(Image.fromarray(v.astype(np.float32)).resize(dims, Image.Resampling.BOX))
                       for v in np.moveaxis(light, -1, 0)], axis=-1)
    return Image.fromarray(np.rint(render.to_srgb(scaled)*255.).astype(np.uint8))


def run(inputs, output, display, notices):
    images = output / "images"
    images.mkdir(exist_ok=True, parents=True)
    (output / "NOTICES.txt").write_bytes(notices.read_bytes())
    rgc = reference_gamut_compression()
    records = {}
    plate = Image.new("RGB", (4*392, 42 + len(inputs)*246), "#191919")
    draw = ImageDraw.Draw(plate)
    columns = {"off": "No scene compression", "RGC": "ACES 1.3 RGC",
               "full": "PG 0.1.3   /   Knee 0.65", "early": "PG 0.1.3   /   Knee 0"}
    for i, title in enumerate(columns.values()):
        draw.text((12+i*392,12), title, fill="#fafafa", font_size=17)
    names = {"aces-0062": "Rec.2020 sphere ramps", "aces-0063": "ACEScg lights",
             "aces-0070": "Spectral emitters", "xy": "CIE xy stress chart", "wide": "OpenEXR WideColorGamut"}
    for index, (name, path) in enumerate(inputs):
        rgb, info = source(name, Path(path))
        q = np.asarray(ENTER(rgb))
        records[name] = dict(**info, **stats(rgb, q), treatments={})
        y = 42 + index*246
        draw.text((12,y), f"{names[name]}   /   {name}   /   {info['space']}", fill="#ddd", font_size=14)
        for i, controls in enumerate(columns):
            out = scene(rgb, q, controls, rgc)
            records[name]["treatments"][controls] = treatment(rgb, q, out)
            tile = preview(out, display, images / f"{name}-{controls}.png")
            plate.paste(tile, (i*392 + (392-tile.width)//2, y+23+(212-tile.height)//2))
    plate.save(output / "charts.png", icc_profile=display.profile)
    points = []
    for panel in c.PANELS:
        p = panel.rows(0, panel.height).reshape(-1, 3)
        records[panel.name] = stats(c.decode(p, "ap1"), p)
        points.append(p)
    p = np.concatenate(points)
    records["PG-Hue-001"] = stats(c.decode(p, "ap1"), p)
    lines = ["# Source coverage before display rendering", "",
             "The contact sheet uses the same ACES 2.0 SDR view for all four columns. "
             "The two PG settings use full Strength, Density zero, and AP1. "
             "No display comparison or preference is inferred from these counts.", "",
             "![AP1 scene treatments rendered through ACES 2.0 SDR](charts.png)", "",
             "Open any treatment in the final table for the full-size 16-bit sRGB PNG. "
             "See [sources and licenses](NOTICES.txt).", "",
             "| Input | Outside Rec.709 | Outside AP1 | Negative XYZ D65 | J ≤ 0 | "
             "Above knee | Above 2× | Median | P99 | Peak |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in records.items():
        lines.append(f"| {name} | {r['outside_709']:.2%} | {r['outside_ap1']:.2%} | {r['negative_xyz']:.4%} | "
                     f"{r['nonpositive_j']:.2%} | {r['above_knee']:.2%} | {r['above_twice']:.4%} | "
                     f"{r['median']:.3g} | {r['p99']:.3g} | {r['peak']:.3g} |")
    lines += ["", "Fractions omit black (maximum absolute AP1 component ≤ 1e−7) and chart dividers. "
              "Outside means a channel is below −0.0001 times the maximum absolute component in that space. "
              "Negative XYZ flags extreme stimuli. Positive XYZ alone cannot establish physical realizability. "
              "The last five columns use M divided by local PG AP1 capacity at the same J and hue, "
              "only for 0 < J ≤ the neutral J at 10,000 nits. The knee is 0.65. "
              "All EXR measurements and previews use the stored data window at source exposure.", "",
              "## Preservation and compression in AP1", "",
              "Retention is the median M′/M for already in-gamut chromatic pixels (M > 0.1 J). "
              "Residual counts refer only to pixels originally outside AP1. Both measures exclude black "
              "and use the same positive, practical J range as the capacity measurements. These figures "
              "describe the scene signal before any ACES output transform or display clipping.", "",
              "| Input | Treatment | In-gamut chromatic count | M retained | Outside before | Still outside |",
              "|---|---|---:|---:|---:|---:|"]
    for name, _ in inputs:
        for label, r in records[name]["treatments"].items():
            retained = "—" if r["retained"] is None else f"{r['retained']:.1%}"
            lines.append(f"| {names[name]} | [{columns[label]}](images/{name}-{label}.png) | {r['inside_colored']} | "
                         f"{retained} | {r['outside']} | {r['remaining']} |")
    lines.append("")
    (output / "inputs.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    (output / "inputs.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("opendrt", "color", "output-dir", "notices"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--input", nargs=2, action="append", required=True)
    args = parser.parse_args()
    run(args.input, args.output_dir, render.Display(args.color, args.opendrt), args.notices)
