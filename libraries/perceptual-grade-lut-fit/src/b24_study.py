"""Compare released B22 and the B24 HK candidates through their standalone DCTLs."""

import argparse
import json
import os
from pathlib import Path
from shutil import copytree

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image, ImageDraw

from color_tools.color_core import linear, modcam16

from . import b20_short, b21_pixels, b24_frames as frames, review_render as render


SHOTS = ("Bypass", "B22", "B24-A", "B24-B", "B24-C", "B24-C2")
SETTINGS = {
    "full": frames.FULL,
    "full_dark": (1., .65, .35, 0),
    "partial": (.72, .55, 0., 0),
    "lift": (.72, .55, -.35, 0),
    "darken": (.72, .55, .35, 0),
    "clip": (.72, .55, 0., 1),
}
PREVIEW = (
    ("full", "Bypass", "Bypass"),
    ("full", "B22", "B22   /   Density 0"),
    ("full", "B24-C2", "B24-C2   /   Density 0"),
    ("full_dark", "B24-C2", "B24-C2   /   Density +0.35"),
)
REGIONS = {
    "blue": {
        "eyes": ((2080, 910, 720, 380), (2307, 1041)),
        "wing": ((827, 2771, 74, 52), (864, 2797)),
    },
    "ride": {
        "lamps": ((620, 795, 160, 100), (679, 843)),
    },
}
CAT = np.array(linear.CAT16)
WHITE = CAT @ linear.xyz(linear.D65)
AP1 = render.XYZ_TO_RGB["ap1"]


def appearance(xyz):
    cones = (xyz @ CAT.T) / WHITE
    # Within the response pole the reference encoder and opened chart agree.
    if np.max(np.abs(cones), initial=0.) * modcam16.viewing(203.)[0] > 27.13**(1/.42):
        raise ValueError("A trace reaches the opened response continuation")
    return modcam16.encode_cones(cones)


def inventory(scene):
    candidates = []
    outside = negative_y = 0
    for top in range(0, len(scene), frames.STRIP):
        tile = scene[top:top+frames.STRIP]
        outside += int(np.count_nonzero((tile @ AP1.T).min(axis=-1) < 0.))
        negative_y += int(np.count_nonzero(tile[..., 1] < 0.))
        # J_A can only be negative when at least one adapted cone is negative.
        candidates.append(tile[(tile @ CAT.T).min(axis=-1) < 0.])
    xyz = np.concatenate(candidates)
    chart = appearance(xyz)
    negative = chart.ja < 0.
    if not negative.any():
        raise ValueError("Expected signed lightness in this diagnostic frame")
    q = chart.q[negative]
    rgb = xyz[negative] @ AP1.T
    visible = appearance(np.maximum(rgb, 0.) @ np.linalg.inv(AP1).T).q

    def stats(values):
        hue = np.rad2deg(np.arctan2(values[:, 2], values[:, 1])) % 360.
        return dict(hk_percentiles_0_50_100=np.percentile(values[:, 0], [0, 50, 100]).tolist(),
                    median_hue_deg=float(np.median(hue)))

    return dict(width=scene.shape[1], height=scene.shape[0], outside_ap1=outside, negative_y=negative_y,
                negative_ja=int(negative.sum()), minimum_ja=float(chart.ja.min()),
                negative_ja_positive_xyz=int(np.count_nonzero((xyz[negative] > 0.).all(axis=1))),
                signed=stats(q), positive_ap1_reference=stats(visible))


def metrics(base, result, masks):
    a, b = b20_short.oklab(base), b20_short.oklab(result)
    y0, y1 = b21_pixels.luminance(base), b21_pixels.luminance(result)
    bright = base.max(axis=-1) >= 32
    black = result.max(axis=-1) < 16
    colored = bright & (np.linalg.norm(a[..., 1:], axis=-1) > .02) & (np.linalg.norm(b[..., 1:], axis=-1) > .02)
    hue = np.arctan2(b[..., 2], b[..., 1]) - np.arctan2(a[..., 2], a[..., 1])
    delta = np.abs((np.rad2deg(hue) + 180.) % 360. - 180.)
    gradients = [(np.diff(a[..., 0], axis=axis), np.diff(b[..., 0], axis=axis)) for axis in (0, 1)]
    report = {}
    for key, mask in masks.items():
        count = int(mask.sum())
        if not count:
            report[key] = dict(count=0)
            continue
        # Compare gradients on all edges touching the selected pixels.
        total = error = 0.
        edges = [mask[1:] | mask[:-1], mask[:, 1:] | mask[:, :-1]]
        for (a_grad, b_grad), edge in zip(gradients, edges):
            old, new = a_grad[edge], b_grad[edge]
            total += float(np.abs(old).sum() + np.abs(new).sum())
            error += float(np.abs(new-old).sum())
        visible = mask & bright
        hue_shift = delta[mask & colored]
        report[key] = dict(count=count, visible=int(visible.sum()), black=int((visible & black).sum()),
                           darker_than_half=int((visible & (y1 < .5*y0)).sum()),
                           brighter_than_double=int((visible & (y1 > 2.*y0)).sum()),
                           mean_lightness=float(b[..., 0][mask].mean()),
                           chromatic=hue_shift.size, median_hue_shift=float(np.median(hue_shift)) if hue_shift.size else None,
                           detail_agreement=1. - error/total if total else None)
    return report


def trace(xyz, rgb, positions):
    values = np.asarray([xyz[i] for i in positions])
    chart = appearance(values)
    return [dict(xyz=values[n].tolist(), ap1=rgb[i].tolist(), ja=float(chart.ja[n]), hk=float(chart.q[n, 0]))
            for n, i in enumerate(positions)]


def sheet(args, area, view, bounds, images):
    x, y, w, h = bounds
    zoom = max(1, 490//w)
    width, height = w*zoom, h*zoom
    pitch = width + 8
    canvas = Image.new("RGB", (pitch*len(SHOTS)+8, (height+36)*len(SETTINGS)+62), "#171717")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), f"{area}   /   {view}   /   AP1   /   ({x}, {y})   {w} x {h} at {zoom}x",
              font_size=20, fill="white")
    for col, role in enumerate(SHOTS):
        draw.text((8 + pitch*col, 33), role, font_size=19, fill="white")
    for row, (setting, (strength, knee, density, clip)) in enumerate(SETTINGS.items()):
        top = 60 + row*(height+36)
        title = f"Strength {strength:g}     Knee {knee:g}     Density {density:+g}     Clip Negative {'on' if clip else 'off'}"
        draw.text((8, top), title, font_size=16, fill="#d0d0d0")
        for col, role in enumerate(SHOTS):
            tile = Image.fromarray(images[setting, role])
            if not row:
                tile.save(args.output_dir / "native" / f"{area}-{view}-{role}.png", icc_profile=args.icc)
            canvas.paste(tile.resize((width, height), Image.Resampling.NEAREST), (8 + pitch*col, top+24))
    canvas.save(args.output_dir / f"{area}-{view}.png", icc_profile=args.icc)
    if area == "eyes":
        # Two native-resolution comparisons fit side by side on a laptop.
        panel = Image.new("RGB", (2*w+36, 2*h+138), "#181d24")
        draw = ImageDraw.Draw(panel)
        draw.text((12, 8), f"Forward AP1    /    {view}    /    Strength 1    /    Knee 0.65    /    Clip Negative off",
                  font_size=20, fill="#bfcbd6")
        for i, (setting, role, caption) in enumerate(PREVIEW):
            px = 12 + (i % 2)*(w+12)
            py = 74 + (i // 2)*(h+48)
            draw.text((px, py-30), caption, font_size=20, fill="white")
            panel.paste(Image.fromarray(images[setting, role]), (px, py))
        panel.save(args.output_dir / f"preview-{view}.png", icc_profile=args.icc)


def inspect(args, scene, area, bounds, focus):
    x, y, w, h = bounds
    xyz = scene[y:y+h, x:x+w]
    ja = appearance(xyz).ja
    positions = [(focus[1]-y, focus[0]-x+i) for i in (-1, 0, 1)]
    masks = {"negative": ja < 0., "near": (ja >= 0.) & (ja < 1.), "crop": np.ones_like(ja, bool)}
    if not masks["negative"].any():
        raise ValueError(f"{area} no longer covers the signed pixels")
    images = {view: {} for view in frames.VIEWS}
    rows = {}
    for setting, controls in SETTINGS.items():
        rows[setting] = {}
        for role in SHOTS:
            host = args.host.get(role)
            # Always compare to the original scene, including on the Clip Negative row.
            if not host and role != "Bypass":
                raise ValueError(f"Missing {role}")
            result, rgb = frames.grade(xyz, host, controls)
            samples = trace(result, rgb, positions)
            row = dict(samples=samples, outside_ap1=int((rgb.min(axis=-1) < -1.e-6).sum()))
            for view, tiles in images.items():
                image = frames.display(rgb, view, args.processors, args.opendrt)
                tiles[setting, role] = image
                row[view] = metrics(tiles[setting, "Bypass"], image, masks)
                for i, position in enumerate(positions):
                    samples[i][view] = image[position].tolist()
            rows[setting][role] = row
    for view, tiles in images.items():
        sheet(args, area, view, bounds, tiles)
    return dict(bounds_xywh=bounds, samples_xy=[(x+col, y+line) for line, col in positions], rows=rows)


def summary(report):
    yield "# B24 signed blue comparison\n"
    yield "The columns show the original scene, released B22 and four B24 proposals under Forward AP1."
    yield "The open Grade is at reset. Bypass always displays the original signed scene, including on the clipping row."
    yield "The display views are ACES 2.0 SDR and OpenDRT v1.1.0 Standard at 100 nits, encoded as sRGB PNGs.\n"
    yield "Start with the [ACES preview](preview-ACES.png) or [OpenDRT preview](preview-OpenDRT.png)."
    yield "A preserves signed HK brightness and appearance hue. B guides collapsed colors toward the positive RGB hue."
    yield "C adds a brightness bound. C2 compresses the positive signal and fades the signed residual in linear RGB."
    yield "The sheets show six matched settings. The native folder contains the first row at 1:1."
    yield "Coordinates start at the top left. The metrics file includes the center of each probe and its horizontal neighbors.\n"
    yield "Black counts pixels below 16 in every sRGB channel. Dark and bright count losses over half or gains beyond twice the original linear display luminance."
    yield "These counts require a bypass peak of at least 32 on the 0–255 scale. Hue is the median absolute OKLab angle change where both chromas exceed 0.02."
    yield "Lightness is mean OKLab L. Detail compares horizontal and vertical L gradients touching the mask, with 1 for exact agreement and 0 for complete loss or reversal.\n"
    yield "## B24-C2 brightness in the eyes at full Strength and Knee 0.65\n"
    yield "| View | Density | Visible | Black | Dark | Bright | Detail |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for view in frames.VIEWS:
        for setting in ("full", "full_dark"):
            stats = report["regions"]["eyes"]["rows"][setting]["B24-C2"][view]["negative"]
            counts = [str(stats[k]) for k in ("visible", "black", "darker_than_half", "brighter_than_double")]
            yield (f"| {view} | {SETTINGS[setting][2]:g} | " + " | ".join(counts)
                   + f" | {stats['detail_agreement']:.3f} |")
    yield ""
    yield "## Detail under C and C2 at Density zero\n"
    yield "Negative covers input J_A below zero. Near covers 0 ≤ J_A < 1. Crop includes every pixel in the named region."
    yield "An em dash indicates an empty mask or no measurable gradient. Both rows have Clip Negative disabled.\n"
    yield "| Region | View | Strength | Knee | Design | Negative | Near | Crop |"
    yield "|---|---|---:|---:|---|---:|---:|---:|"
    for area, probe in report["regions"].items():
        for view in frames.VIEWS:
            for setting in ("full", "partial"):
                strength, knee, _, _ = SETTINGS[setting]
                for role in ("B24-C", "B24-C2"):
                    row = probe["rows"][setting][role][view]
                    scores = [row[key].get("detail_agreement") for key in ("negative", "near", "crop")]
                    values = ["—" if v is None else f"{v:.3f}" for v in scores]
                    yield f"| {area} | {view} | {strength:g} | {knee:g} | {role} | " + " | ".join(values) + " |"
    yield ""
    yield "## Pixels with negative input J_A at Strength 1, Knee 0.65, Density 0\n"
    for area, probe in report["regions"].items():
        for view in frames.VIEWS:
            yield f"### [{area} under {view}]({area}-{view}.png)\n"
            yield "| Design | Pixels | Visible | Black | Dark | Bright | Lightness | Hue shift (deg) | Detail |"
            yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
            for role, result in probe["rows"]["full"].items():
                stats = result[view]["negative"]
                numbers = [stats[k] for k in ("count", "visible", "black", "darker_than_half", "brighter_than_double",
                                              "mean_lightness", "median_hue_shift", "detail_agreement")]
                values = ["—" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v) for v in numbers]
                yield "| " + " | ".join([role] + values) + " |"
            yield ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    crops = command.add_parser("crops")
    frames.inputs(crops)
    pack = command.add_parser("pack")
    pack.add_argument("crops", type=Path)
    pack.add_argument("frames", nargs=len(SHOTS), type=Path)
    for action in (crops, pack):
        action.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    if args.command == "pack":
        copytree(args.crops, output, dirs_exist_ok=True)
        for source in args.frames:
            copytree(source, output / "frames", dirs_exist_ok=True)
        return

    (output / "native").mkdir(parents=True, exist_ok=True)
    args.host = dict(args.host)
    args.processors = render.processors(args.color)
    args.icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
    report = dict(settings_strength_knee_density_clip=SETTINGS, inputs={}, regions={})
    for key, regions in REGIONS.items():
        source = getattr(args, key)
        scene = frames.read(source)
        report["inputs"][key] = dict(file=source.name, sha256=render.fingerprint(source), **inventory(scene))
        for area, (bounds, focus) in regions.items():
            report["regions"][area] = inspect(args, scene, area, bounds, focus)
        del scene
    (output / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    (output / "summary.md").write_text("\n".join(summary(report)))


if __name__ == "__main__":
    main()
