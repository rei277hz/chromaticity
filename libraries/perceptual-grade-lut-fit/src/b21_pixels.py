"""Trace annotated B21 pixels in linear and display coordinates before JPEG encoding."""

import argparse
import json
import os
from pathlib import Path
import re

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image, ImageDraw

from color_tools.color_core import linear
from . import b20_short, b21_render, review_render

# Pixel coordinates in the original EXRs, measured from the top left.
AREAS = {
    "SRIC_hdm-vmlab-hdr.01018.exr": {"ride": (620, 795, 160, 100), "lamps": (1200, 845, 160, 100)},
    "SRIC_hdm-vmlab-hdr.01005.exr": {"beam": (560, 490, 245, 220)},
    "SRIC_arri.01013.exr": {"fronds": (470, 520, 280, 220)},
    "ACES_OT_VWG_SampleFrames.0002.exr": {"apples": (1060, 206, 180, 100),
                                           "peppers": (215, 230, 180, 100)},
}

README = """# B21 pixel traces for completed reviews

Each PNG shows a region of the original frame enlarged by nearest-neighbor
sampling. The first row shows compression bypass, A and B under the same
display transform. The second row repeats each nonzero Density setting at
zero, keeping the rest of its controls unchanged. These are pre-JPEG sRGB
values. There is no change to the reviewed frames or their original scores.

Coordinates start at (0, 0) in the top left. The first two numbers below
the bypass view locate the crop in the full frame. Use `trace.txt` for
selected pixels and their horizontal neighbors. `pixels.json` includes
XYZ D65, RGB in the view's scene space, display codes and sRGB values.
AgX and Khronos accept linear Rec.709. ACES and OpenDRT accept ACEScg.
The chart lightness and CAT16 cones are independent float64 estimates
from the input XYZ. Rendered values come from the review's CPU hosts.

Counts refer only to each marked region. A black dropout is a pixel with
every displayed channel below 16 where at least one bypass channel exceeds
192. A darkened highlight loses more than half its displayed luminance
from a bypass luminance of at least 0.25 (linear sRGB, white = 1).
That includes pixels that remain saturated blue. Negative Y counts use
the original scene XYZ. Frond lightness and chroma are crop means in
display OKLab. Outside counts require a negative scene RGB channel.

Green gain counts compare the green channel with the Density-zero
version, using a threshold of more than 20 on a 0–255 scale. The short-cone
count identifies how many of those gains occur at a negative input CAT16
short-cone value. These diagnostics do not change the preference ranking.

Keep `reveal/` closed until the current review is complete. It contains
additional checks for the same regions when those frames recur.
"""


def chart(xyz, constants):
    """Independent float64 reconstruction of the signed DCTL chart lightness."""
    cat = np.array(linear.CAT16)
    cones = (xyz @ cat.T) / (cat @ linear.xyz(linear.D65))
    p = (constants["FL"] * np.abs(cones)) ** .42
    responses = np.copysign(np.where(p <= 27.13, 400 * p / (27.13 + p), 100 * (1 + p / 27.13)), cones)
    a = responses @ [2., 1., .05]
    return cones, np.copysign(100 * (np.abs(a) / constants["AW"]) ** constants["GAMMA"], a)


def luminance(image):
    v = image.astype(np.float64) / 255.
    rgb = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
    return rgb @ [.2126, .7152, .0722]


def inspect(args, views, hosts, data, pair, label, area, bounds, destination):
    x, y, w, h = bounds
    xyz = data[y:y+h, x:x+w]
    cones, signed = chart(xyz, args.constants)
    view = pair["view_id"]
    gamut, _, display, _ = review_render.VIEWS[view]
    layers = {}

    def render(name, settings):
        output = xyz
        if settings is not None:
            cmd = b21_render.command_for(hosts, gamut, settings)
            output = review_render.stream(cmd, xyz)
        rgb = output @ review_render.XYZ_TO_RGB[gamut].T
        codes = review_render.display_codes(view, rgb, views, args.opendrt)
        srgb = np.rint(review_render.srgb(codes, display) * 255).astype(np.uint8)
        layers[name] = (output, rgb, codes, srgb)

    render("Bypass", None)
    for side in ("A", "B"):
        render(side, pair[side])
        if pair[side]["density"] != 0.:
            render(side + " at Density 0", dict(pair[side], density=0.))
    base = layers["Bypass"][-1]
    bypass_y = luminance(base)
    stats = {}
    selected = set()
    for name, (output, rgb, codes, image) in layers.items():
        black = (image.max(-1) < 16) & (base.max(-1) > 192)
        dark = (bypass_y >= .25) & (luminance(image) < .5 * bypass_y)
        delta = np.max(np.abs(image.astype(int) - base), axis=-1)
        stats[name] = dict(black=int(black.sum()), negative_j_black=int((black & (signed < 0.)).sum()),
                           negative_y_black=int((black & (xyz[..., 1] < 0.)).sum()),
                           dark_highlights=int(dark.sum()),
                           negative_y_dark=int((dark & (xyz[..., 1] < 0.)).sum()),
                           peak_difference=int(delta.max()))
        if area == "fronds":
            lab = b20_short.oklab(image)
            stats[name].update(mean_lightness=float(lab[..., 0].mean()),
                               mean_chroma=float(np.linalg.norm(lab[..., 1:], axis=-1).mean()),
                               outside=int((rgb.min(-1) < 0.).sum()))
        if name in ("A", "B"):
            # Isolate a bright blue lamp where a near-black pixel borders
            # a bright one. Else trace the largest departure from bypass.
            jump = np.abs(np.diff(image.astype(int), axis=1)).max(-1)
            if black.any():
                metric = black * np.maximum(np.pad(jump, ((0, 0), (1, 0))),
                                            np.pad(jump, ((0, 0), (0, 1))))
            else:
                metric = delta
            selected.add(tuple(int(i) for i in np.unravel_index(np.argmax(metric), metric.shape)))
            reference = layers.get(name + " at Density 0", layers[name])[-1]
            green = image[..., 1].astype(int) - reference[..., 1]
            stats[name]["green_gain_above_20"] = int((green > 20).sum())
            stats[name]["negative_short_cone_with_gain"] = int(((green > 20) & (cones[..., 2] < 0)).sum())
    if area == "beam":
        selected.add((615-y, 656-x))
    if area == "ride":
        selected.update((843-y, column-x) for column in (674, 679))
    positions = set()
    for cy, cx in sorted(selected):
        positions.update((cy, column) for column in range(max(0, cx-1), min(w, cx+2)))
    samples = []
    for p in sorted(positions):
        trace = {}
        for name, (output, rgb, codes, image) in layers.items():
            trace[name] = dict(xyz=output[p].tolist(), rgb=rgb[p].tolist(), codes=codes[p].tolist(),
                               srgb=image[p].tolist())
        samples.append(dict(x=x+p[1], y=y+p[0], cones=cones[p].tolist(), signed_j=signed[p], stages=trace))

    zoom = 3 if w < 200 else 2
    strip = Image.new("RGB", (w*zoom*3, (h*zoom+34)*2), "#171717")
    draw = ImageDraw.Draw(strip)
    for i, name in enumerate(["Bypass", "A", "B", None, "A at Density 0", "B at Density 0"]):
        left, top = (i%3)*w*zoom, (i//3)*(h*zoom+34)
        if name in layers:
            draw.text((left+8, top+6), name, font_size=18, fill="white")
            tile = Image.fromarray(layers[name][-1]).resize((w*zoom, h*zoom), Image.Resampling.NEAREST)
            strip.paste(tile, (left, top+34))
        elif not name:
            draw.text((left+8, top+6), f"{label}   {view}   {area}\n{x}, {y}   {w} x {h}", font_size=18, fill="white")
    destination.mkdir(exist_ok=True)
    strip.save(destination / f"{label}-{area}.png", icc_profile=(args.color / "icc/srgb_rec709_display.icc").read_bytes())
    return dict(area=area, bounds=bounds, view=view, stats=stats, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, required=True)
    for arg in ("inventory", "feedback", "selection", "output-dir", "color", "b16", "b17", "b18", "opendrt", "dctl"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    args.constants = {key: float(value) for key, value in re.findall(
        r"^#define PG_(FL|GAMMA|AW) ([.0-9]+)f$", args.dctl.read_text(), re.MULTILINE)}
    views = review_render.processors(args.color)
    hosts = {"B16": args.b16, "B17": args.b17, "B18": args.b18}
    pool = json.loads(args.inventory.read_text())
    # The score reader has already verified each round and resolved its A/B sides.
    cases = {f'{row["round"]:03d}-{row["pair"]}': dict(row, view_id=row["view"])
             for row in json.loads(args.feedback.read_text()) if row["source"] in AREAS}
    completed = set(cases)
    current = json.loads(args.selection.read_text())
    for row in current["pairs"]:
        if row["source"] in AREAS:
            cases[f'{current["manifest"]["round"]:03d}-' + row["pair"]] = row
    report = {}
    for source in args.source:
        matrix = np.asarray(pool["sources"][source.name]["source_to_xyz_d65"])
        data = b21_render.b20_render.read_xyz(source, matrix).astype("<f4")
        for label, row in cases.items():
            if row["source"] != source.name:
                continue
            report[label] = {}
            destination = args.output_dir if label in completed else args.output_dir / "reveal"
            for area, bounds in AREAS[source.name].items():
                probe = inspect(args, views, hosts, data, row, label, area, bounds, destination)
                report[label][area] = probe
    if set(report) != set(cases):
        raise ValueError("Missing probe frame")
    (args.output_dir / "README.md").write_text(README)
    for folder, annotated in ((args.output_dir, True), (args.output_dir / "reveal", False)):
        split = {key: value for key, value in report.items() if (key in completed) == annotated}
        if annotated or split:
            (folder / "pixels.json").write_text(json.dumps(split, allow_nan=False, indent=2) + "\n")
            with (folder / "trace.txt").open("w") as text:
                for key, areas in split.items():
                    for area, data in areas.items():
                        print(key, area, data["stats"], file=text)
                        for sample in data["samples"]:
                            print(sample["x"], sample["y"], "J", round(sample["signed_j"], 3),
                                  "cones", np.round(sample["cones"], 5), file=text)
                            for stage, value in sample["stages"].items():
                                print("   ", stage, "Y", round(value["xyz"][1], 6), "rgb",
                                      np.round(value["rgb"], 4), "sRGB", value["srgb"], file=text)


if __name__ == "__main__":
    main()
