"""Render complete XYZ photographs in strips with the compiled B22 or B24 DCTL."""

import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import OpenEXR
from PIL import Image

from . import review_render as render


VIEWS = ("ACES", "OpenDRT")
FULL = (1., .65, 0., 0)
STRIP = 128


def inputs(parser):
    for name in ("blue", "ride", "color", "opendrt"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--host", nargs=2, action="append", default=[])


def read(path):
    # The private photo and the B21 export both store signed XYZ directly in R/G/B.
    with OpenEXR.File(str(path), separate_channels=True) as image:
        planes = [image.channels()[key].pixels for key in "RGB"]
        if len(image.parts) != 1 or any(p.ndim != 2 or p.dtype != np.float32 for p in planes):
            raise ValueError(f"Expected single-part FLOAT channels in {path.name}")
        lo, hi = image.header()["dataWindow"]
        if np.any(lo) or tuple(hi + 1) != planes[0].shape[::-1] or any(not np.isfinite(p).all() for p in planes):
            raise ValueError(f"Expected finite full-resolution XYZ at the origin in {path.name}")
        return np.stack(planes, axis=-1)


def grade(xyz, host, settings):
    output = render.stream([host, *map(str, settings)], xyz) if host else xyz
    return output, output @ render.XYZ_TO_RGB["ap1"].T


def display(rgb, view, processors, opendrt):
    codes = render.display_codes(view, rgb, processors, opendrt)
    return np.rint(render.srgb(codes, render.VIEWS[view][2]) * 255.).astype(np.uint8)


def frames(args, key, role, host):
    scene = read(getattr(args, key))
    h, w = scene.shape[:2]
    scale = 4 if key == "blue" else 2
    size = ((w+scale-1)//scale, (h+scale-1)//scale)
    previews = {view: Image.new("RGB", size) for view in VIEWS}
    processors = render.processors(args.color)
    for top in range(0, h, STRIP):
        _, rgb = grade(scene[top:top+STRIP], host, FULL)
        for view, image in previews.items():
            tile = display(rgb, view, processors, args.opendrt)
            image.paste(Image.fromarray(tile).reduce(scale), (0, top//scale))
    profile = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
    for view, image in previews.items():
        image.save(args.output_dir / f"{key}-{view}-{role}.png", icc_profile=profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    role, host = args.host[0] if args.host else ("Bypass", None)
    for key in ("blue", "ride"):
        frames(args, key, role, host)


if __name__ == "__main__":
    main()
