"""Render one native-resolution B19 crop through the B18 Grade and four SDR views."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from . import generate_photo_weights as photos
from .review_render import controls, fingerprint, render_views

WIDTH, HEIGHT = 1152, 768


def crop(source, digest, x, y):
    if fingerprint(source) != digest:
        raise ValueError(f"{source.name} differs from the frozen B19 source")
    rgb = photos._read_rgb(source)
    region = np.stack([channel[y:y+HEIGHT, x:x+WIDTH] for channel in rgb], axis=-1)
    if min(x, y) < 0 or region.shape != (HEIGHT, WIDTH, 3):
        raise ValueError(f"{source.name} crop lies outside the image")
    return region @ photos.REC2020_TO_XYZ.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "grade", "opendrt", "color", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--origin", type=int, nargs=2, required=True)
    parser.add_argument("--family", choices=("power", "pivot", "tail"), required=True)
    parser.add_argument("--shape", type=float, required=True)
    parser.add_argument("--saturation", type=float, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    settings = controls(args.family, args.shape, args.saturation)
    xyz = crop(args.source, args.sha256, *args.origin)
    recipe = dict(
        source=args.source.name, sha256=args.sha256,
        crop=[*args.origin, WIDTH, HEIGHT], settings=settings,
        pipeline=render_views(xyz, settings, output, args.grade, args.opendrt, args.color, "Scene-linear Rec.2020 D65"),
    )
    (output / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")


if __name__ == "__main__":
    main()
