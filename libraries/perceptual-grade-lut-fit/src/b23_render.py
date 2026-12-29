"""Screen a full B22 photograph or replay selected, hash-verified B23 JPEGs."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image

from . import b20_render, b20_short, b21_render, review_render


SETTINGS = {
    name: dict(strength=.72, knee=.55, density=0., softness=q)
    for name, q in (("firm", .30), ("reference", .75), ("soft", .875))
}
SCREEN = dict(block=b20_short.BLOCK, distance=b20_short.DISTANCE, minimum=b20_short.MIN_FRACTION,
              local_blocks=b21_render.LOCAL_TILE, local_minimum=b21_render.LOCAL_FRACTION)


def command_for(host, gamut, state):
    return [host, gamut, *(str(state[key]) for key in ("strength", "knee", "softness", "density"))]


def read_frame(args):
    matrix = b20_render.E_GAMUT_TO_XYZ if args.cohort == "SRIC" else b21_render.AP0_TO_XYZ
    return b20_render.read_xyz(args.source, matrix)


def render(args, xyz, settings, requested=None):
    output = args.output_dir
    hashes, labs = {}, {}

    def consume(view, role, image, icc):
        data = BytesIO()
        review_render.write_jpeg(data, image, icc)
        digest = sha256(data.getbuffer()).hexdigest()
        hashes[f"{view}-{role}"] = digest
        if requested is None:
            with Image.open(data) as jpeg:
                labs[view, role] = b20_short.oklab(jpeg.reduce(b20_short.BLOCK))
        else:
            (output / (digest + ".jpg")).write_bytes(data.getbuffer())

    pipeline = review_render.render_views(
        xyz, settings, output, args.host, args.opendrt, args.color, args.cohort,
        command_for=command_for, requested=requested, consume=consume,
    )
    pipeline.pop("source_space")
    pipeline["grade"] = "T17 B22 at reset except Output, B23 power shoulder, clip and overlay off"
    return hashes, labs, pipeline


def screen(args, xyz):
    hashes, labs, pipeline = render(args, xyz, SETTINGS)
    evidence = {}
    for view in review_render.VIEWS:
        evidence[view] = {}
        for role in ("firm", "soft"):
            frame, local = b21_render.visibility(labs[view, role], labs[view, "reference"])
            evidence[view][role] = dict(frame=frame, local=local,
                                        evident=frame >= SCREEN["minimum"] or local >= SCREEN["local_minimum"])
    recipe = dict(source=args.source.name, sha256=review_render.fingerprint(args.source), cohort=args.cohort,
                  width=xyz.shape[1], height=xyz.shape[0], settings=SETTINGS, pipeline=pipeline, screen=SCREEN,
                  evidence=evidence, jpeg_sha256=hashes)
    (args.output_dir / "recipe.json").write_text(json.dumps(recipe, allow_nan=False) + "\n")


def arguments(task):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "host", "opendrt", "color", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cohort", choices=("SRIC", "ACES", "ACES graded"), required=True)
    parser.add_argument(task, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


def main():
    args = arguments("--selection")
    if args.selection is None:
        screen(args, read_frame(args))
        return
    selected = json.loads(args.selection.read_text())["renders"].get(args.source.name)
    if selected:
        requested = {tuple(key.split("-")) for key in selected}
        hashes, _, _ = render(args, read_frame(args), SETTINGS, requested)
        if hashes != selected:
            raise ValueError(f"B23 replay differs from screened JPEGs for {args.source.name}")


if __name__ == "__main__":
    main()
