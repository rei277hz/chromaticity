"""Render curated B21 frames through the three Resolve DCTL previews."""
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

from color_tools.color_core import linear

from . import b20_render, b20_short, b21_matrix, review_render


AP0_TO_XYZ = np.array(linear.bradford(linear.ACES_WHITE, linear.D65)) @ np.array([
    [.9525523959, 0., .0000936786],
    [.3439664498, .7281660966, -.0721325464],
    [0., 0., 1.0088251844],
])

LOCAL_TILE = 16  # Width in reduced (4x4 source pixel) blocks
LOCAL_FRACTION = .5


def command_for(hosts, gamut, state):
    draft = state["dctl"]
    host = hosts[draft]
    if draft == "B16":
        keys = ("path", "strength", "knee", "density", "saturation")
    elif draft == "B17":
        keys = ("family", "enabled", "knee", "edge", "shape", "density", "saturation", "path")
    else:
        keys = ("family", "strength", "knee", "shape", "density", "saturation")
    command = [host, gamut, *(str(state[key]) for key in keys)]
    if state["geometry"] == "ray":
        command.append("ray")
    elif draft == "B18" and state["path"] == "shared":
        command.append("shared")
    return command


def visibility(a, b):
    """Measure frame-wide and localized contrast on reduced sRGB JPEGs."""
    changed = np.linalg.norm(a - b, axis=-1) >= b20_short.DISTANCE
    # A summed-area table counts changed blocks in all full 64x64 windows.
    # Do not require features to fall on window boundaries.
    sums = np.pad(changed, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.int32).cumsum(axis=1)
    n = LOCAL_TILE
    tiles = (sums[n:, n:] - sums[:-n, n:] - sums[n:, :-n] + sums[:-n, :-n])
    return float(changed.mean()), int(tiles.max(initial=0)) / n**2


def screen(reduced, contrasts):
    for view in review_render.VIEWS:
        # Only one view's reduced OKLab arrays are live at a time.
        labs = {role: b20_short.oklab(pixels) for role, pixels in reduced.pop(view).items()}
        for index, contrast in enumerate(contrasts):
            a, b = contrast["roles"]
            fraction, local = visibility(labs[a], labs[b])
            if fraction >= b20_short.MIN_FRACTION or local >= LOCAL_FRACTION:
                yield [view, index, fraction, local]
        del labs


def approved_densities(report):
    allowed = []
    for d in (-.35, .35):
        rows = [row for row in report["slices"] if row["density"] == d]
        if {row["gamut"] for row in rows} != {"ap1", "rec709"}:
            raise ValueError("Incomplete geometry report")
        if all(row["folded"] == row["bad_crossings"] == row["quantization_overflows"] == 0
               and row["max_relative"] <= .01 and row["min_slope"] > 0 for row in rows):
            allowed.append(d)
    return allowed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "b16", "b17", "b18", "opendrt", "color", "geometry", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("url", "title", "cohort"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    requested = None
    if args.selection:
        selection = json.loads(args.selection.read_text())["renders"].get(args.source.name, {})
        if not selection:
            return
        requested = {tuple(filename.split("-")) for filename in selection}
    sr = args.cohort == "SRIC"
    matrix = b20_render.E_GAMUT_TO_XYZ if sr else AP0_TO_XYZ
    source_space = "Scene-linear FilmLight E-Gamut" if sr else "Linear ACES2065-1 (AP0 D60)"
    xyz = b20_render.read_xyz(args.source, matrix)
    hosts = {"B16": args.b16, "B17": args.b17, "B18": args.b18}
    settings, contrasts, unmatched = b21_matrix.configurations(approved_densities(json.loads(args.geometry.read_text())))
    reduced = {name: {} for name in review_render.VIEWS}
    hashes = {}
    preview = contrasts[0]["roles"][0]

    def consume(view, role, image, icc):
        data = BytesIO()
        review_render.write_jpeg(data, image, icc)
        name = f"{view}-{role}"
        digest = sha256(data.getbuffer()).hexdigest()
        hashes[name] = digest
        if requested is not None:
            if digest != selection[name]:
                raise ValueError(f"Replay does not match screened JPEG {args.source.name} {name}")
            (output / (digest + ".jpg")).write_bytes(data.getbuffer())
            return
        with Image.open(data) as photo:
            reduced[view][role] = np.asarray(photo.reduce(b20_short.BLOCK))
            if view == "AgX" and role == preview:
                photo.thumbnail((360, 210))
                photo.save(output / "preview.jpg", quality=95, subsampling=0, icc_profile=icc)

    pipeline = review_render.render_views(xyz, settings, output, hosts, args.opendrt, args.color,
                                          source_space, command_for=command_for, requested=requested, consume=consume)
    if requested is not None:
        if selection != hashes:
            raise ValueError("Missing B21 replay")
        return
    pipeline.pop("source_space")
    pipeline["grade"] = "T17 B16/B17/B18 at reset except Output, Clip Negative and overlay off"
    pipeline["geometry_report"] = review_render.fingerprint(args.geometry)
    outside = {}
    for gamut, conversion in review_render.XYZ_TO_RGB.items():
        rgb = xyz @ conversion.T
        outside[gamut] = float(np.mean((rgb.min(axis=-1) < -.01 * np.abs(rgb).max(axis=-1)) &
                                       (xyz[..., 1] > .001)))
    del rgb
    record = dict(source=args.source.name, url=args.url, sha256=review_render.fingerprint(args.source),
                  title=args.title, cohort=args.cohort, width=xyz.shape[1], height=xyz.shape[0],
                  source_space=source_space, source_to_xyz_d65=matrix.tolist(), outside_fraction=outside,
                  pipeline=pipeline, settings=settings, evidence=list(screen(reduced, contrasts)),
                  jpeg_sha256=hashes, comparisons=contrasts, unmatched=unmatched,
                  screen=dict(block=b20_short.BLOCK, distance=b20_short.DISTANCE, minimum=b20_short.MIN_FRACTION,
                              local_blocks=LOCAL_TILE, local_minimum=LOCAL_FRACTION))
    (output / "recipe.json").write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
