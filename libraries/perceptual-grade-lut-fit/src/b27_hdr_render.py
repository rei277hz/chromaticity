"""Screen B27 in two AP1 HDR views and replay hash-verified Rec.2100 PQ PNGs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import PyOpenColorIO as ocio

from . import b20_render, b21_render, b27_capacity, b27_hdr, b27_render, review_render


VIEWS = {
    "ACES_HDR": ("ap1", "ACEScg", "Rec.2100-PQ - Display", "ACES 2.0 - HDR 1000 nits (Rec.2020)"),
    "OpenDRT_HDR": ("ap1", "ACEScg", "Rec.2100-PQ", "OpenDRT v1.1.0 Standard 1000 nits (P3-limited Rec.2020)"),
}


def aces_processor():
    _, space, display, view = VIEWS["ACES_HDR"]
    config = ocio.Config.CreateFromFile(review_render.ACES_CONFIG)
    return config.getProcessor(space, display, view, ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()


def display_codes(name, rgb, processor, opendrt):
    """Both native transforms consume signed ACEScg and already return absolute PQ codes."""
    if name == "OpenDRT_HDR":
        return review_render.stream([opendrt, "--hdr"], rgb)
    return review_render.display_codes(name, rgb, {"ACES_HDR": processor}, opendrt)


def render(args, xyz, selected):
    settings = {role: state for role, state in b27_render.SETTINGS.items()
                if selected is None or any(f"{view}-{role}" in selected for view in VIEWS)}
    images = b27_capacity.apply_variants(xyz, "ap1", settings)
    processor = aces_processor()
    hashes, evidence, references = {}, {}, {}
    for role, state in settings.items():
        rgb = images.pop(role) @ review_render.XYZ_TO_RGB["ap1"].T
        for view in VIEWS:
            key = f"{view}-{role}"
            if selected is not None and key not in selected:
                continue
            samples = b27_hdr.quantize(display_codes(view, rgb, processor, args.opendrt))
            data = b27_hdr.encode(samples)
            hashes[key] = digest = sha256(data).hexdigest()
            if selected is not None:
                if selected[key] != digest:
                    raise ValueError(f"Replay differs from screened PNG at {args.source.name} {key}")
                (args.output_dir / (digest + ".png")).write_bytes(data)
                continue
            # Lossless PNG. Use exactly the 16-bit samples sent to the encoder.
            reduced = b27_hdr.reduced(samples)
            if state["law"] == b27_capacity.LAWS[0]:
                references[view] = reduced
            else:
                frame, local = b27_hdr.visibility(references.pop(view), reduced)
                evidence.setdefault(view, {})[str(state["density"])] = dict(
                    frame=frame, local=local,
                    evident=frame >= b27_hdr.SCREEN["minimum"] or local >= b27_hdr.SCREEN["local_minimum"],
                )
        del rgb
    if selected is not None:
        if hashes != selected:
            raise ValueError("Incomplete B27 HDR replay")
        return
    pipeline = dict(
        grade="PG 0.1 at reset with B27 Output, Clip Negative and overlay off",
        aces_config=review_render.ACES_CONFIG, views=VIEWS, ocio=ocio.__version__,
        encoding="16-bit full-range Rec.2100 PQ RGB PNG", cicp=[9, 16, 0, 1], peak_nits=1000,
    )
    recipe = dict(source=args.source.name, sha256=review_render.fingerprint(args.source), cohort=args.cohort,
                  width=xyz.shape[1], height=xyz.shape[0], settings=settings, pipeline=pipeline,
                  screen=b27_hdr.SCREEN, evidence=evidence, png_sha256=hashes)
    (args.output_dir / "recipe.json").write_text(json.dumps(recipe, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "opendrt", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cohort", choices=("SRIC", "ACES", "ACES graded"), required=True)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = None
    if args.selection:
        selected = json.loads(args.selection.read_text())["renders"].get(args.source.name)
        if not selected:
            return
    matrix = b20_render.E_GAMUT_TO_XYZ if args.cohort == "SRIC" else b21_render.AP0_TO_XYZ
    xyz = np.asarray(b20_render.read_xyz(args.source, matrix), dtype=np.float32)
    render(args, xyz, selected)


if __name__ == "__main__":
    main()
