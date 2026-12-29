"""Screen one signed full-frame EXR or reproduce its selected blind JPEGs."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image, features

from . import b20_render, b20_short, b21_render, b27_capacity, review_render


DENSITIES = {"m4": -.4, "m2": -.2, "p2": .2, "p4": .4}
SETTINGS = {
    f"{law}_{code}": dict(law=law, knee=.55, strength=.72, density=density)
    for code, density in DENSITIES.items() for law in b27_capacity.LAWS
}
SCREEN = dict(block=b20_short.BLOCK, distance=b20_short.DISTANCE, minimum=b20_short.MIN_FRACTION,
              local_blocks=b21_render.LOCAL_TILE, local_minimum=b21_render.LOCAL_FRACTION)


def render(args, xyz, selected):
    """Reuse the chart conversion for both laws and each compressed frame for both displays."""
    processors = review_render.processors(args.color)
    profile = args.color / "icc/srgb_rec709_display.icc"
    icc = profile.read_bytes()
    hashes, evidence = {}, {}
    for gamut, matrix in review_render.XYZ_TO_RGB.items():
        views = [name for name, view in review_render.VIEWS.items() if view[0] == gamut]
        settings = {role: state for role, state in SETTINGS.items()
                    if selected is None or any(f"{view}-{role}" in selected for view in views)}
        if not settings:
            continue
        images = b27_capacity.apply_variants(xyz, gamut, settings)
        # Process consecutive pairs to retain only one set of reduced reference pixels.
        references = {}
        for role, state in settings.items():
            rgb = images.pop(role) @ matrix.T
            for name in views:
                key = f"{name}-{role}"
                if selected is not None and key not in selected:
                    continue
                codes = review_render.display_codes(name, rgb, processors, args.opendrt)
                image = review_render.srgb(codes, review_render.VIEWS[name][2])
                data = BytesIO()
                review_render.write_jpeg(data, image, icc)
                del codes, image
                hashes[key] = digest = sha256(data.getbuffer()).hexdigest()
                if selected is not None:
                    if selected[key] != digest:
                        raise ValueError(f"Replay differs from screened JPEG at {args.source.name} {key}")
                    (args.output_dir / (digest + ".jpg")).write_bytes(data.getbuffer())
                    continue
                with Image.open(data) as jpeg:
                    lab = b20_short.oklab(jpeg.reduce(b20_short.BLOCK))
                if state["law"] == b27_capacity.LAWS[0]:
                    references[name] = lab
                else:
                    frame, local = b21_render.visibility(references.pop(name), lab)
                    evidence.setdefault(name, {})[str(state["density"])] = dict(
                        frame=frame, local=local,
                        evident=frame >= SCREEN["minimum"] or local >= SCREEN["local_minimum"],
                    )
            del rgb
    if selected is not None:
        if hashes != selected:
            raise ValueError("Incomplete B27 replay")
        return
    pipeline = dict(
        grade="PG 0.1 at reset with B27 Output, Clip Negative and overlay off",
        aces_config=review_render.ACES_CONFIG, views=review_render.VIEWS,
        blender="5.3.1", ocio=review_render.ocio.__version__, pillow=Image.__version__,
        libjpeg_turbo=features.version_feature("libjpeg_turbo"),
        config_sha256=review_render.fingerprint(args.color / "config.ocio"),
        icc_sha256=review_render.fingerprint(profile),
        encoding="8-bit full-range sRGB JPEG, quality 100, 4:4:4",
    )
    recipe = dict(source=args.source.name, sha256=review_render.fingerprint(args.source), cohort=args.cohort,
                  width=xyz.shape[1], height=xyz.shape[0], settings=SETTINGS, pipeline=pipeline,
                  screen=SCREEN, evidence=evidence, jpeg_sha256=hashes)
    (args.output_dir / "recipe.json").write_text(json.dumps(recipe, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "opendrt", "color", "output-dir"):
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
