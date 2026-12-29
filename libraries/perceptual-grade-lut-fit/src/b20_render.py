"""Render the complete B20 settings matrix for one full SRIC frame."""
import argparse
import io
import json
import os
from pathlib import Path
import struct

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import OpenEXR

from . import review_render as render


# SRIC's published FilmLight E-Gamut linear to XYZ D65 transform, including
# signed components. Input primaries are the same for all eight EXRs.
E_GAMUT_TO_XYZ = np.array([
    [.7053968501, .1640413283, .08101774865],
    [.2801307241, .8202066415, -.1003373656],
    [-.1037815116, -.07290725703, 1.265746519],
])


def _clean_header(data):
    """Mask invalid UTF-8 string attributes in a private copy, preserving offsets."""
    # Some SRIC headers contain binary data in a string. OpenEXR's Python
    # binding tries to decode all attributes, even when only RGB is needed.
    offset = 8
    while data[offset]:
        start = data.index(0, offset) + 1
        end = data.index(0, start)
        length = struct.unpack_from("<I", data, end + 1)[0]
        offset = end + 5 + length
        if offset >= len(data):
            raise ValueError("Truncated EXR header")
        if data[start:end] == b"string":
            try:
                data[end + 5:offset].decode("utf-8")
            except UnicodeDecodeError:
                data[end + 5:offset] = b" " * length


def read_xyz(path, matrix=E_GAMUT_TO_XYZ):
    data = bytearray(path.read_bytes())
    _clean_header(data)
    with OpenEXR.File(io.BytesIO(data), separate_channels=True) as exr:
        if len(exr.parts) != 1:
            raise ValueError(f"{path.name} needs one image part")
        channels = exr.channels()
        rgb = np.stack([channels[key].pixels for key in "RGB"], axis=-1)
        if rgb.ndim != 3 or rgb.dtype.kind != "f" or not np.isfinite(rgb).all():
            raise ValueError(f"{path.name} needs finite, floating point RGB")
        low, high = exr.header()["dataWindow"]
        if tuple(high - low + 1) != (rgb.shape[1], rgb.shape[0]):
            raise ValueError(f"{path.name} has subsampled RGB channels")
        return rgb @ matrix.T


def configurations():
    settings = {}
    for family in ("power", "pivot", "tail"):
        for sign, shape in (("minus", -.75), ("plus", .75)):
            states = render.controls(family, shape, saturation=0.)
            role = f"{family}-{sign}"
            settings["fixed"] = states["fixed"]
            settings[role] = states["shape"]
            settings[role + "-matched"] = states["matched"]
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "grade", "opendrt", "color", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    xyz = read_xyz(args.source)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    settings = configurations()
    pipeline = render.render_views(
        xyz, settings, output, args.grade, args.opendrt, args.color, "Scene-linear FilmLight E-Gamut",
    )
    pipeline["source_to_xyz_d65"] = E_GAMUT_TO_XYZ.tolist()
    recipe = dict(source=args.source.name, url=args.url, sha256=render.fingerprint(args.source),
                  width=xyz.shape[1], height=xyz.shape[0], pipeline=pipeline, settings=settings)
    (output / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
