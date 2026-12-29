"""Export a B21 source as a full-frame linear XYZ D65 OpenEXR for Resolve."""

import argparse
from pathlib import Path

import numpy as np
import OpenEXR

from .b20_render import E_GAMUT_TO_XYZ, read_xyz
from .b21_render import AP0_TO_XYZ


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cohort", choices=("SRIC", "ACES", "ACES graded"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    matrix = E_GAMUT_TO_XYZ if args.cohort == "SRIC" else AP0_TO_XYZ
    xyz = read_xyz(args.source, matrix).astype(np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError("XYZ must be finite at float32 precision")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / (args.source.stem + "-XYZ-D65.exr")
    header = {
        "compression": OpenEXR.ZIP_COMPRESSION,
        "colorSpace": "Linear CIE XYZ D65",
        "oiio:ColorSpace": "Linear CIE XYZ D65",
        "comments": "Scene-linear XYZ D65. R stores X, G stores Y, B stores Z.",
    }
    planes = {name: np.ascontiguousarray(xyz[..., i]) for i, name in enumerate("RGB")}
    # OpenEXR adds window and channel attributes to the supplied dictionary.
    with OpenEXR.File(header.copy(), planes) as image:
        image.write(str(output))

    with OpenEXR.File(str(output), separate_channels=True) as image:
        if any(image.header().get(key) != value for key, value in header.items()):
            raise ValueError("Incorrect XYZ EXR metadata or compression")
        for i, name in enumerate("RGB"):
            values = image.channels()[name].pixels
            if values.dtype != np.float32 or not np.array_equal(values, xyz[..., i]):
                raise ValueError(f"XYZ readback mismatch in channel {name}")


if __name__ == "__main__":
    main()
