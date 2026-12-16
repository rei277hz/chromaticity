"""Inspect supplied gamut-limit EXRs."""
import argparse
import json
import mmap
from pathlib import Path

import OpenEXR
import numpy as np

from color_tools.color_core import linear


def read_exr(path):
    with path.open("rb") as source:
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
            with OpenEXR.File(data, separate_channels=True) as exr:
                part = exr.parts[0]
                channels = part.channels
                values = np.stack([
                    np.asarray(channels[name].pixels, dtype=np.float64)
                    for name in ("R", "G", "B")
                ], axis=-1)
                metadata = {
                    key: str(part.header[key])
                    for key in ("colorSpace", "oiio:ColorSpace", "compression")
                    if key in part.header
                }
                return values.reshape(-1, 3), metadata


def to_space(values, space):
    matrix = np.asarray(linear.xyz_to_rgb(space), dtype=np.float64)
    if space == "ACEScg":
        matrix = matrix @ np.asarray(
            linear.bradford(linear.D65, linear.SPACES[space][1]),
            dtype=np.float64,
        )
    return values @ matrix.T


def summarize(values, space):
    rgb = to_space(values, space)
    finite = np.isfinite(rgb).all(axis=1)
    rgb = rgb[finite]
    outside = np.any((rgb < 0.) | (rgb > 1024.), axis=1)
    distance = np.minimum(rgb, 1024. - rgb).min(axis=1)
    return {
        "pixel_count": int(values.shape[0]),
        "finite_fraction": float(np.mean(finite)),
        "outside_fraction": float(np.mean(outside)),
        "outside_channel_fraction": np.mean((rgb < 0.) | (rgb > 1024.), axis=0).tolist(),
        "min": rgb.min(axis=0).tolist(),
        "max": rgb.max(axis=0).tolist(),
        "distance_percentiles": {str(p): float(np.percentile(distance, p))
                                  for p in (0.1, 1, 5, 50, 95, 99)},
        "outside_magnitude_percentiles": {
            str(p): float(np.percentile(np.maximum(np.maximum(-rgb, 0.), rgb - 1024.), p))
            for p in (50, 90, 99, 99.9, 100)
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*.exr"))
    loaded = {path.name: read_exr(path) for path in files}
    report = {"files": {name: {"metadata": metadata,
                                "rec709": summarize(values, "Linear Rec.709"),
                                "ap1": summarize(values, "ACEScg")}
                       for name, (values, metadata) in loaded.items()}}
    pairs = [
        ("limit-to-ap1-c0-k0.4-s0-fj50-v0.exr", "limit-to-ap1-c0-k0.4-s0-fj50-v1.exr"),
        ("limit-to-rec709-c0-k0.4-s0-fj0-v0.exr", "limit-to-rec709-c4-k0.4-s0-fj0-v0.exr"),
    ]
    for before_name, after_name in pairs:
        if before_name not in loaded or after_name not in loaded:
            continue
        before = loaded[before_name][0]
        after = loaded[after_name][0]
        delta = after - before
        report.setdefault("comparisons", {})[before_name + " -> " + after_name] = {
            "max_abs_xyz_delta": float(np.max(np.abs(delta))),
            "mean_abs_xyz_delta": float(np.mean(np.abs(delta))),
            "changed_fraction_1e-6": float(np.mean(np.max(np.abs(delta), axis=1) > 1.e-6)),
            "before_ap1_outside_fraction": summarize(before, "ACEScg")["outside_fraction"],
            "after_ap1_outside_fraction": summarize(after, "ACEScg")["outside_fraction"],
            "before_rec709_outside_fraction": summarize(before, "Linear Rec.709")["outside_fraction"],
            "after_rec709_outside_fraction": summarize(after, "Linear Rec.709")["outside_fraction"],
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.joinpath("limit-gamut-report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
