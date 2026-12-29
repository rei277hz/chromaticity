"""One full-resolution source image contributes unit mass to every chart half."""

import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from scipy.spatial import cKDTree

from . import b20_render, b21_render, chart_weights, xyz
from .generate_photo_weights import CHUNK_PIXELS, _add_chart_mass


def project(pixels, charts, chunk_pixels=CHUNK_PIXELS):
    """Project signed XYZ D65 once per exposure, querying both charts."""
    pixels = pixels.reshape(-1, 3)
    if not len(pixels) or chunk_pixels <= 0 or not np.isfinite(pixels).all():
        raise ValueError("Expected finite nonempty XYZ and positive chunk size")
    trees, halves, distances = [], [], []
    for chart in charts:
        coords = xyz.reference_ucs(chart.pixels)
        masks = chart.halves()
        if min(mask.sum() for mask in masks) < 4:
            raise ValueError("Each chart half needs four or more points")
        trees.append([cKDTree(coords[mask]) for mask in masks])
        halves.append([np.zeros(mask.sum(), dtype=np.float64) for mask in masks])
        distances.append(np.zeros(2, dtype=np.float64))
    for start in range(0, len(pixels), chunk_pixels):
        chunk = pixels[start:start + chunk_pixels]
        for stops, mass in chart_weights.EXPOSURES:
            samples = xyz.reference_ucs(chunk * 2.**stops)
            for group, weights, distance in zip(trees, halves, distances, strict=True):
                for i, tree in enumerate(group):
                    distance[i] += _add_chart_mass(weights[i], tree, samples, mass / len(pixels))
    data = {}
    for chart, weights, distance in zip(charts, halves, distances, strict=True):
        vector = np.zeros(len(chart.pixels), dtype=np.float64)
        for mask, values in zip(chart.halves(), weights, strict=True):
            vector[mask] = values
        data["mass_" + chart.digest] = vector
        data["distance_" + chart.digest] = distance
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("photo", "shadow", "validation", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cohort", choices=("SRIC", "ACES graded", "ACES"), required=True)
    args = parser.parse_args()
    matrix = b20_render.E_GAMUT_TO_XYZ if args.cohort == "SRIC" else b21_render.AP0_TO_XYZ
    pixels = b20_render.read_xyz(args.photo, matrix)
    data = project(pixels, (xyz.load_chart(args.shadow), xyz.load_chart(args.validation)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / "mass.npz", name=args.photo.name, cohort=args.cohort,
             sha256=sha256(args.photo.read_bytes()).hexdigest(), size=pixels.shape[:2], **data)


if __name__ == "__main__":
    main()
