"""Check the nine validation returns against the pixel order and labels of the original looks."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from scipy.spatial import cKDTree

from color_tools.grading_image_study.chart_io import read_rgb
from . import alt_dataset, xyz


def _probes(source):
    white = xyz.WHITE.astype(np.float32)
    probes = []
    for vector in (np.zeros(3), white):
        rows = np.flatnonzero(np.all(source.pixels == vector, axis=1))
        if len(rows) != 1:
            raise ValueError("Expected one black and one reference white")
        probes.append(rows[0])
    return probes


def audit(chart, grades, shadow, previous, targets):
    source, old = xyz.load_chart(chart), xyz.load_chart(shadow)
    if (source.size, old.size) != (512, 256) or len(targets) != 9:
        raise ValueError("Expected nine 512×512 grades and the original 256×256 looks")
    # Compare a common region to detect a swapped look or a changed pixel
    # order. Nearest colors differ slightly, so keep these scores diagnostic.
    rows = np.flatnonzero(old.region == old.regions.index("ap1_reference_cube"))
    new = np.flatnonzero(source.region == source.regions.index("ap1_reference_cube"))
    tree = cKDTree(xyz.reference_ucs(source.pixels[new]))
    distance, match = tree.query(xyz.reference_ucs(old.pixels[rows]))
    selected = new[match]
    source_probes, old_probes = _probes(source), _probes(old)
    reference = {name: xyz.read_image(previous / (name + ".exr"), old.size) for name, _ in targets}
    colors = {k: xyz.reference_ucs(v[rows]) for k, v in reference.items()}
    returns = {}
    digests = set()
    for name, mode in targets:
        path = grades / (name + ".exr")
        pixels = xyz.read_image(path, source.size)
        channels, _ = read_rgb(path)
        digest = sha256(pixels.astype("<f4").tobytes()).hexdigest()
        if digest in digests or len(np.unique(pixels[:, 1])) < 2:
            raise ValueError(f"Duplicate or constant return for {name}")
        digests.add(digest)
        keep = alt_dataset.rec709_mask(pixels) if mode == "aces" else np.ones(len(pixels), bool)
        if not all(np.any(keep & half) for half in source.halves()):
            raise ValueError(f"No eligible samples in a split for {name}")
        accepted = keep[selected]
        graded = xyz.reference_ucs(pixels[selected])
        comparison = {k: float(np.median(np.linalg.norm(graded[accepted] - colors[k][accepted], axis=1)))
                      for k, kind in targets if kind == mode}
        returns[name] = {
            "mode": mode, "sha256": sha256(path.read_bytes()).hexdigest(),
            "channel_types": [str(plane.dtype) for plane in channels],
            "retained": int(keep.sum()), "excluded": int((~keep).sum()),
            "black_white_max_abs_xyz_error": np.max(np.abs(
                pixels[source_probes] - reference[name][old_probes]), axis=1).tolist(),
            "nearest_pairs": int(accepted.sum()), "median_delta_e": comparison,
            "closest": min(comparison, key=comparison.get),
        }
    return {"size": source.size, "chart_sha256": source.digest, "reference_sha256": old.digest,
            "median_input_delta_e": float(np.median(distance)), "targets": returns}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("chart", "grades", "shadow", "previous", "output-dir"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--target", nargs=2, action="append", required=True)
    args = parser.parse_args()
    data = audit(args.chart, args.grades, args.shadow, args.previous, args.target)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "grades.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
