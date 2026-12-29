"""Reduce per-scene measurements in filename order and publish the B22 profile."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import b22_weights, chart_weights, xyz


def collect(masses, charts):
    manifest = b22_weights.corpus()
    pins = manifest["frames"]
    if (len(pins) != 100 or len({entry["sha256"] for entry in pins.values()}) != 100
            or pins.keys() & manifest["excluded"].keys()):
        raise ValueError("Expected 100 distinct eligible B22 source images")
    total = {chart.digest: np.zeros(len(chart.pixels)) for chart in charts}
    distance = {chart.digest: np.zeros(2) for chart in charts}
    sizes = {}
    for name, path in zip(sorted(pins), masses, strict=True):
        with np.load(path, allow_pickle=False) as item:
            if (item["name"].item() != name or item["cohort"].item() != pins[name]["cohort"]
                    or item["sha256"].item() != pins[name]["sha256"]):
                raise ValueError(f"Mismatched source {name}")
            height, width = item["size"].tolist()
            if height <= 0 or width <= 0:
                raise ValueError(f"Invalid dimensions for {name}")
            sizes[name] = (width, height)
            for chart in charts:
                mass = item["mass_" + chart.digest]
                mean = item["distance_" + chart.digest]
                if (mass.shape != chart.holdout.shape or not np.isfinite(mass).all() or np.any(mass < 0.)
                        or any(abs(mass[mask].sum() - 1.) > 1.e-8 for mask in chart.halves())
                        or mean.shape != (2,) or not np.isfinite(mean).all() or np.any(mean < 0.)):
                    raise ValueError(f"Invalid mass or distance for {name}")
                total[chart.digest] += mass
                distance[chart.digest] += mean
    encoded = b22_weights.manifest_bytes()
    data = dict(format_version=1, recipe=b22_weights.RECIPE, photo_count=len(pins),
                exposures=chart_weights.EXPOSURES, manifest=np.frombuffer(encoded, dtype=np.uint8),
                corpus_sha256=sha256(encoded).hexdigest())
    for chart in charts:
        key = b22_weights.CHARTS[chart.size]
        data[key + "_sha256"] = chart.digest
        data[key + "_weights"] = chart_weights._normalize(total[chart.digest], chart).astype("<f4")
        data[key + "_mean_nearest_delta_e"] = (distance[chart.digest] / len(pins)).astype("<f4")
    return data, sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("shadow", "validation", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mass", action="append", type=Path, required=True)
    args = parser.parse_args()
    charts = [xyz.load_chart(args.shadow), xyz.load_chart(args.validation)]
    data, sizes = collect(args.mass, charts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / b22_weights.PROFILE_NAME
    # NumPy writes ZipInfo members with a fixed 1980 timestamp. The archive
    # contains no worker paths, timings, per-scene pixels or display results.
    np.savez_compressed(output, **data)
    manifest = b22_weights.corpus()
    report = dict(cohorts=Counter(r["cohort"] for r in manifest["frames"].values()), sizes=sizes)
    for chart in charts:
        weights, info = b22_weights.load_profile(output, chart)
        for half, mask in zip(("fit", "holdout"), chart.halves(), strict=True):
            info[half] = dict(supported=int((weights[mask] > 0.).sum()),
                              effective_samples=float(1. / (weights[mask]**2).sum()))
        report[b22_weights.CHARTS[chart.size]] = info
    (args.output_dir / "coverage.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
