"""Mask display targets outside SDR without constraining any source pixel."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import chart_weights, linear, xyz


DIRECT = "ev0-2383fix"
RULE = "All three graded linear Rec.709 channels in [0, 1]"


def rec709_mask(pixels):
    rgb = pixels @ np.linalg.inv(linear.REC709_TO_XYZ_D65).T
    return np.all((rgb >= 0.) & (rgb <= 1.), axis=1)


def restrict(source, weights, graded):
    keep = rec709_mask(graded)
    summary = {"rule": RULE}
    for part, mask in zip(("fit", "holdout"), source.halves(), strict=True):
        retained = mask & keep
        summary[part] = {"pixels": int(mask.sum()), "retained": int(retained.sum()),
                         "supported": int((retained & (weights > 0.)).sum()),
                         "mass": float(weights[retained].sum() / weights[mask].sum())}
    return np.where(keep, weights, 0.), summary


def profiles(args, source):
    normal = chart_weights.load_profile(args.profile, source)
    result = {}
    for name, mode in args.target:
        if name == DIRECT and mode != "aces":
            raise ValueError("Direct 2383 requires display comparison")
        if mode == "xyz":
            result[name] = (*normal, None)
            continue
        restricted = chart_weights.load_profile(args.display_profiles / (name + ".npz"), source)
        graded = xyz.read_image(args.grades / (name + ".exr"), source.size)
        intended, summary = restrict(source, normal[0], graded)
        if not np.allclose(restricted[0], chart_weights._normalize(intended, source), rtol=2.e-7, atol=0.):
            raise ValueError(f"{name} profile does not match the graded Rec.709 cube")
        result[name] = (*restricted, summary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "profile", "grade", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    masked, summary = restrict(source, weights, xyz.read_image(args.grade, source.size))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    chart_weights.write_profile(args.output_dir / "rec709.npz", source, masked, profile["photo_count"],
                                list(profile["mean_nearest_delta_e"].values()))
    (args.output_dir / "coverage.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
