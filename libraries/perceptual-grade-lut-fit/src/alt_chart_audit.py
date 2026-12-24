"""Verify the independent validation EXR, its split and photo-weighted coverage."""
import argparse
import json
from pathlib import Path

import numpy as np
import OpenEXR

from color_tools.color_core import linear as color, modcam16
from color_tools.grading_image_study.chart_io import read_rgb
from . import chart_weights, control_scores as scores, linear, xyz


_REGIONS = ("ap1_reference_cube", "log_ap1", "near_neutral", "hdr_ap1", "signed_ap1",
            "neutral_ramp", "hue_transition_ramps", "rec709_edge_ramps", "ap1_edge_ramps")
_RAMP_COUNTS = dict(zip(_REGIONS[5:], (1, 96, 72, 72), strict=True))


def _triples(pixels):
    # Compare the three stored FLOAT components together, treating ±0 equally.
    return np.ascontiguousarray(pixels, dtype="<f4").view("f4,f4,f4").ravel()


def _overlap(source, previous):
    _, new, old = np.intersect1d(_triples(source.pixels), _triples(previous.pixels), return_indices=True)
    allowed = []
    for i, j in zip(new, old, strict=True):
        if source.regions[source.region[i]] == previous.regions[previous.region[j]] == "neutral_ramp":
            if np.array_equal(source.pixels[i], np.zeros(3)):
                allowed.append("black")
                continue
            if np.array_equal(source.pixels[i], xyz.WHITE.astype(np.float32)):
                allowed.append("D65 white")
                continue
        raise ValueError("Validation chart repeats a noncanonical XYZ sample from a training chart")
    return {"chart_sha256": previous.digest, "exact_xyz_matches": len(new), "canonical_probes": allowed}


def _summary(weights):
    total = float(weights.sum())
    return {"pixels": len(weights), "supported": int(np.count_nonzero(weights)), "mass": total,
            "effective_samples": total**2 / float(np.sum(weights**2)) if total else 0.}


def _coverage(source, weights):
    groups = scores.source_groups(source)
    rec709 = source.pixels @ np.linalg.inv(linear.REC709_TO_XYZ_D65).T
    groups["Rec.709 unit cube"] = np.all((rec709 >= 0.) & (rec709 <= 1.), axis=1)
    groups["Any XYZ negative"] = np.any(source.pixels < 0., axis=1)
    groups["Any XYZ above one"] = np.any(source.pixels > 1., axis=1)
    groups["Y ≥ 1,000 nits"] = source.pixels[:, 1] * xyz.VIEWING_REFERENCE >= 1000.
    groups["All ramps"] = np.logical_or.reduce([groups[name] for name in _RAMP_COUNTS])
    result = {}
    for part, mask in zip(("full", *scores.PARTS), (np.ones(len(weights), bool), *source.halves()), strict=True):
        # Profiles normalize each half independently. Give them equal mass in the full chart.
        w = weights / weights[mask].sum()
        result[part] = {**_summary(w[mask]), "groups": {k: _summary(w[mask & g]) for k, g in groups.items()}}
    return result


def _ramps(name, details, indices, pixels, weights):
    n = _RAMP_COUNTS[name]
    size = details["samples_per_ramp"]
    if (details["ramp_count"] != n or size * n != len(indices) or size % 2
            or details["fit_parity"] != int(name == "neutral_ramp")):
        raise ValueError(f"Invalid {name} ramp layout")
    # Each half contains every other sample from each ramp, in ramp order.
    halves = indices.reshape(2, n, size // 2)
    if name == "neutral_ramp":
        rows = pixels[halves[::-1].T.ravel()]
        if (not np.all(np.diff(rows[:, 1]) > 0.) or rows[0, 1] != 0.
                or not np.allclose(rows, rows[:, 1:2] * xyz.WHITE, atol=0., rtol=2.e-7)):
            raise ValueError("Expected interleaved D65 ramp with exact black in holdout")
    elif name == "hue_transition_ramps":
        cat = np.asarray(color.CAT16)
        cam = modcam16.encode_cones(pixels[indices] @ cat.T / (cat @ xyz.WHITE), reference=xyz.VIEWING_REFERENCE)
        a, b = cam.q[:, 1:].T
        hue = np.degrees(np.arctan2(b, a)).reshape(halves.shape)
        centers = np.repeat(details["center_degrees"], 8)
        offsets = (hue - centers[None, :, None] + 180.) % 360. - 180.
        if not (np.all(offsets[:, :, 0] < 0.) and np.all(offsets[:, :, -1] > 0.)
                and np.all(np.diff(offsets, axis=-1) > 0.)):
            raise ValueError("Hue sweeps must cross each primary and midpoint in both halves")
    else:
        matrix = linear.XYZ_D65_TO_AP1 if name == "ap1_edge_ramps" else np.linalg.inv(linear.REC709_TO_XYZ_D65)
        rgb = pixels[halves] @ matrix.T
        inside = np.all((rgb >= 0.) & (rgb <= 1.), axis=-1)
        if not (np.any(inside, axis=-1) & np.any(~inside, axis=-1)).all():
            raise ValueError(f"Each half of every {name} ramp must cross the cube boundary")
    return {"ramp_count": n, "samples_per_ramp": size,
            "ramps_with_photo_mass": int(np.any(weights[halves] > 0., axis=(0, 2)).sum())}


def _sampling(source, sampling, weights):
    counts = sampling["region_counts"]
    if (source.regions != _REGIONS or sampling["point_count"] != len(weights)
            or not sampling["scrambled"] or sampling["viewing_reference_nits"] != xyz.VIEWING_REFERENCE
            or [r["count"] for r in sampling["regions"]] != counts or min(counts) <= 0):
        raise ValueError("Invalid validation sampling metadata")
    seed = sampling["pixel_shuffle"]["seed"]
    order = np.random.Generator(np.random.PCG64(seed)).permutation(len(weights))
    ramps = {}
    for i, indices in enumerate(np.split(order, np.cumsum(counts)[:-1])):
        if (not np.all(source.region[indices] == i)
                or not np.array_equal(source.holdout[indices], np.arange(len(indices)) >= len(indices) // 2)):
            raise ValueError("Split disagrees with the recorded shuffle")
        name = source.regions[i]
        if name in _RAMP_COUNTS:
            ramps[name] = _ramps(name, sampling["regions"][i], indices, source.pixels, weights)
    ap1 = source.pixels @ linear.XYZ_D65_TO_AP1.T
    hdr = ap1[source.region == source.regions.index("hdr_ap1")]
    signed = ap1[source.region == source.regions.index("signed_ap1")]
    if np.any(hdr.max(axis=1) < 1. - 1.e-6) or not np.all((signed.min(axis=1) < 0.) & (signed.max(axis=1) > 0.)):
        raise ValueError("Invalid HDR or signed AP1 stress samples")
    return ramps


def _read_chart(directory, profile, size):
    data = json.loads((directory / "metadata.json").read_text())
    source = xyz.load_chart(directory)
    sampling = data["sampling"]
    if source.size != size or sampling["profile"] != profile:
        raise ValueError(f"Expected {size}×{size} {profile} chart")
    if profile == "validation-regions":
        encoding = data["channel_encoding"]
        rgb, header = read_rgb(directory / data["image_file"])
        if (data["schema_version"] != 1 or data["compression"] != "ZIP"
                or encoding["channel_type"] != "float32" or [encoding[c] for c in "RGB"] != list("XYZ")
                or encoding["color_space"] != "Linear CIE XYZ D65" or header.get("colorSpace") != encoding["color_space"]
                or header.get("compression") != OpenEXR.ZIP_COMPRESSION or any(c.dtype != np.float32 for c in rgb)):
            raise ValueError("Expected ZIP-compressed XYZ D65 FLOAT channels")
        if (np.unique(_triples(source.pixels)).size != size**2
                or not np.any(source.pixels < 0.) or not np.any(source.pixels > 1.)):
            raise ValueError("Expected distinct validation XYZ triples including signed and HDR values")
    return source, sampling


def audit(chart, shadow, original, profile):
    source, sampling = _read_chart(chart, "validation-regions", 512)
    weights, info = chart_weights.load_profile(profile, source)
    ramps = _sampling(source, sampling, weights)
    seeds = [r["sobol_seed"] for r in sampling["regions"] if "sobol_seed" in r]
    if len(set(seeds)) != 7 or len(seeds) != 7:
        raise ValueError("Expected one Sobol seed per random region and edge family")
    shuffle = sampling["pixel_shuffle"]["seed"]
    overlaps = {}
    for directory, label in ((shadow, "shadow-regions"), (original, "cube-regions")):
        previous, old = _read_chart(directory, label, 256)
        if (set(seeds).intersection(r.get("sobol_seed") for r in old["regions"])
                or shuffle == old["pixel_shuffle"]["seed"]):
            raise ValueError("Expected independent Sobol and shuffle seeds")
        overlaps[label] = _overlap(source, previous)
    channels = {name: {"min": float(c.min()), "max": float(c.max()),
                       "negative": int((c < 0.).sum()), "above_one": int((c > 1.).sum())}
                for name, c in zip("XYZ", source.pixels.T, strict=True)}
    return {"chart_sha256": source.digest, "size": source.size, "profile": sampling["profile"],
            "viewing_reference_nits": xyz.VIEWING_REFERENCE, "split_verified": True,
            "encoding": "Linear CIE XYZ D65, FLOAT (32-bit), ZIP", "channels": channels,
            "sobol_seeds": seeds, "shuffle_seed": shuffle, "overlap": overlaps, "ramps": ramps,
            "weights": info, "coverage": _coverage(source, weights)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "shadow", "original", "profile", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.chart, args.shadow, args.original, args.profile)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
