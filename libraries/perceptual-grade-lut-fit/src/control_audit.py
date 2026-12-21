"""Check the target grades independently of the optimizer and its candidate model."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from colour.algebra import table_interpolation_tetrahedral, table_interpolation_trilinear
from colour.models import log_encoding_Cineon
from scipy.spatial import cKDTree

from color_tools.color_core import linear
from color_tools.perceptual_grade_reference import appearance
from . import chart_weights, control_scores, cube, xyz


RGB_XYZ = np.asarray(linear.rgb_to_xyz("Linear Rec.709"))
XYZ_RGB = np.linalg.inv(RGB_XYZ)
ORDERS = list(permutations(range(3)))
NEIGHBORS = (16, 32)


def tetrahedra(table):
    """Signed local volume ratio in each of the six tetrahedra per RGB cell."""
    n = len(table) - 1
    volumes = []
    for axes in ORDERS:
        steps = np.eye(3, dtype=int)[list(axes)]
        vertices = np.vstack((np.zeros(3, dtype=int), steps.cumsum(axis=0)))
        colors = np.stack([table[r:r+n, g:g+n, b:b+n] for r, g, b in vertices], axis=-2)
        jacobian = np.diff(colors, axis=-2) * n
        volumes.append(np.linalg.det(jacobian) * np.linalg.det(steps))
    return np.stack(volumes, axis=-1)


def local_volume(volume, points):
    """Match the descending fractional-coordinate interpolation convention."""
    n = len(volume)
    pos = np.clip(points, 0., 1.) * n
    cell = np.minimum(np.floor(pos).astype(int), n - 1)
    order = np.argsort(-(pos - cell), axis=1, kind="stable")
    tetra = np.zeros(len(cell), dtype=int)
    for i, axes in enumerate(ORDERS):
        tetra[np.all(order == axes, axis=1)] = i
    return volume[(*cell.T, tetra)]


def hue_rings(table):
    """Probe the encoded tetrahedral interpolant at constant J_A and C in Rec.709."""
    levels = np.arange(5., 181., 5.)
    ratios = np.r_[0., np.arange(.05, 1.51, .05)]
    degrees = np.arange(0., 360., .5)
    ja, ratio, hue = np.meshgrid(levels, ratios, np.radians(degrees), indexing="ij")
    ab = np.stack((np.cos(hue), np.sin(hue)), axis=-1) * (ja * ratio)[..., None]
    fl, aw = appearance.response_constants(xyz.VIEWING_REFERENCE)
    cones = appearance.expand_wire(appearance.response_from_ja_ab(ja, ab, aw), fl)
    rgb = ((cones * (appearance.CAT16 @ xyz.WHITE)) @ np.linalg.inv(appearance.CAT16).T) @ XYZ_RGB.T
    points = log_encoding_Cineon(np.maximum(rgb, 0.))
    valid = (rgb.min(axis=-1) >= 0.) & (points.max(axis=-1) <= 1.)
    encoded = table_interpolation_tetrahedral(np.clip(points.reshape(-1, 3), 0., 1.), table)
    ucs = xyz.reference_ucs(encoded**2.4 @ RGB_XYZ.T).reshape(rgb.shape)
    centered = ucs[..., 1:] - ucs[:, :1, :, 1:]
    chromatic = valid & (np.linalg.norm(centered, axis=-1) >= 3.)
    angle = np.degrees(np.arctan2(centered[..., 1], centered[..., 0]))

    def intervals(step):
        supported = np.logical_and.reduce([np.roll(chromatic, -i, axis=-1) for i in range(step + 1)])
        turn = (np.roll(angle, -step, axis=-1) - angle + 180.) % 360. - 180.
        distance = np.linalg.norm(np.roll(ucs, -step, axis=-2) - ucs, axis=-1)
        reversal = supported & (turn < -.1 * step * .5)

        def stats(domain):
            valid = supported & domain
            backwards = reversal & domain
            report = {"supported": int(valid.sum()), "backwards": int(backwards.sum()),
                      "backwards_over_1_delta_e": int((backwards & (distance > 1.)).sum())}
            if backwards.any():
                worst = np.unravel_index(np.argmin(np.where(valid, turn, np.inf)), turn.shape)
                end = (*worst[:2], (worst[2] + step) % len(degrees))
                report["worst"] = {
                    "j_a": float(ja[worst]), "c": float(ja[worst] * ratio[worst]),
                    "hue": float(degrees[worst[2]]), "turn": float(turn[worst]),
                    "delta_e": float(distance[worst]), "input_rgb": rgb[worst].tolist(),
                    "end_rgb": rgb[end].tolist(), "output_ucs": ucs[worst].tolist(),
                    "end_ucs": ucs[end].tolist(),
                }
            return report

        low = (rgb.max(axis=-1) <= 1.)
        unit_cube = np.logical_and.reduce([np.roll(low, -i, axis=-1) for i in range(step + 1)])
        return {"step_degrees": step * .5, "cineon_domain": stats(True),
                "unit_rgb": stats(unit_cube), "over_one": stats(~unit_cube)}

    return [intervals(1), intervals(10)]


def cube_report(path, opened, displayed, weights):
    _, codes = cube.load_cube(path)
    n = round(len(codes)**(1/3))
    table = codes.reshape(n, n, n, 3).transpose(2, 1, 0, 3)
    det = tetrahedra(table)

    def counts(values):
        return {"total": int(values.size), "reversed": int(np.sum(values < -1e-9)),
                "flat": int(np.sum(np.abs(values) <= 1e-9)), "min": float(np.min(values))}

    # Check the hypothesized EV0 handoff separately before relating any cell to the grade.
    rgb = opened @ XYZ_RGB.T
    cineon = log_encoding_Cineon(np.maximum(rgb, 0.))
    inside = (rgb.min(axis=1) >= -1e-6) & (cineon.max(axis=1) <= 1.)
    values = local_volume(det, cineon)
    proximity = {}
    for name, method in (("tetrahedral", table_interpolation_tetrahedral),
                         ("trilinear", table_interpolation_trilinear)):
        encoded = method(np.clip(cineon, 0., 1.), table)
        pixels = encoded**2.4 @ RGB_XYZ.T
        de = np.linalg.norm(xyz.reference_ucs(pixels) - xyz.reference_ucs(displayed), axis=1)
        proximity[name] = {
            "photo_mean": float(np.average(de[inside], weights=weights[inside])),
            "median_p95_max": np.percentile(de[inside], [50, 95, 100]).tolist(),
            "below_0.01": int(np.sum(inside & (de < .01))),
        }
    first = int(np.ceil(log_encoding_Cineon(0.) * (n - 1)))
    worst = np.unravel_index(np.argmin(det), det.shape)
    reversed_cells = np.argwhere(det < -1e-9)
    axes = np.array(ORDERS)
    if len(reversed_cells):
        steps = np.eye(3, dtype=int)[axes[reversed_cells[:, 3]]]
        offsets = np.concatenate((np.zeros_like(steps[:, :1]), steps.cumsum(axis=1)), axis=1)
        vertices = reversed_cells[:, None, :3] + offsets
        colors = table[tuple(vertices.transpose(2, 0, 1))]
        # For a thin tetrahedron, measure the smallest altitude perpendicular to a face.
        ucs = xyz.reference_ucs(colors**2.4 @ RGB_XYZ.T)
        altitudes = []
        for i in range(4):
            a, b, c = np.delete(ucs, i, axis=1).transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            height = np.sum((ucs[:, i] - a) * normal, axis=1) / np.maximum(
                1e-15, np.linalg.norm(normal, axis=1))
            altitudes.append(abs(height))
        thin = np.percentile(np.min(altitudes, axis=0), [50, 95, 100]).tolist()
    else:
        thin = None
    return {
        "file": path.name, "sha256": sha256(path.read_bytes()).hexdigest(), "size": n,
        "tetrahedra": counts(det), "nonnegative_input_cells": counts(det[first:, first:, first:]),
        "minimum_cell_rgb": list(map(int, worst[:3])), "minimum_axis_order": ORDERS[worst[3]],
        "reversed_min_altitude_ucs_median_p95_max": thin,
        "hue_rings": hue_rings(table),
        "ev0_cineon_hypothesis": {
            "in_range": int(inside.sum()), "in_range_mass": float(weights[inside].sum()),
            "sampled_volumes": counts(values[inside]), "delta_e": proximity,
        },
    }, {"cube_reversed": inside & (values < -1e-9), "cube_flat": inside & (np.abs(values) <= 1e-9)}


def local_diagnostics(inputs, outputs, center, x, y, radius):
    """Regress local affine maps in J'a'b'. Rows are input axes, columns output axes."""
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    inv = np.linalg.pinv(x, rcond=1e-8)
    jac = inv @ y
    residual = y - x @ jac
    sx = np.linalg.svd(x, compute_uv=False)
    sj = np.linalg.svd(jac, compute_uv=False)
    rms = np.linalg.norm(residual, axis=(1, 2)) / np.sqrt(x.shape[1] - 4)
    relative = np.linalg.norm(residual, axis=(1, 2)) / np.maximum(np.linalg.norm(y, axis=(1, 2)), 1e-12)
    supported = (sx[:, -1] > sx[:, 0] / 8.) & (radius <= 10.)
    smooth = supported & (relative <= .3)
    # A thin map can flip orientation under arbitrarily small sampling errors.
    strong = sj[:, -1] > np.maximum(.02 * sj[:, 0], 2. * rms / np.maximum(sx[:, -1], 1e-12))
    det = np.linalg.det(jac)

    # Differentiate along a constant J',C' hue circle. Subtract the mapped
    # neutral of that same J' to avoid interpreting a color cast as a fold.
    tangent = np.column_stack((np.zeros(len(inputs)), -inputs[:, 2], inputs[:, 1]))
    a, b = (outputs[:, 1:] - center).T
    unit = np.column_stack((-b, a)) / np.maximum(a*a + b*b, 1e-12)[:, None]
    derivative = np.einsum("ni,nij,nj->n", tangent, jac[:, :, 1:], unit)
    uncertainty = np.linalg.norm(np.einsum("ni,nij->nj", tangent, inv), axis=-1)
    uncertainty *= np.linalg.norm(np.einsum("nij,nj->ni", residual[:, :, 1:], unit),
                                  axis=-1) / np.sqrt(x.shape[1] - 4)
    valid = smooth & (np.linalg.norm(tangent, axis=-1) >= 5.) & (np.hypot(a, b) >= 3.)
    return {
        "well_sampled": supported, "volume_resolved": smooth & strong,
        "orientation_reversed": smooth & strong & (det < 0.),
        "nearly_flat": smooth & (sj[:, -1] < .01 * sj[:, 0]),
        "hue_resolved": valid, "hue_reversed": valid & (derivative + 2. * uncertainty < -.1),
        "lightness_reversed": smooth & (jac[:, 0, 0] + 2. * rms / np.maximum(sx[:, -1], 1e-12) < -.05),
    }


def diagnose(inputs, pixels, neighbors, distances, display, is_ramp, source_y):
    output = xyz.reference_ucs(pixels)
    ramp = np.flatnonzero(is_ramp)
    ramp = ramp[np.argsort(inputs[ramp, 0])]
    center = np.column_stack([np.interp(inputs[:, 0], inputs[ramp, 0], output[ramp, i],
                                        left=np.nan, right=np.nan) for i in (1, 2)])
    flags = {}
    for k in NEIGHBORS:
        chunks = []
        for offset in range(0, len(inputs), 4096):
            batch = slice(offset, offset + 4096)
            idx = neighbors[batch, :k]
            chunks.append(local_diagnostics(inputs[batch], output[batch], center[batch],
                                            inputs[idx], output[idx], distances[batch, k-1]))
        for name in chunks[0]:
            values = np.concatenate([chunk[name] for chunk in chunks])
            flags[name] = flags.get(name, True) & values
    rgb = pixels @ XYZ_RGB.T
    flags["channel_at_limit"] = (rgb.min(axis=1) <= 1e-6)
    if display:
        flags["channel_at_limit"] |= rgb.max(axis=1) >= 1. - 1e-6
    flags["reversed_interior"] = ((flags["hue_reversed"] | flags["orientation_reversed"])
                                  & ~flags["channel_at_limit"])
    pairs = np.nonzero((distances[:, 1:] <= .5))
    first, second = pairs[0], neighbors[pairs[0], pairs[1] + 1]
    jumps = np.linalg.norm(output[first] - output[second], axis=1) >= 3.
    flags["close_pair_jump"] = np.zeros(len(pixels), dtype=bool)
    flags["close_pair_jump"][first[jumps]] = True
    flags["close_pair_jump"][second[jumps]] = True
    _, inverse, repeated = np.unique(pixels, axis=0, return_inverse=True, return_counts=True)
    flags["duplicate"] = repeated[inverse] > 1
    # Check how far apart the *inputs* to each repeated output are. The
    # largest per-axis span is a lower bound for that group's UCS diameter.
    low = np.full((len(repeated), 3), np.inf)
    high = -low
    np.minimum.at(low, inverse, inputs)
    np.maximum.at(high, inverse, inputs)
    flags["duplicate_span_over_3"] = (high - low).max(axis=1)[inverse] > 3.
    flags["reversal"] = flags["orientation_reversed"] | flags["hue_reversed"] | flags["lightness_reversed"]
    flags["collapsed"] = flags["nearly_flat"] | flags["duplicate"]
    flags["suspect"] = flags["reversal"] | flags["collapsed"] | flags["close_pair_jump"]
    flags["interior_resolved"] = flags["volume_resolved"] & ~flags["channel_at_limit"] & ~flags["suspect"]
    diff = np.diff(output[ramp, 0])
    stable = np.all(pixels[ramp[1:]] == pixels[ramp[:-1]], axis=1)
    edges = np.r_[0, np.flatnonzero(~stable) + 1, len(ramp)]
    longest = int(np.argmax(np.diff(edges)))
    first, last = edges[longest:longest+2]
    gray = {"points": len(ramp), "decreasing_steps": int((diff < -1e-4).sum()),
            "most_negative_step": float(min(0., diff.min())),
            "repeated_steps": int(stable.sum()), "longest_constant_run": int(last - first),
            "constant_run_input_y": source_y[ramp[[first, last-1]]].tolist(),
            "black_ucs": output[ramp[0]].tolist(), "white_ucs": output[ramp[-1]].tolist()}
    return flags, gray


def split_exclusions(source, inputs, pixels, display, is_ramp):
    """Detect suspect training pixels without looking at any held-out grade value."""
    exclude = np.zeros(len(inputs), dtype=bool)
    for mask in source.halves():
        rows = inputs[mask]
        distances, neighbors = cKDTree(rows).query(rows, k=max(NEIGHBORS))
        flags, _ = diagnose(rows, pixels[mask], neighbors, distances, display, is_ramp[mask],
                            source.pixels[mask, 1])
        exclude[mask] = flags["suspect"]
    return exclude


def summarize(flags, weights, mask, residual=None):
    weighted = weights * mask
    mass = weighted.sum()
    loss = None if residual is None else np.sum(residual**2, axis=-1) * weighted
    result = {}
    for name, flag in flags.items():
        group = flag & mask
        stats = {"pixels": int(group.sum()), "mass": float(weighted[group].sum() / mass)}
        if loss is not None:
            stats["loss_share"] = float(loss[group].sum() / loss.sum()) if loss.sum() else 0.
        result[name] = stats
    return result


def sensitivity(flags, weights, mask, residual, regions):
    """Re-evaluate identical predictions with suspect or unresolved inputs omitted."""
    result = {}
    for name, keep in (("all", mask), ("without_reversals", mask & ~flags["reversal"]),
                       ("without_suspect", mask & ~flags["suspect"]),
                       ("resolved_interior", mask & flags["interior_resolved"])):
        mass = weights * keep
        loss = np.sum(residual**2, axis=1) * mass
        if mass.sum() == 0. or loss.sum() == 0.:
            continue
        result[name] = {
            "mass": float(mass.sum()), "loss": float(loss.sum() / mass.sum()),
            "loss_share": {k: float(loss[region].sum() / loss.sum()) for k, region in regions.items()},
            "mean_dj": {k: float(np.average(residual[region, 0], weights=mass[region]))
                        for k, region in regions.items() if mass[region].sum()},
        }
    return result


def markdown(report):
    lines = [
        "# Target integrity on the shadow chart", "",
        "Each EXR represents the complete grade. These estimates cannot locate a defect in any one "
        "stage. The direct cube check below applies only to the named file.", "",
        "## Sampled grades", "",
        "Rows count samples across the full chart. Hue estimates require chromatic input and output "
        "relative to the mapped neutral of the same input J′. Local checks must agree using 16 and 32 "
        "neighbors. A backward turn in projected hue need not reverse the full three-dimensional map.", "",
        "| Grade | Hue turns backwards / tested | Volume reversals / tested | Close jumps | "
        "Longest constant gray run | Worst gray step ΔJ′ |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, target in report["targets"].items():
        def count(key):
            return sum(split[key]["pixels"] for split in target["regions"]["all"].values())
        ramp = target["neutral_ramp"]
        lines.append(f"| {name} | {count('hue_reversed')} / {count('hue_resolved')} | "
                     f"{count('orientation_reversed')} / {count('volume_resolved')} | "
                     f"{count('close_pair_jump')} | {ramp['longest_constant_run']} / {ramp['points']} | "
                     f"{ramp['most_negative_step']:.4f} |")
    lines.extend([
        "", "## Photo-weighted coverage", "",
        "The first three columns use the holdout distribution and diagnostics from the full chart. "
        "The last two recompute exclusions independently in each half. The fit mask never reads "
        "held-out grade values. Repeated outputs and nearly flat local maps can reflect quantization "
        "or intentional clipping. Exclusion is a sensitivity check.", "",
        "| Grade | Hue tested | Hue reversal | Repeated output | Fit retained | Holdout retained |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, target in report["targets"].items():
        both = target["regions"]["all"]
        hold = both["holdout"]
        lines.append(f"| {name} | {hold['hue_resolved']['mass']:.2%} | {hold['hue_reversed']['mass']:.4%} | "
                     f"{hold['duplicate']['mass']:.2%} | {1.-both['fit']['split_exclusion']['mass']:.2%} | "
                     f"{1.-hold['split_exclusion']['mass']:.2%} |")
    if "design" in report:
        lines.extend([
            "", "## Impact on fit error", "",
            f"These shares use the same training winners from `{report['design']}`. "
            "The last two columns give the share of remaining holdout loss after omitting all flagged "
            "samples. The blue and lower-midtone groups overlap.", "",
            "| Grade | Hue reversals | Repeated output | All flags | Blue after exclusions | "
            "Lower midtones after exclusions |", "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, target in report["targets"].items():
            hold = target["regions"]["all"]["holdout"]
            after = target["sensitivity"]["holdout"]["without_suspect"]["loss_share"]
            lines.append(f"| {name} | {hold['hue_reversed']['loss_share']:.3%} | "
                         f"{hold['duplicate']['loss_share']:.2%} | {hold['suspect']['loss_share']:.2%} | "
                         f"{after['blue']:.2%} | {after['lower_midtones']:.2%} |")
    if "cube" in report:
        data = report["cube"]
        det = data["tetrahedra"]
        hypothesis = data["ev0_cineon_hypothesis"]
        lines.extend([
            "", "## Direct 2383 check", "",
            f"The encoded RGB interpolation in `{data['file']}` has {det['reversed']:,} reversed "
            f"and {det['flat']:,} near-zero signed volumes among {det['total']:,} tetrahedra. "
            "The hue test sweeps fixed J_A and C, subtracting the output of the same neutral. "
            "It includes only nonnegative Rec.709 input within the Cineon domain.", "",
            "| Step | Linear RGB input | Backwards / tested | Backwards with ΔE > 1 |",
            "| --- | --- | ---: | ---: |",
        ])
        for row in data["hue_rings"]:
            for key, label in (("unit_rgb", "0 to 1"), ("over_one", "Above 1 in at least one channel")):
                stats = row[key]
                lines.append(f"| {row['step_degrees']:g}° | {label} | {stats['backwards']:,} / "
                             f"{stats['supported']:,} | {stats['backwards_over_1_delta_e']:,} |")
        lines.extend([
            "", "A direct Rec.709 Cineon handoff from the 5219 EXR through the tetrahedral cube "
            f"covers {hypothesis['in_range_mass']:.2%} of photo weight and gives "
            f"{hypothesis['delta_e']['tetrahedral']['photo_mean']:.3f} mean ΔE against EV0 on those "
            "samples. This check omits the intermediate gamut operation. It cannot establish "
            "the exact lookup coordinates in the actual grade.",
        ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "profile", "grades", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--cube", type=Path)
    parser.add_argument("--fits", type=Path)
    parser.add_argument("--design", default="black-plain-standard")
    parser.add_argument("--target", nargs=2, action="append", required=True)
    args = parser.parse_args()
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    inputs = xyz.reference_ucs(source.pixels)
    distances, neighbors = cKDTree(inputs).query(inputs, k=max(NEIGHBORS))
    pixels = {key: xyz.read_image(args.grades / (key + ".exr"), source.size) for key, _ in args.target}
    report = {"chart_sha256": source.digest, "profile": profile, "neighbors": NEIGHBORS, "targets": {}}
    extra = {}
    if args.cube:
        report["cube"], extra = cube_report(args.cube, pixels[args.target[0][0]],
                                             pixels[args.target[1][0]], weights * .5)
    if args.fits:
        fit = json.loads((args.fits / "report.json").read_text())
        if fit["chart_sha256"] != source.digest or fit["weights"] != json.loads(json.dumps(profile)):
            raise ValueError("Fit report does not match the chart and weights")
        report["design"] = args.design
    masks = {}
    groups = control_scores.source_groups(source)
    regions = {"all": np.ones(len(inputs), dtype=bool), "lower_midtones": groups["0.01 ≤ Y < 0.05"],
               "blue": groups["Hue 240–300°"], "dark": groups["0 < Y < 0.01"],
               "saturated": groups["0.5 ≤ S < 0.8"], "highlights": groups["Y ≥ 1"]}
    for index, (name, mode) in enumerate(args.target):
        path = args.grades / (name + ".exr")
        digest = sha256(path.read_bytes()).hexdigest()
        flags, ramp = diagnose(inputs, pixels[name], neighbors, distances, mode == "aces",
                               groups["neutral_ramp"], source.pixels[:, 1])
        flags["split_exclusion"] = split_exclusions(source, inputs, pixels[name], mode == "aces",
                                                    groups["neutral_ramp"])
        if index == 1:
            flags.update(extra)
        residual = None
        if args.fits:
            target = fit["targets"][name]
            if target["target_sha256"] != digest or target["mode"] != mode:
                raise ValueError(f"Stale fit for {name}")
            residual = np.load(args.fits / name / args.design / "residuals.npy",
                               allow_pickle=False).reshape(-1, 3)
        report["targets"][name] = {
            "sha256": digest, "mode": mode, "neutral_ramp": ramp,
            "exclusion_sha256": sha256(flags["split_exclusion"].tobytes()).hexdigest(),
            "regions": {key: {part: summarize(flags, weights, mask & region, residual)
                              for part, mask in zip(("fit", "holdout"), source.halves(), strict=True)}
                        for key, region in regions.items()},
        }
        if residual is not None:
            report["targets"][name]["sensitivity"] = {
                part: sensitivity(flags, weights, mask, residual, regions)
                for part, mask in zip(("fit", "holdout"), source.halves(), strict=True)
            }
        for flag, values in flags.items():
            masks[name + "__" + flag] = values
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "flags.npz", **masks)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "results.md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
