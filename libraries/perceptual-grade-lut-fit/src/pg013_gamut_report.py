"""Combine the nine independent studies and compare common Density ranges."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import numpy as np

from . import b16_cone as grid, pg013_gamut_atlas as atlas, pg013_gamut_rays as rays, pg013_spec as spec
from . import pg013_gamut_bounds as integer


def common(rows):
    """Intersect sufficient intervals, keeping the limiting cells identifiable."""
    low = min(rows, key=lambda k: rows[k]["elasticity"][0])
    high = max(rows, key=lambda k: rows[k]["elasticity"][1])
    checks = [r["integer_check"] for r in rows.values()]
    result = atlas.density_range(min(c["elasticity"][0] for c in checks) / integer.SCALE,
                                 max(c["elasticity"][1] for c in checks) / integer.SCALE)
    result["margins"] = {str(d): min(c["margins"][str(d)] for c in checks) / integer.SCALE
                         for d in atlas.DENSITIES}
    size = sum(row["bytes"] for row in rows.values())
    return dict(result, members=list(rows), bytes=size, fits=size < atlas.LIMIT,
                lower_witness=dict(gamut=high, **rows[high]["max_cell"]),
                upper_witness=dict(gamut=low, **rows[low]["min_cell"]) if result["sufficient"][1] else None)


def practical(row):
    """Rank by the worst slice's 99th percentile, then the largest single loss."""
    slices = row["rgb_loss"]["exposures"].values()
    return (max(x["p99_loss"] for x in slices), max(x["max_loss"] for x in slices))


def select(gamuts, layout, group):
    choices = {}
    for name, study in gamuts.items():
        geo = study["geometry"]
        if group == "simple" and (geo["reentry"]["count"] or geo["unbounded"]["count"]):
            continue
        eligible = {}
        for key, row in study["candidates"].items():
            if key == "shipping" or row["layout"] != layout or not row["contained"]:
                continue
            if group != "all" and row["boundary"] != ("inner" if group == "inner" else "true"):
                continue
            if group in ("raw", "simple") and key.endswith("_smooth"):
                continue
            if group != "raw" and row["recommended"] is None:
                continue
            eligible[key] = (row["recommended"][0] if row["recommended"] else 0., *practical(row))
        if eligible:
            choices[name] = min(eligible, key=eligible.get)
    rows = {g: gamuts[g]["candidates"][k] for g, k in choices.items()}
    if not rows:
        return None
    coverage = np.max([practical(row) for row in rows.values()], axis=0)
    return dict(common(rows), choices=choices, excluded=[n for n in gamuts if n not in rows],
                worst_slice_p99=float(coverage[0]), worst_slice_max=float(coverage[1]),
                max_loss=max(row["rgb_loss"]["max_loss"] for row in rows.values()),
                max_rounding=max(row["rounding"] for row in rows.values()))


def summarize(gamuts):
    shipping = common({k: gamuts[k]["candidates"]["shipping"] for k in grid.GAMUTS})
    groups = {group: {layout: select(gamuts, layout, group) for layout in atlas.LAYOUTS}
              for group in ("raw", "true", "inner", "all", "simple")}
    # Prefer single-interval RGB rays, then the widest supported set, then
    # ordinary exposure accuracy among the layouts within the generator limit.
    candidates = {k: v for k, v in groups["simple"].items() if v and v["fits"]}
    layout = min(candidates, key=lambda k: (-len(candidates[k]["members"]), candidates[k]["recommended"][0],
                                            candidates[k]["worst_slice_p99"], candidates[k]["worst_slice_max"]))
    selected = candidates[layout]
    joint = atlas.density_range(min(selected["elasticity"][0], shipping["elasticity"][0]),
                                max(selected["elasticity"][1], shipping["elasticity"][1]))
    return dict(model=spec.MODEL, chart="signed JMh", gamut_order=list(gamuts),
                domain=dict(nits=[0., rays.NITS[-1]], max_abs_j=rays.MAX_J, max_u=rays.MAX_U,
                            rows=rays.ROWS[::4].tolist(), both_lookups_required=True),
                calibration=dict(gamma=spec.GAMMA, white_response=spec.WHITE_RESPONSE,
                                 opponent_gain=spec.OPPONENT_GAIN, ab_to_response=spec.AB_TO_RESPONSE,
                                 cones_to_xyz_d65=spec.CONES_TO_XYZ_D65),
                margin=atlas.MARGIN, table_limit=atlas.LIMIT, tested=atlas.DENSITIES, shipping=shipping,
                groups=groups, recommendation=dict(layout=layout, gamuts=selected["members"],
                                                   with_shipping_tables=joint), gamuts=gamuts)


def interval(row):
    low, high = row["sufficient"]
    left = f"[{math.ceil(low * 10000) / 10000:.4f}, "
    return left + (f"{math.floor(high * 10000) / 10000:.4f}]" if high is not None else "∞)")


def margins(row):
    return " | ".join(f"{row['margins'][str(d)]:.4f}" for d in atlas.DENSITIES)


def report(summary):
    studies = summary["gamuts"]
    recommendation = summary["recommendation"]
    picked = recommendation["layout"]
    group = summary["groups"]["simple"][picked]
    all_gamuts = summary["groups"]["all"][picked]
    joint = recommendation["with_shipping_tables"]
    limiting = all_gamuts["lower_witness"]
    limited = all_gamuts["upper_witness"]
    lines = [
        "# PG 0.1.3 wide-gamut capacity study", "",
        f"Recommended shortlist for DCTL evaluation — {', '.join(rays.SPACES[n] for n in group['members'])}.",
        f"The {picked} layout consumes {group['bytes']:,} bytes. With Blender’s three existing tables, "
        f"the common sufficient interval is {interval(joint)} and the recommended tested range is "
        f"{joint['recommended']}. Maximum sampled boundary loss was {group['max_loss']:.3%}.", "",
        f"Across {len(all_gamuts['members'])} gamuts, the {picked} layout uses {all_gamuts['bytes']:,} bytes. "
        f"The sufficient interval is {interval(all_gamuts)}. Its negative endpoint is limited by "
        f"{rays.SPACES[limiting['gamut']]} at row {limiting['row']}, column {limiting['column']}. "
        f"Maximum sampled loss reaches "
        f"{all_gamuts['max_loss']:.2%} despite passing the Density check.", "",
        "This is an offline study. All products retain their existing gamuts and Density limits.", "",
        f"All claims require both |J| and |J′| ≤ {rays.MAX_J:.6f} (10,000 neutral-equivalent nits). "
        "The new tables devote all 33 rows to this interval. Above it, lookup continues with the last M/r ratio "
        "without clipping. No accuracy, containment or Density guarantee applies there.", "",
        "## Geometry", "",
        "Each ray starts at a positive neutral J and increases native M at fixed hue. A later re-entry "
        "does not extend the connected interval. The inner reference also stops at the first zero adapted cone. "
        "Probe counts include targeted sweeps around primary traces. For the four gamuts with re-entry, "
        "the audit follows the four largest changes in reciprocal radius per slice at 96 heights down to "
        "1/65,536 degree of hue. "
        "They are not estimates of the frequency in photographs.", "",
        "| Gamut | Rays | No exit | Re-entry | Later grazing | Signed before exit | Inner loss at 203 nits, p99 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for study in studies.values():
        g = study["geometry"]
        cost = g["inner_cost"]["exposures"]["203.0"]["p99_loss"]
        lines.append(f"| {g['name']} | {g['probes']:,} | {g['unbounded']['count']} | {g['reentry']['count']} "
                     f"| {g['later_grazing']['count']} | {g['negative_cones']['count']} | {cost:.2%} |")
    lines.extend(["", "## Common Density bounds", "",
                  "For fixed input, Knee and Density, increasing Strength must never raise absolute M before "
                  "Clip Negative. Moving Density itself can increase M. The columns give lower bounds on "
                  "the log slope at each tested Density. A range needs at least 0.05 at both endpoints. "
                  "Intervals are sufficient for the interpolant and rounded inward. An infinite upper endpoint "
                  "means this particular inequality puts no upper limit on Density within the lookup domain.",
                  "",
                  "| Boundary | Layout | Gamuts | KiB | Sufficient interval | −0.60 | −0.65 | −0.70 | +1 |",
                  "|---|---|---:|---:|---|---:|---:|---:|---:|"])
    def add(title, layout, row):
        if row:
            lines.append(f"| {title} | {layout} | {len(row['members'])} | {row['bytes']/1024:.2f} | "
                         f"{interval(row)} | {margins(row)} |")
    add("Current", "fp32", summary["shipping"])
    for name, layouts in summary["groups"].items():
        for layout, row in layouts.items():
            add(name, layout, row)
    if limited:
        lines.extend(["", f"The positive endpoint for the {picked} nine-gamut selection is limited by "
                      f"{rays.SPACES[limited['gamut']]} at row {limited['row']}, column {limited['column']}. "
                      "Rows and columns start at zero."])
    lines.extend(["", "Raw uses the guarded first exit before slope fitting. True and inner allow slope fitting "
                  "against the RGB exit or its intersection with nonnegative cones. All selects the better passing "
                  "boundary per gamut. Simple keeps only single-interval rays passing without slope fitting. "
                  "Each row counts only included gamuts. Rejected candidates remain in the JSON with witnesses.", "",
                  "## Precision in the practical range", "",
                  "Each number measures M capacity lost relative to the first RGB exit, as a fraction of that exit. "
                  "Pixel differences depend on the input and the shoulder settings. The table lists the "
                  "99th percentile over 3,600 equally spaced "
                  "hues at each neutral-equivalent luminance. The maximum also includes independent random probes, "
                  "the black limit, row edges and primary traces.", "",
                  "| Gamut | Candidate | " + " | ".join(f"{x:g} nit" if x == 1 else f"{x:g} nits" for x in rays.NITS)
                  + " | Maximum |",
                  "|---|---|" + "---:|" * (len(rays.NITS) + 1)])
    for name, key in summary["groups"]["all"][picked]["choices"].items():
        row = studies[name]["candidates"][key]
        loss = row["rgb_loss"]
        data = " | ".join(f"{x['p99_loss']:.2%}" for x in loss["exposures"].values())
        lines.append(f"| {rays.SPACES[name]} | {key} | {data} | {loss['max_loss']:.2%} |")
    lines.extend(["", "## Storage and audit", "",
                  f"The largest relative change in knot capacity from storage was {all_gamuts['max_rounding']:.4%} "
                  f"for the nine {picked} tables and {group['max_rounding']:.4%} for the shortlist. "
                  "The large losses near re-entry arise mainly from fitting a continuous conservative boundary "
                  "across a rapid change in the first RGB exit.", "",
                  "The FP32 reference has 96 hue samples per row and the smaller FP32 layout has 36. "
                  "The packed layout stores 72 upward-rounded 16-bit reciprocals, two per 32-bit word, "
                  "one FP32 scale per gamut and the original three FP32 angles per row. Its four reciprocal "
                  "taps each add a bit extraction, conversion and multiply. All layouts interpolate six "
                  "angle values and four reciprocal values per lookup. Sizes include scales and exclude code. "
                  "The DCTL generator currently requires less than 48 KiB for the table. No Resolve timings were measured.",
                  "",
                  "With x = U/B and E = d ln B / d ln |J′|, the slope is 1 + D ln(2) E · 4x/(1+x)². "
                  "The last factor lies in [0,1]. At fixed row position E is linear fractional in hue fraction, "
                  "so both moving edges suffice. Each edge has a ratio of cubics in the nonnegative basis "
                  "(1−t)^(3−i) t^i. Positive denominator coefficients bound it by the coefficient ratios. "
                  "Continuity joins cells. At zero capacity M′ = (1−Strength) M.", "",
                  "Every decoded table was checked with integer arithmetic on the stored binary coefficients, "
                  "including both sides of moving edges. The current tables use a partial last cell. "
                  "The summary records outward bounds in billionths and a rational upper bound for ln(2). "
                  "The log-slope check concerns ideal interpolation. RGB containment and precision are sampled. "
                  "No Lean proof or device rounding guarantee is claimed.", "",
                  "Signed J uses the same radius at |J|. Only the positive-J, full-Strength case is checked for "
                  "RGB containment. Partial Strength may leave colors outside. The summary counts second lookups "
                  "beyond the domain and excludes those steps from the monotonicity and RGB measurements.", ""])
    return "\n".join(lines)


def collect(paths, output):
    studies, arrays = {}, {}
    for path in paths:
        study = json.loads((path / "metrics.json").read_text())
        name = study["geometry"]["gamut"]
        with np.load(path / "tables.npz", allow_pickle=False) as stored:
            for key, row in study["candidates"].items():
                prefix = key + "__"
                data = {k[len(prefix):]: stored[k] for k in stored.files if k.startswith(prefix)}
                table = atlas.decode(data)
                if sha256(table.astype("<f4").tobytes()).hexdigest() != row["decoded_sha256"]:
                    raise ValueError(f"Mismatched decoded table for {name} {key}")
                check = integer.bounds(table, key == "shipping")
                low, high = check["elasticity"]
                np.testing.assert_allclose([low / integer.SCALE, high / integer.SCALE], row["elasticity"],
                                           atol=1.01e-9, rtol=0.)
                if check["cells"] != row["cells"]:
                    raise ValueError("Mismatched cell count")
                allowed = [d for d in atlas.DENSITIES if d < 0 and
                           min(check["margins"][str(d)], check["margins"]["1.0"]) >= atlas.MARGIN * integer.SCALE]
                if row["recommended"] != ([min(allowed), 1.] if allowed else None):
                    raise ValueError("Integer audit disagrees with Density decision")
                row["integer_check"] = check
                row["prefix"] = name + "__" + prefix
                arrays.update({row["prefix"] + k: value for k, value in data.items()})
        studies[name] = study
    if list(studies) != list(rays.SPACES):
        raise ValueError("Incomplete gamut study or unexpected order")
    summary = summarize(studies)
    output.mkdir(exist_ok=True, parents=True)
    archive = output / "tables.npz"
    np.savez(archive, **arrays)
    summary["tables_sha256"] = sha256(archive.read_bytes()).hexdigest()
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (output / "report.md").write_text(report(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    collect(args.inputs, args.output_dir)
