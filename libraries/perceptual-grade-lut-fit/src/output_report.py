"""Verify, replay and rank the private 64-start Output comparison."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import contribution_scores, full, linear, optimizer, oracle, output_fit, stages, tone, warp
from .weights import load_profile


def rounded_settings(model, theta):
    """Round to DCTL increments, preserving ordered landmarks and certified Warp."""
    output_digits = [0 if name.endswith("_ja") else 2 for name in model.NAMES[output_fit.OUTPUT:]]
    digits = [2, 4, 4, 2, 2, 1, 1, 1, 1, 2, 1, 1, 3, 0,
              *([2, 1, 1, 1, 1] * 6), 2, *([1] * 8), 2, 2, 2, 2, 2, 3, 2, *output_digits]
    rounded = np.array([round(float(value), places)
                        for value, places in zip(theta, digits, strict=True)])
    adjustments = {}
    if rounded[10] <= rounded[9]:
        rounded[10] = (int(np.floor(rounded[9] * 10)) + 1) / 10
        adjustments["input_midtones_nits"] = float(rounded[10])
    if model.uses_slope and rounded[65] <= rounded[64]:
        rounded[65] = rounded[64] + 1.
        adjustments["slope_highlight_ja"] = float(rounded[65])
    if not warp.certified(rounded[full.WARP]):
        geometry = np.arange(full.WARP.start, full.WARP.stop - 1).reshape(6, 5)[:, 1:]
        for scale in np.linspace(.999, 0., 1000):
            rounded[geometry] = np.round(theta[geometry] * scale, 1)
            if warp.certified(rounded[full.WARP]):
                adjustments["warp_geometry_scale"] = float(scale)
                break
    model.to_unit(rounded)
    return rounded, adjustments


def bound_hits(model, theta):
    lower, upper = model.bounds
    lower = np.r_[linear.LOWER, tone.LOWER, warp.LOWER, stages.LOWER[:-4], lower]
    upper = np.r_[linear.UPPER, tone.UPPER, warp.UPPER, stages.UPPER[:-4], upper]
    hits = {}
    for name, value, low, high in zip(model.NAMES, theta, lower, upper, strict=True):
        if np.isclose(value, low, rtol=0., atol=1.e-8):
            hits[name] = "minimum"
        elif np.isclose(value, high, rtol=0., atol=1.e-8):
            hits[name] = "maximum"
    if model.uses_slope and np.isclose(theta[65] - theta[64], 1., rtol=0., atol=1.e-8):
        hits["slope_highlight_ja"] = "shadow transition + 1"
    return hits


def check_starts(model, records):
    if [record["start"] for record in records] != list(range(output_fit.START_COUNT)):
        raise ValueError("Expected exactly 64 distinct matched starts")
    for record, initial in zip(records, model.initial_points(), strict=True):
        np.testing.assert_array_equal(record["initial_unit"], initial)
        model.to_unit(record["settings"])
        if not np.isfinite([record["jax_loss"], record["reference_loss"]]).all():
            raise ValueError("Nonfinite score in start records")


def export(cube, directory, variant, fits):
    model = output_fit.MODELS[variant]
    weights, profile = load_profile()
    if (fits["variant"] != variant or fits["profile"] != profile or
            fits["target_sha256"] != sha256(cube.read_bytes()).hexdigest()):
        raise ValueError("Search provenance differs from the supplied LUT, profile or variant")
    workers = fits["workers"]
    records = sorted((row for worker in workers for row in worker["records"]), key=lambda row: row["start"])
    check_starts(model, records)
    report = optimizer.finish(cube, directory, workers, variant, weights, profile, utilization=fits["cpu_usage"])
    best = report["best"]
    losses = np.array([row["reference_loss"] for row in records])
    np.testing.assert_allclose(best["loss"], np.min(losses), rtol=1e-9, atol=1e-9)
    theta = np.array([best["settings"][name] for name in model.NAMES])
    rounded, adjustments = rounded_settings(model, theta)
    scene, targets = optimizer.inputs(cube)
    _, replay = oracle.replay(rounded, scene, variant=variant)
    report["variant"] = variant
    report["rounded"] = {
        "settings": dict(zip(model.NAMES, rounded.tolist(), strict=True)),
        "adjustments": adjustments, **optimizer.statistics(replay - targets, weights),
    }
    report["search"].update(
        design={"reset": 1, "warm": 1, "nearby": 30, "broad": 32},
        terminations=dict(Counter(row["termination"] for row in records)),
        replay_loss_quantiles=dict(zip(("min", "p25", "median", "p75", "max"),
                                       np.percentile(losses, [0, 25, 50, 75, 100]).tolist(), strict=True)),
        converged=sum(row["converged"] for row in records),
    )
    best["bound_hits"] = bound_hits(model, theta)
    report["off_grid"] = {
        "seed": contribution_scores.SAMPLE_SEED,
        "target": "Tetrahedral interpolation of encoded LUT values before gamma decoding",
        **contribution_scores.scorer(cube)(theta, variant=variant),
    }
    write_json(directory / "report.json", report)


def comparison(reports):
    if Counter(report["variant"] for report in reports) != Counter(output_fit.MODELS.keys()):
        raise ValueError("Expected exactly one report per Output and gamut configuration")
    shared = ("target", "target_sha256", "lattice", "source", "fixed_settings", "tone", "metric", "ocio")
    provenance = {key: reports[0][key] for key in shared}
    rows = []
    for report in reports:
        if any(report[key] != provenance[key] for key in shared):
            raise ValueError("Comparison provenance mismatch")
        variant = report["variant"]
        model = output_fit.MODELS[variant]
        search = report["search"]
        best = report["best"]
        output = report["output"]
        if (search["control_order"] != list(model.NAMES) or output["family"] != model.family
                or output["gamut"] != model.gamut or output["limit_to_gamut"] != bool(model.gamut)):
            raise ValueError(f"Wrong configuration for {variant}")
        check_starts(model, search["starts"])
        losses = [record["reference_loss"] for record in search["starts"]]
        if best["start"] != int(np.argmin(losses)):
            raise ValueError(f"Inconsistent winner for {variant}")
        np.testing.assert_allclose(best["loss"], min(losses), rtol=1e-9, atol=1e-9)
        rows.append({
            "variant": variant, "output": output, "controls": len(model.NAMES),
            "best": best, "reset": report["reset"], "rounded": report["rounded"],
            "off_grid": report["off_grid"], "losses": losses,
            **{key: search[key] for key in ("start_count", "design", "replay_loss_quantiles",
                                           "terminations", "converged", "cpu_usage")},
        })
    rows.sort(key=lambda row: row["best"]["loss"])
    by_variant = {row["variant"]: row for row in rows}
    for rank, row in enumerate(rows, 1):
        off = by_variant["full-" + row["output"]["family"] + "-off"]
        differences = np.subtract(row["losses"], off["losses"])
        row.update(rank=rank, loss_change_from_off=row["best"]["loss"] - off["best"]["loss"],
                   paired_wins_over_off=int(np.sum(differences < 0.)),
                   median_paired_change_from_off=float(np.median(differences)))
    return {**provenance, "configurations": rows,
            "total_starts": sum(len(row["losses"]) for row in rows),
            "continuous_winner": rows[0]["variant"],
            "rounded_winner": min(rows, key=lambda row: row["rounded"]["loss"])["variant"]}


def markdown(report):
    rows = report["configurations"]
    lines = [
        "# Kodak 2383 Output comparison", "",
        f"{len(rows)} configurations, {report['total_starts']:,} starts. Lower scores are better. "
        "Loss is the photo-weighted mean squared ΔE from independent replay. "
        "The off-grid and gray ramp columns use uniform samples.", "",
        "| Rank | Output | Limit | Loss | Δ vs off | Median loss | Mean ΔE | P95 | Max | Rounded loss | Off-grid P95 | Gray P95 | Start |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        best, output, grid = row["best"], row["output"], row["off_grid"]
        lines.append(
            f"| {row['rank']} | {output['family']} | {output['gamut'] or 'off'} | {best['loss']:.6f} "
            f"| {row['loss_change_from_off']:+.5f} | {row['replay_loss_quantiles']['median']:.4f} "
            f"| {best['mean_delta_e']:.4f} | {best['p95_delta_e']:.4f} | {best['max_delta_e']:.4f} "
            f"| {row['rounded']['loss']:.6f} | {grid['uniform']['p95_delta_e']:.4f} "
            f"| {grid['gray_ramp']['p95_delta_e']:.4f} | {best['start']} |")
    lines.extend(["", "## Search diagnostics", "",
                  "Paired wins count starts that beat the same start with the limiter off. "
                  "The paired median is the median difference of those losses.", "",
                  "| Configuration | Paired wins | Paired median | Converged | Iteration limit | No descent | Seconds |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for row in rows:
        counts = row["terminations"]
        lines.append(
            f"| {row['variant']} | {row['paired_wins_over_off']} | {row['median_paired_change_from_off']:+.4f} "
            f"| {row['converged']} | {counts.get('iteration limit', 0)} "
            f"| {counts.get('no certified descent step accepted', 0)} | {row['cpu_usage']['wall_seconds']:.1f} |")
    lines.extend(["", "## Winning recipes", "",
                  "The rounded recipe is the continuous winner of its own configuration snapped to DCTL steps. "
                  "All recipes use a 203-nit input white, a 1,000-nit peak anchor and unity H–K and Saturation Gain."])
    for variant in dict.fromkeys((report["continuous_winner"], report["rounded_winner"])):
        row = next(item for item in rows if item["variant"] == variant)
        lines.extend(["", f"### {variant}", "", "| Control | Continuous | Rounded |", "|---|---:|---:|"])
        for name, value in row["best"]["settings"].items():
            lines.append(f"| {name} | {value:.10g} | {row['rounded']['settings'][name]:g} |")
    return "\n".join(lines) + "\n"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cube", type=Path)
    parser.add_argument("--variant", choices=output_fit.MODELS)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--fits", type=Path)
    inputs.add_argument("--reports", type=Path, nargs="+")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.fits:
        if args.cube is None or args.variant is None:
            parser.error("--fits requires --cube and --variant")
        export(args.cube, args.output_dir, args.variant, json.loads(args.fits.read_text()))
    else:
        data = comparison([json.loads(path.read_text()) for path in args.reports])
        write_json(args.output_dir / "comparison.json", data)
        (args.output_dir / "results.md").write_text(markdown(data))


if __name__ == "__main__":
    main()
