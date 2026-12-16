"""Verify, replay and rank the private 64-start Output comparison."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from . import contribution_scores, full, linear, optimizer, oracle, output_fit, stages, tone, warp
from .weights import load_profile


def rounded_settings(model, theta):
    """Round to DCTL increments, preserving ordered landmarks and certified Warp."""
    output_digits = [0 if name.endswith("_ja") or name.startswith(("focus_j_", "direct_j_")) else 2 for name in model.NAMES[output_fit.OUTPUT:]]
    digits = [2, 4, 4, 2, 2, 1, 1, 1, 1, 2, 1, 1, 3, 0,
              *([2, 1, 1, 1, 1] * 6), 2, *([1] * 8), 2, 2, 2, 2, 2, 3, 2, *output_digits]
    rounded = np.array([round(float(value), places)
                        for value, places in zip(theta, digits, strict=True)])
    adjustments = {}
    if rounded[10] <= rounded[9]:
        rounded[10] = (int(np.floor(rounded[9] * 10)) + 1) / 10
        adjustments["input_midtones_nits"] = float(rounded[10])
    high = model.NAMES.index("slope_highlight_ja")
    if rounded[high] <= rounded[high - 1]:
        rounded[high] = rounded[high - 1] + 1.
        adjustments["slope_highlight_ja"] = float(rounded[high])
    index = output_fit.OUTPUT + 2
    knee = rounded[output_fit.OUTPUT]
    if knee * abs(rounded[index]) > .9 + 1.e-12:
        rounded[index] = np.copysign(np.floor(90. / knee + 1.e-9) / 100., rounded[index])
        adjustments[model.NAMES[index]] = float(rounded[index])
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
    lower = np.r_[linear.LOWER, tone.LOWER, warp.LOWER, stages.LOWER[:stages.OUTPUT], lower]
    upper = np.r_[linear.UPPER, tone.UPPER, warp.UPPER, stages.UPPER[:stages.OUTPUT], upper]
    hits = {}
    for name, value, low, high in zip(model.NAMES, theta, lower, upper, strict=True):
        if np.isclose(value, low, rtol=0., atol=1.e-8):
            hits[name] = "minimum"
        elif np.isclose(value, high, rtol=0., atol=1.e-8):
            hits[name] = "maximum"
    high = model.NAMES.index("slope_highlight_ja")
    if np.isclose(theta[high] - theta[high - 1], 1., rtol=0., atol=1.e-8):
        hits["slope_highlight_ja"] = "shadow transition + 1"
    if np.isclose(theta[output_fit.OUTPUT] * abs(theta[output_fit.OUTPUT + 2]), .9, rtol=0., atol=1.e-8):
        hits["slope_knee_product"] = "maximum"
    return hits


def check_starts(model, records):
    if [record["start"] for record in records] != list(range(output_fit.START_COUNT)):
        raise ValueError("Expected exactly 64 distinct matched starts")
    for record, initial in zip(records, model.initial_points(), strict=True):
        np.testing.assert_array_equal(record["initial_unit"], initial)
        model.to_unit(record["settings"])
        if not np.isfinite([record["jax_loss"], record["reference_loss"]]).all():
            raise ValueError("Nonfinite score in start records")


def equivalent_focus(theta, *, direct=False):
    """Translate the Slope winner when the destination can reach its endpoint."""
    slope = theta[output_fit.OUTPUT + 2]
    if direct and slope < 0.:
        return None
    handle = 0. if direct else (-100. if slope >= 0. else 100.)
    translated = np.r_[theta, 1., np.full(6, handle)]
    translated[output_fit.OUTPUT + 2] = abs(slope)
    return translated


def steering_diagnostics(model, theta, scene, targets, weights, loss):
    def score(settings, variant=model.variant):
        _, replay = oracle.replay(settings, scene, variant=variant)
        return optimizer.replay_loss(replay - targets, weights)

    index = output_fit.OUTPUT + 2
    result = {"slope_control": float(theta[index])}
    if model.focus:
        endpoint = theta.copy()
        endpoint[-6:] = 0. if model.direct else -100.
        result["black_focus_loss"] = score(endpoint)
    else:
        for variant, key in ((output_fit.FOCUS, "focus"), (output_fit.DIRECT, "direct_focus")):
            translated = equivalent_focus(theta, direct=variant == output_fit.DIRECT)
            if translated is None:
                result[f"equivalent_{key}_loss"] = None
                continue
            equivalent_loss = score(translated, variant)
            np.testing.assert_allclose(equivalent_loss, loss, rtol=0., atol=1.e-8)
            result[f"equivalent_{key}_loss"] = equivalent_loss
            result[f"{key}_output"] = dict(zip(output_fit.MODELS[variant].NAMES[output_fit.OUTPUT:],
                                              translated[output_fit.OUTPUT:].tolist(), strict=True))

    to_ap1 = linear.XYZ_D65_TO_AP1 @ linear.reference_matrix(theta[:9]) @ linear.AP1_TO_XYZ_D65
    before = full.reference_physical_chart(scene @ to_ap1.T, theta)
    after = model.reference_output(before, theta)
    removed = np.maximum(0., np.linalg.norm(before[:, 1:], axis=1) - np.linalg.norm(after[:, 1:], axis=1))
    mass = weights * removed
    for cap, suffix in ((.4, "040"), (.45, "045")):
        over = np.abs(after[:, 0] - before[:, 0]) > cap * removed + 1.e-9
        result[f"removed_chroma_share_over_{suffix}"] = float(mass[over].sum() / mass.sum()) if mass.sum() else None
        capped = theta.copy()
        capped[index] = np.clip(theta[index], -cap, cap)
        result[f"capped_loss_{suffix}"] = score(capped)
    opposite = model.reference_output(before * [1., -1., -1.], theta)
    result["opposite_hue_rms_ja"] = float(np.sqrt(np.average((after[:, 0] - opposite[:, 0])**2, weights=weights)))
    return result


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
    report["steering"] = {name: steering_diagnostics(model, values, scene, targets, weights, report[name]["loss"])
                          for name, values in (("best", theta), ("rounded", rounded))}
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
                or output["gamut"] != model.gamut or output["limit_to_gamut"] is not False):
            raise ValueError(f"Wrong configuration for {variant}")
        check_starts(model, search["starts"])
        losses = [record["reference_loss"] for record in search["starts"]]
        if best["start"] != int(np.argmin(losses)):
            raise ValueError(f"Inconsistent winner for {variant}")
        np.testing.assert_allclose(best["loss"], min(losses), rtol=1e-9, atol=1e-9)
        rows.append({
            "variant": variant, "output": output, "controls": len(model.NAMES),
            "best": best, "reset": report["reset"], "rounded": report["rounded"],
            "off_grid": report["off_grid"], "losses": losses, "steering": report["steering"],
            **{key: search[key] for key in ("start_count", "design", "replay_loss_quantiles",
                                           "terminations", "converged", "cpu_usage")},
        })
    rows.sort(key=lambda row: row["best"]["loss"])
    by_variant = {row["variant"]: row for row in rows}
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    pairs = []
    for a, b in combinations(output_fit.MODELS, 2):
        first, second = by_variant[a], by_variant[b]
        differences = np.subtract(first["losses"], second["losses"])
        pairs.append(dict(first=a, second=b, first_wins=int(np.sum(differences < 0.)),
                          second_wins=int(np.sum(differences > 0.)), ties=int(np.sum(differences == 0.)),
                          best_change=first["best"]["loss"] - second["best"]["loss"],
                          median_paired_change=float(np.median(differences))))
    return {**provenance, "configurations": rows, "pairs": pairs,
            "total_starts": sum(len(row["losses"]) for row in rows),
            "continuous_winner": rows[0]["variant"],
            "rounded_winner": min(rows, key=lambda row: row["rounded"]["loss"])["variant"]}


def markdown(report):
    rows = report["configurations"]
    lines = [
        "# Kodak 2383 Output comparison", "",
        f"{len(rows)} configurations, {report['total_starts']:,} starts. Lower scores are better. "
        "Loss is the photo-weighted mean squared ΔE from independent replay. "
        "All fits use AP1 with limiting off. The off-grid and gray ramp columns use uniform samples.", "",
        "| Rank | Output | Gamut | Loss | Median loss | Mean ΔE | P95 | Max | Rounded loss | Off-grid P95 | Gray P95 | Start |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        best, output, grid = row["best"], row["output"], row["off_grid"]
        lines.append(
            f"| {row['rank']} | {output['family']} | {output['gamut']} | {best['loss']:.6f} "
            f"| {row['replay_loss_quantiles']['median']:.4f} "
            f"| {best['mean_delta_e']:.4f} | {best['p95_delta_e']:.4f} | {best['max_delta_e']:.4f} "
            f"| {row['rounded']['loss']:.6f} | {grid['uniform']['p95_delta_e']:.4f} "
            f"| {grid['gray_ramp']['p95_delta_e']:.4f} | {best['start']} |")
    lines.extend(["", "## Matched starts", "",
                  "Each difference is the first score minus the second. The paired median uses all 64 differences.", "",
                  "| First | Second | First wins | Second wins | Ties | Best difference | Paired median |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for pair in report["pairs"]:
        lines.append(f"| {pair['first']} | {pair['second']} | {pair['first_wins']} | {pair['second_wins']} "
                     f"| {pair['ties']} | {pair['best_change']:+.6f} | {pair['median_paired_change']:+.6f} |")
    lines.extend(["", "## Search diagnostics", "",
                  "| Configuration | Converged | Iteration limit | No descent | Seconds |",
                  "|---|---:|---:|---:|---:|"])
    for row in rows:
        counts = row["terminations"]
        lines.append(
            f"| {row['variant']} "
            f"| {row['converged']} | {counts.get('iteration limit', 0)} "
            f"| {counts.get('no certified descent step accepted', 0)} | {row['cpu_usage']['wall_seconds']:.1f} |")
    lines.extend(["", "## Steering replays", "",
                  "These replays are excluded from the searches and rankings. Each cap reduces only the magnitude "
                  "of the slope control. Black focus sets all offsets to −100% or all direct handles to zero. "
                  "The two shares weight removed chroma by photograph frequency and use absolute effective slope "
                  "|ΔJ_A / ΔC|. The last column gives the photo-weighted RMS lightness change after rotating only "
                  "the input hue at Output by 180°.", "",
                  "| Output | Recipe | Slope or max | Share > 0.40 | Share > 0.45 | Loss at cap 0.40 | Loss at cap 0.45 | Black focus loss | Opposite hue RMS ΔJ_A |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])

    def display(value, fmt=".6f"):
        return "n/a" if value is None else format(value, fmt)

    for row in rows:
        for key in ("best", "rounded"):
            d = row["steering"][key]
            lines.append(f"| {row['output']['family']} | {key} | {d['slope_control']:.6f} "
                         f"| {display(d['removed_chroma_share_over_040'], '.2%')} "
                         f"| {display(d['removed_chroma_share_over_045'], '.2%')} "
                         f"| {d['capped_loss_040']:.6f} | {d['capped_loss_045']:.6f} "
                         f"| {display(d.get('black_focus_loss'))} | {d['opposite_hue_rms_ja']:.6f} |")
    fixed = next(row for row in rows if row["variant"] == output_fit.BASELINE)
    lines.extend(["", "Slope can be replayed through Focus at either endpoint. Direct Focus can reproduce "
                  "nonnegative slopes at black. Its handles cannot reach cube white for negative slopes.", "",
                  "| Recipe | Slope loss | As Focus | As Direct Focus |", "|---|---:|---:|---:|"])
    for key in ("best", "rounded"):
        d = fixed["steering"][key]
        lines.append(f"| {key} | {fixed[key]['loss']:.8f} | {d['equivalent_focus_loss']:.8f} "
                     f"| {display(d['equivalent_direct_focus_loss'], '.8f')} |")
    lines.extend(["", "## Winning recipes", "",
                  "The rounded recipe is the continuous winner of its own configuration snapped to DCTL steps. "
                  "All recipes use a 203-nit input white, a 1,000-nit peak anchor and unity H–K and Saturation Gain."])
    for row in rows:
        variant = row["variant"]
        hits = ", ".join(f"{k} ({v})" for k, v in row["best"]["bound_hits"].items())
        repairs = ", ".join(f"{k} = {v:g}" for k, v in row["rounded"]["adjustments"].items())
        lines.extend(["", f"### {variant}", "", f"Controls at bounds — {hits or 'none'}", "",
                      f"Rounding adjustments — {repairs or 'none'}", "",
                      "| Control | Continuous | Rounded |", "|---|---:|---:|"])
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
