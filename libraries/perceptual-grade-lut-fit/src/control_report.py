"""Select by training loss and report a forward-only EXR study."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from color_tools.grading_image_study.chart_io import write_xyz
from . import chart_fit, chart_weights, control_density, control_html, control_model, control_scores as scores
from . import control_sweeps, control_warp_report, control_warp_tone, full, full_search, linear, optimizer, xyz
from .control_search import STUDIES, names
from .control_trials import evaluate, load_records, select_parents


def target_info(name, mode):
    """Identify a stock and its exposure pair from the canonical chart filename."""
    if name == "ev0-2383fix" and mode == "aces":
        return {"stock": "Direct", "exposure_ev": 0, "mode": mode}
    exposure, _, stock, *_ = name.split("-")
    ev, compensation = {"ev0": (0, "ev0"), "evm1": (-1, "evp1"), "evm2": (-2, "evp2")}[exposure]
    expected = f"ev0-rgc-{stock}"
    if mode == "aces":
        expected = f"{exposure}-rgc-{stock}-{compensation}-rgc-2383fix"
    if name != expected or mode not in chart_fit.MODES:
        raise ValueError(f"Unexpected {mode} control-study target {name}")
    return {"stock": stock, "exposure_ev": ev, "mode": mode}


def bounds(record, active, controls):
    unit = np.asarray(record["best_unit"])
    return {side: [controls[i] for i in np.flatnonzero(active & mask)]
            for side, mask in (("lower", unit <= 1e-6), ("upper", unit >= 1. - 1e-6))}


def select(reset, starts):
    return min([reset, *starts], key=lambda r: r["fit"]["loss"])


def print_shift(theta, scene, design, weights):
    """Compare the same winning settings immediately before and after Print, without Output."""
    without = np.array(theta)
    without[-1] = 0.
    before, after = (evaluate(t, scene, "xyz", control_density, second=True, **design.options())[1]
                     for t in (without, theta))
    return scores.hue_stats(scores.hue_difference(before, after), weights)


def overlap(theta, design, scene, mode, weights):
    """Measure the response to each native knob at a winner in the final comparison space."""
    options = design.options()
    if design not in control_density.DESIGNS:
        options["second"] = True
    root_mass = np.sqrt(weights[:, None])
    theta = np.asarray(theta)

    def direction(i, linked=None):
        tangent = np.zeros_like(theta)
        tangent[i] = 1.
        if linked is not None:
            tangent[linked] = 1.
        _, delta = jax.jvp(lambda t: control_density.render(t, scene, mode=mode, **options)[1],
                           (theta,), (tangent,))
        return (root_mass * np.asarray(delta)).ravel()

    axes = control_density.RADIAL[:, 0]
    radial = np.column_stack([direction(i, j if design.simple else None)
                              for i, j in zip(axes, control_density.PERP[:, 0], strict=True)])
    warp = radial
    result = {}
    if design.response != "minimal":
        vertical = np.column_stack([direction(i - 1) for i in axes])
        result["vertical_from_radial"] = [scores.projected_share(v, radial) for v in vertical.T]
        warp = np.column_stack((radial, vertical))
    if design.shoulder == "slope":
        slope = direction(control_density.SHOULDER.stop - 1)
        result["slope_from_radial"] = scores.projected_share(slope, radial)
        result["slope_from_warp"] = scores.projected_share(slope, warp)
    return result


def score_target(directory, output, grade, mode, source, weights, profile, groups, model=control_model,
                 *, followup=None, batches=None):
    info = target_info(grade.stem, mode)
    records, usage = load_records(directory, grade, mode, source, profile, model)
    trials = list(model.DESIGNS)
    if followup is not None:
        extra, timing = load_records(followup, grade, mode, source, profile, model, batches)
        if records.keys() & extra.keys():
            raise ValueError("Follow-up cannot replace round-one trials")
        records.update(extra)
        usage.update(timing)
        trials.extend(d for group in batches.values() for d in group)
    target = chart_fit.target_coordinates(xyz.read_image(grade, source.size), mode)
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    halves = dict(zip(scores.PARTS, source.halves(), strict=True))

    def render(theta, design):
        options = design.options()
        if design not in model.DESIGNS:
            options["second"] = True
        return evaluate(theta, scene, mode, model, **options)

    def score(record, design):
        _, coords = render(record["settings"], design)
        residual = coords - target
        for part, mask in halves.items():
            record[part] = optimizer.statistics(residual[mask], weights[mask])
            record[part].pop("worst_vertex")
        if model in (control_density, control_warp_tone) and "jax_loss" in record:
            if not np.isclose(record["jax_loss"], record["fit"]["loss"], rtol=1e-6, atol=1e-9):
                raise ValueError(f"Training replay mismatch for {grade.name} / {design.key} / {record['start']}")
        return record

    reset = score({"settings": model.RESET.tolist(), "start": None}, model.BASELINE)
    designs = {}
    ramp = None
    if "neutral_ramp" in groups:
        rows = np.flatnonzero(source.holdout & groups["neutral_ramp"])
        rows = rows[np.argsort(source.pixels[rows, 1])]
        ramp = {"source_y": source.pixels[rows, 1].tolist(), "target": target[rows].tolist(),
                "fitted": {}}
    for design in trials:
        active = design.mask(mode)
        controls = names(model, design)
        starts = records[design.key]
        for record in starts:
            score(record, design)
            record["bounds"] = bounds(record, active, controls)
        best = select(reset, starts)
        theta = best["settings"]
        pixels, coords = render(theta, design)
        if ramp is not None:
            ramp["fitted"][design.key] = coords[rows].tolist()
        winner = scores.breakdown(source, weights, groups, target, coords)
        if model is control_warp_tone:
            winner["switched"] = control_warp_report.switched(
                theta, design, scene, mode, target, weights, halves)
            mask = source.holdout & (weights > 0.)
            winner["overlap"] = control_warp_report.overlap(theta, design, scene[mask], mode, weights[mask])
        if model is control_density and design.shoulder == "slope":
            mask = source.holdout & (weights > 0.)
            winner["overlap"] = overlap(theta, design, scene[mask], mode, weights[mask])
        if model is control_density and design.shoulder == "print":
            winner["print_hue_shift"] = print_shift(theta, scene[source.holdout], design,
                                                    weights[source.holdout])
        winner.update(start=best["start"], settings=dict(zip(controls, theta, strict=True)),
                      bounds=best.get("bounds"), termination=best.get("termination", "reset"))
        folder = output / grade.stem / design.key
        folder.mkdir(parents=True, exist_ok=True)
        write_xyz(folder / "fitted.exr", pixels, source.size)
        np.save(folder / "residuals.npy", (coords - target).reshape(source.size, source.size, 3),
                allow_pickle=False)
        designs[design.key] = {
            "active": [name for name, enabled in zip(controls, active, strict=True) if enabled],
            "winner": winner, "starts": starts,
        }
    return {
        "name": grade.name, **info, "target_sha256": sha256(grade.read_bytes()).hexdigest(),
        "cpu_usage": usage, "reset": reset, "designs": designs,
        "holdout_ramp_ucs": ramp,
    }


def summarize_starts(report):
    for row in report["ranking"]:
        row["omit_start_pct"] = scores.start_sensitivity(report["targets"], row["design"], report["baseline"])
        row["mean_delta_e"] = float(np.mean([
            t["designs"][row["design"]]["winner"]["holdout"]["mean_delta_e"]
            for t in report["targets"].values()
        ]))


def density_summary(report, selection):
    summarize_starts(report)
    first = {d.key for d in control_density.DESIGNS}
    report["selection"] = selection
    report["sweeps"] = control_sweeps.sweeps()
    report["finalists"] = scores.finalists(report["ranking"], report["baseline"])
    for row in report["ranking"]:
        row["round"] = 1 if row["design"] in first else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "profile", "grades", "search", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--dataset", choices=("original", "shadow"), required=True)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--parents", type=Path)
    parser.add_argument("--followup", type=Path)
    parser.add_argument("--target", nargs=2, action="append", required=True, metavar=("NAME", "MODE"))
    args = parser.parse_args()
    model = STUDIES[args.study]
    if bool(args.parents) != bool(args.followup) or (args.parents and model is not control_density):
        parser.error("--parents and --followup are only used together for the Density study")
    selection = json.loads(args.parents.read_text()) if args.parents else None
    parents = selection["parents"] if selection else None
    batches = model.followup(parents) if selection else {}
    designs = [*model.DESIGNS, *(d for batch in batches.values() for d in batch)]
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    groups = scores.source_groups(source)
    targets = {}
    for name, mode in args.target:
        grade = args.grades / (name + ".exr")
        targets[name] = score_target(args.search, args.output_dir, grade, mode, source,
                                     weights, profile, groups, model, followup=args.followup, batches=batches)
    if selection:
        training = {name: {d.key: target["designs"][d.key]["winner"]["fit"]["loss"] for d in model.DESIGNS}
                    for name, target in targets.items()}
        if select_parents(training)["parents"] != parents:
            raise ValueError("Selected parents do not match the training winners")
    report = {
        "study": args.study,
        "dataset": args.dataset, "chart_sha256": source.digest, "weights": profile,
        "coverage": scores.coverage(source, weights, groups),
        "metric": "Photo-weighted squared modCAM16 UCS delta E",
        "residuals": "Fit minus graded target in J', a', b' in row-major pixel order",
        "search": {
            "selection": "Lowest training loss of native fit-model settings or reset",
            "model": "JAX float64, open XYZ or AP1 limit and ACES 2.0 Rec.709 BT.1886",
            "controls": model.NAMES, "defaults": model.RESET.tolist(),
            "fixed": {**full.FIXED_SETTINGS, "peak_nits": 1000, "direction": "forward"},
            "limits": dict(zip(model.EXTRA, model.SCALES.tolist(), strict=True)),
            "seed": full_search.SEED, "max_iterations": full_search.MAX_ITERATIONS,
            "start_count": model.STARTS, "correction_pairs": full_search.MEMORY,
        },
        "designs": {d.key: asdict(d) for d in designs}, "baseline": model.BASELINE.key,
        "contributions": scores.contributions(targets, model.BASELINE.key),
        "stock_holdout": scores.stock_errors(targets),
        "ranking": scores.rank(targets, model, designs), "factors": scores.comparisons(targets, model, parents),
        "targets": targets,
    }
    if model is control_density:
        density_summary(report, selection)
    elif model is control_warp_tone:
        summarize_starts(report)
        control_warp_report.summarize(report)
    (args.output_dir / "report.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    (args.output_dir / "index.html").write_text(control_html.page(report), encoding="utf-8")


if __name__ == "__main__":
    main()
