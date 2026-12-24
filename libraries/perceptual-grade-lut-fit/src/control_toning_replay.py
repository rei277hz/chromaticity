"""Replay every search, export candidate charts and measure the isolated controls."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.grading_image_study.chart_io import write_xyz
from . import chart_fit, chart_weights, control_report as report, control_scores as scores
from . import control_toning as model, control_toning_select as select, linear, optimizer, xyz


# The synthetic neutral extension is for inspection only. No invented target
# or extra fitting mass is assigned to any sample on this ramp.
RAMP_J = np.linspace(0., float(model.tone._neutral_j(10000.)) * 100., 361)
RAMP_NITS = model.nits(RAMP_J)
REGIONS = np.r_[0., model.GRID[1::2]]
_TONE_INPUT = [9, 10, 11, model.FIT, model.HIGH_FIT, *range(model.TANGENTS.start, model.RISES.stop)]
REFERENCE_MOVES = {
    "white": (1, 2), "exposure": (0,), "black": (model.BASE - 4,), "follow": (model.BASE - 2,),
}


def _curve(x, theta, design, *, mapping=model.curve):
    return jax.jvp(lambda h: mapping(h, theta, design), (x,), (jnp.ones_like(x),))


_curve_jit = jax.jit(_curve, static_argnames=("design", "mapping"))


def curves(theta, design, *, mapping=model.curve, basis=model.tint_weights, sources=(9, 10), colors=model.COLOR):
    inputs = np.r_[theta[list(sources)], 203., theta[11]]
    knot_x = np.asarray(model.tone._neutral_j(inputs)) * 100.
    x = np.r_[RAMP_J, knot_x]
    y, dy = map(np.asarray, _curve_jit(x, theta, design, mapping=mapping))
    if not np.isfinite(y).all() or not np.isfinite(dy).all() or np.any(dy <= 0.):
        raise ValueError(f"Non-monotone Tone for {design.key}")
    weights = np.asarray(basis(jnp.asarray(RAMP_J), design))
    tint = weights @ theta[colors[:weights.shape[1]]]
    end = len(RAMP_J)
    result = {
        "landmarks": {"input_nits": inputs.tolist(), "input_j": knot_x.tolist(),
                      "nominal_j": (design.target[1:] * 100.).tolist(), "actual_j": y[end:].tolist()},
        "mapped": y[:end].tolist(), "derivative": dy[:end].tolist(),
        "elasticity": np.divide(x * dy, y, out=np.ones_like(x), where=y > 0.)[:end].tolist(),
        "a": tint[:, 0].tolist(), "b": tint[:, 1].tolist(),
    }
    return result


def mapped_errors(theta, design, scene, residual, weights, halves):
    points = select._incoming(theta, scene, design=design)
    z = model.level(points, design)
    basis = np.asarray(model.tint_weights(z, design))
    return band_errors(z, basis, residual, weights, halves)


def band_errors(z, basis, residual, weights, halves):
    bins = np.searchsorted(REGIONS[1:], np.asarray(z), side="right")
    result = {}
    for part, mask in halves.items():
        total = weights[mask].sum()
        groups = []
        for i in range(len(REGIONS)):
            rows = mask & (bins == i) & (weights > 0.)
            w = weights[rows]
            groups.append({
                "mass": float(w.sum() / total),
                "mean_residual": np.average(residual[rows], weights=w, axis=0).tolist() if len(w) else None,
                "loss": optimizer.replay_loss(residual[rows], w) if len(w) else None,
            })
        result[part] = {
            "regions": groups,
            "mean_abs_weight": np.average(np.abs(basis[mask]), weights=weights[mask], axis=0).tolist(),
            "peak_weight": np.abs(basis[mask & (weights > 0.)]).max(axis=0).tolist(),
        }
    return result


def overlap(theta, design, scene, mode, weights, *, render=model.render, references=REFERENCE_MOVES,
            inputs=(*_TONE_INPUT, *model.COLOR.ravel())):
    """Fraction of each small native edit reproducible by existing adjustments."""
    active = design.mask(mode)
    names = design.names()
    mass = np.sqrt(weights[:, None])

    def direction(i):
        delta = np.zeros_like(theta)
        delta[i] = 1.
        _, movement = jax.jvp(lambda t: render(t, scene, mode=mode, design=design)[1],
                               (theta,), (delta,))
        return (np.asarray(movement) * mass).ravel()

    groups = {k: [i for i in indices if active[i]] for k, indices in references.items()}
    groups["joint"] = list(dict.fromkeys(i for indices in groups.values() for i in indices))
    columns = {i: direction(i) for i in groups["joint"]}
    result = {}
    for i in inputs:
        if active[i]:
            vec = columns[i] if i in columns else direction(i)
            row = {}
            for key, indices in groups.items():
                others = [columns[k] for k in indices if k != i]
                row[key] = scores.projected_share(vec, np.column_stack(others)) if others else None
            result[names[i]] = row
    return result


def _stats(residual, weights, halves):
    result = {}
    for part, mask in halves.items():
        item = optimizer.statistics(residual[mask], weights[mask])
        item.pop("worst_vertex")
        result[part] = item
    return result


def diagnostics(theta, design, scene, mode, residual, weights, halves):
    supported = halves["holdout"] & (weights > 0.)
    return dict(curves=curves(theta, design), screen=select.screen(theta, design),
                mapped=mapped_errors(theta, design, scene, residual, weights, halves),
                overlap=overlap(theta, design, scene[supported], mode, weights[supported]))


def target(directory, output, phase, batches, grade, mode, source, profile, weights, groups, *,
           model=model, measure=diagnostics, offset=0, budget=None, individual_reset=False):
    count, fit = budget or (model.STARTS, getattr(model, "FULL_FIT", None))
    trials, timing = select.read_trials(directory, batches, grade, source, profile, mode,
                                        starts=count, fit=fit, offset=offset)
    target = chart_fit.target_coordinates(xyz.read_image(grade, source.size), mode)
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    halves = dict(zip(scores.PARTS, source.halves(), strict=True))
    ramp = np.flatnonzero(source.holdout & groups["neutral_ramp"])
    ramp = ramp[np.argsort(source.pixels[ramp, 1])]
    synthetic = RAMP_NITS[:, None] * (linear.XYZ_D65_TO_AP1 @ xyz.WHITE) / 203.
    batch = np.vstack([scene, synthetic])
    baseline = model.BASELINE
    _, coords = model.render(baseline.reset, scene, mode=mode, design=baseline)
    reset = {"start": None, **_stats(np.asarray(coords) - target, weights, halves)}
    designs, fitted = {}, {}
    for design, starts in trials.items():
        active = design.mask(mode)
        names = design.names()
        for trial in starts:
            _, coords = model.render(np.array(trial["settings"]), batch, mode=mode, design=design)
            trial.update(_stats(np.asarray(coords)[:len(scene)] - target, weights, halves))
            trial["bounds"] = report.bounds(trial, active, names)
            if not np.isclose(trial["jax_loss"], trial["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
                raise ValueError(f"Training replay mismatch for {grade.name} / {design.key} / {trial['start']}")
        origin = reset
        if individual_reset and design != baseline:
            _, coords = model.render(design.reset, batch, mode=mode, design=design)
            origin = {"start": None, **_stats(np.asarray(coords)[:len(scene)] - target, weights, halves)}
        best = report.select(origin, starts)
        theta = np.asarray(best.get("settings", design.reset))
        pixels, coords = map(np.asarray, model.render(theta, batch, mode=mode, design=design))
        if not np.isfinite(pixels).all() or not np.isfinite(coords).all():
            raise FloatingPointError(f"Invalid chart for {grade.name} / {design.key}")
        neutral = coords[len(scene):].tolist()
        coords = coords[:len(scene)]
        fitted[design.key] = coords[ramp].tolist()
        residual = coords - target
        folder = output / grade.stem / design.key
        folder.mkdir(parents=True, exist_ok=True)
        write_xyz(folder / "fitted.exr", pixels[:len(scene)], source.size)
        np.save(folder / "residuals.npy", residual.reshape(source.size, source.size, 3), allow_pickle=False)
        winner = scores.breakdown(source, weights, groups, target, coords)
        winner.update(start=best["start"], settings=dict(zip(names, theta.tolist(), strict=True)),
                      bounds=best.get("bounds"), termination=best.get("termination", "reset"),
                      **measure(theta, design, scene, mode, residual, weights, halves))
        winner["curves"]["neutral_output_ucs"] = neutral
        designs[design.key] = {
            "active": [k for k, enabled in zip(names, active, strict=True) if enabled],
            "winner": winner, "starts": starts,
            **({"reset": origin} if individual_reset else {}),
        }
    return {
        "name": grade.name, **report.target_info(grade.stem, mode),
        "target_sha256": sha256(grade.read_bytes()).hexdigest(), "cpu_usage": {phase: timing},
        "reset": reset, "designs": designs,
        "holdout_ramp_ucs": {"source_y": source.pixels[ramp, 1].tolist(), "target": target[ramp].tolist(),
                             "fitted": fitted},
    }


def main(*, model=model, measure=diagnostics, phases=select.PHASES, read_batches=select.batches_from, hue_step=None):
    parser = argparse.ArgumentParser(description=__doc__)
    select.add_common(parser)
    parser.add_argument("--phase", choices=phases, required=True)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text()) if args.selection else None
    batches = read_batches(selection) if selection else model.INITIAL
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    groups = scores.source_groups(source, hue_step=hue_step)
    result = {
        "phase": args.phase, "weights": profile, "chart_sha256": source.digest,
        "coverage": scores.coverage(source, weights, groups),
        "designs": {d.key: d.fields() for batch in batches for d in batch},
        "targets": {},
    }
    for name, mode in args.target:
        # A deduplicated placement round can have no new designs to export.
        (args.output_dir / name).mkdir(parents=True, exist_ok=True)
        result["targets"][name] = target(args.trials, args.output_dir, args.phase, batches,
                                         args.grades / (name + ".exr"), mode, source, profile, weights, groups,
                                         model=model, measure=measure)
    (args.output_dir / "metrics.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
