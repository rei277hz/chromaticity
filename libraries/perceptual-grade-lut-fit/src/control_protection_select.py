"""Training-only placement of two Tone anchors, three Toning anchors and a shared shadow join."""
import argparse
from dataclasses import replace
from itertools import product
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from . import chart_fit, chart_weights, cli, control_landmark_select as placement, control_landmarks as model
from . import control_protection as study, control_three_select as three, control_toning as parent
from . import control_toning_select as trials, cpu, full_search, optimizer, xyz


PHASES = ("capacity", "anchors")
DIMENSIONS = 6
SEEDS = 32
PLACEMENT_STEPS = 350
POLISH_STEPS = 55
# Report the same transition coordinates at every snapped layout, including
# logarithmic probes below 5 and the current join at 60.
SWEEP = tuple(sorted({1., 2., 4., 8., 16., 32., 64., *np.arange(5., study.UPPER_J + 1., 5.)}))


def _knots(u, layout):
    x, z = three._levels(u[:2]), three._levels(u[2:5])
    a = jnp.exp(u[5:] * np.log(study.UPPER_J))
    a += jax.lax.stop_gradient(jnp.minimum(a, study.UPPER_J) - a)
    return x, z, a


make_knots = jax.jit(_knots, static_argnames="layout")
knots_jac = jax.jit(jax.jacfwd(_knots), static_argnames="layout")


def unit(d):
    return np.r_[three._unit(d.tone), three._unit(d.toning), np.log(d.transition) / np.log(study.UPPER_J)]


def seeds():
    # Keep the baseline, span the join logarithmically, then explore both
    # around the previous winner in stops and over the full ordered domain.
    draws = qmc.Sobol(DIMENSIONS, scramble=True, seed=full_search.SEED + 6).random_base2(5)
    origin = study.Design("current", model.RESET_J)
    result = [unit(replace(origin, transition=a)) for a in (60., 1., 10., 30., 50., 70., 85., 100.)]
    for row in draws[:16]:
        ev = np.array([-8., -2.5, -6.5, -3.5, -2.]) + (row[:5] - .5) * [4., 2., 3., 1.25, 1.25]
        j = model.neutral(203. * np.exp2(ev))
        result.append(np.r_[three._unit(j[:2]), three._unit(j[2:]), row[5]])
    return np.vstack([*result, *draws[16:24]])


def continuous(curve, u):
    x, z, a = make_knots(u, "toning3")
    return study.Design(curve, float(a[0]), "continuous", tuple(x[1:-2].tolist()), tuple(z[1:-2].tolist()))


def neighbors(d):
    ticks = {max(1., 5. * np.floor(d.transition / 5.)), min(study.UPPER_J, 5. * np.ceil(d.transition / 5.))}
    for tone, toning, a in product(three.half_stops(d.tone), three.half_stops(d.toning), sorted(ticks)):
        yield study.Design(d.curve, float(a), "rounded", tuple(tone.tolist()), tuple(toning.tolist()))


def _warp(theta, scene, design):
    return parent.before_tone(theta, scene, protection=study.protection(theta, design))


_warped = jax.jit(_warp, static_argnames="design")


def training_winners(args, experiment, predictor):
    """Yield matched winners and their supported training rows, one grade at a time."""
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    baseline = experiment.BASELINE
    for name, mode in args.target:
        grade = args.grades / (name + ".exr")
        data = chart_fit.training_inputs(source, xyz.read_image(grade, source.size), weights, mode)
        scene, target, mass = data
        _, coords = predictor.render(baseline.reset, scene, mode=mode, design=baseline)
        reset = optimizer.replay_loss(np.asarray(coords) - target, mass)
        results, _ = trials.read_trials(args.trials, experiment.INITIAL, grade, source, profile, mode,
                                        starts=experiment.STARTS, fit=experiment.FULL_FIT)
        for d, records in results.items():
            theta, start, loss = trials.training_winner(d, records, data, mode, reset, model=predictor)
            initial = d.origin if start is None else np.asarray(records[start]["best_unit"])
            yield name, mode, d, start, loss, initial, theta, data


def prepare(args, *, experiment=study, references=None, predictor=study):
    """Select by training loss and optionally cache Linear and Warp outputs by curve."""
    training = {}
    if references is None:
        references = [d for batch in experiment.INITIAL for d in batch if d.free]
    cached = {d.curve: [] for d in references}
    for name, mode, d, start, loss, initial, theta, data in training_winners(args, experiment, predictor):
        row = training.setdefault(d.key, {"design": d.fields(), "grades": {}})
        row["grades"][name] = {"loss": loss, "start": start}
        if d in references:
            scene, target, mass = data
            cached[d.curve].append((mode, initial, _warped(theta, scene, d), target, mass, loss))
    for curve, rows in cached.items():
        modes, units, warped, target, weights, scales = zip(*rows, strict=True)
        folder = args.output_dir / curve
        folder.mkdir(exist_ok=True)
        np.savez(folder / "samples.npz", modes=modes, units=units, warped=np.stack(warped),
                 target=np.stack(target), weights=np.stack(weights), scales=scales)
    return training


def placement_rows(rows, z):
    """Interpolate the reference tint onto the starting Toning locations."""
    baseline = study.BASELINE.landmarks
    expanded = []
    for mode, initial, data, scale in rows:
        start = initial.copy()
        for indices in baseline.colors.T:
            start[indices] = np.interp(z[1:], baseline.knots[1], np.r_[.5, initial[indices]])
        expanded.append((mode, start, data, scale, baseline))
    return expanded


def problem(rows, u):
    # The input nits stay independent per grade, even though their destinations move.
    expanded = placement_rows(rows, np.asarray(make_knots(u, "toning3")[1]))
    return placement.joint_solver(expanded, "toning3", DIMENSIONS, make_knots, knots_jac,
                                  shared_transition=True)


def _record(d, result):
    return {"design": d.fields(), "ratio": float(result.fun), "grades": result.ratios,
            "iterations": int(result.nit), "stop": str(result.message), "point": result.x.tolist()}


def fit(rows, curve, index, *, steps=PLACEMENT_STEPS):
    u = seeds()[index]
    solve, settings = problem(rows, u)
    result = solve(np.r_[u, settings], steps)
    return dict(_record(continuous(curve, result.x[:DIMENSIONS]), result), seed=index)


def polish(rows, best, candidates, *, steps=POLISH_STEPS):
    if not candidates:
        return []
    point = best["point"]
    solve, _ = problem(rows, np.asarray(point[:DIMENSIONS]))
    return [_record(d, solve(np.r_[unit(d), point[DIMENSIONS:]], steps, fixed=True)) for d in candidates]


def best(records):
    return min(records, key=lambda r: (r["ratio"], max(r["grades"])))


def _brief(record):
    return {k: v for k, v in record.items() if k != "point"}


def _require_complete(records, expected):
    found = {study.Design.read(r["design"]) for r in records}
    if len(found) != len(records) or found != set(expected):
        raise ValueError("Missing or repeated rounded placement")


def sweep_candidates(rounded):
    d = study.Design.read(rounded["design"])
    return [replace(d, transition=float(j)) for j in SWEEP]


def select(training, exact, rounded, sweeps):
    studies, batches = {}, []
    for curve in study.CURVES:
        seeds_for_curve, snapped, profile = ([r for r in group if r["design"]["curve"] == curve]
                                             for group in (exact, rounded, sweeps))
        if sorted(r["seed"] for r in seeds_for_curve) != list(range(SEEDS)):
            raise ValueError(f"Missing or repeated placement seed for {curve}")
        fine = study.Design.read(best(seeds_for_curve)["design"])
        _require_complete(snapped, neighbors(fine))
        half = study.Design.read(best(snapped)["design"])
        _require_complete(profile, sweep_candidates(best(snapped)))
        # Minimize worst training regression among simple transitions at
        # exactly the same five rounded locations.
        simple = [r for r in profile if r["design"]["transition"] == 1. or r["design"]["transition"] % 5. == 0.]
        robust = study.Design.read(min(simple, key=lambda r: (max(r["grades"]), r["ratio"]))["design"])
        choices = (fine, replace(fine, transition=None), half, replace(half, transition=None),
                   replace(half, transition=model.RESET_J), robust)
        mapping = {}
        for d in choices:
            if d.tone == study.TONE and d.toning == study.TONING:
                d = replace(d, grid="baseline")
            key = (d.tone, d.toning, d.transition)
            if key not in mapping:
                mapping[key] = d
                batches.append([d.fields()] if (d,) not in study.INITIAL else [])
            else:
                batches.append([])
        studies[curve] = {
            "continuous": list(map(_brief, seeds_for_curve)), "neighbors": list(map(_brief, snapped)),
            "sweep": list(map(_brief, profile)),
            "choices": [mapping[(d.tone, d.toning, d.transition)].key for d in choices],
        }
    return {"training": training, "studies": studies, "batches": batches}


def batches(selection):
    return [[study.Design.read(fields) for fields in group] for group in selection["batches"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_args = sub.add_parser("prepare")
    trials.add_common(prepare_args)
    prepare_args.add_argument("--trials", type=Path, required=True)
    for command in ("seed", "round", "sweep", "select"):
        p = sub.add_parser(command)
        for key in ("cache", "output-dir"):
            p.add_argument("--" + key, type=Path, required=True)
        if command != "select":
            p.add_argument("--curve", choices=study.CURVES, required=True)
            p.add_argument("--index", type=int, required=True)
            p.add_argument("--count", type=int, required=True)
        for field in ("seed", "round", "sweep"):
            if command == field:
                break
            p.add_argument("--" + field, type=Path, action="append", required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        result = prepare(args)
    else:
        def read(field):
            return [item for path in getattr(args, field) for item in json.loads(path.read_text())]

        if args.command == "select":
            result = select(json.loads((args.cache / "selection.json").read_text()),
                            read("seed"), read("round"), read("sweep"))
        else:
            total = len(study.CURVES) * args.count
            slots = cpu.partitions(total, total, cpus_per_worker=1)
            slot = study.CURVES.index(args.curve) * args.count + args.index
            cli._pin(slots[slot % len(slots)])
            rows = three._rows(args.cache / args.curve)
            shard = slice(args.index, None, args.count)
            if args.command == "seed":
                result = [fit(rows, args.curve, index) for index in range(SEEDS)[shard]]
            elif args.command == "round":
                winner = best(read("seed"))
                candidates = list(neighbors(study.Design.read(winner["design"])))
                result = polish(rows, winner, candidates[shard])
            else:
                winner = best(read("round"))
                result = polish(rows, winner, sweep_candidates(winner)[shard])
    (args.output_dir / "selection.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
