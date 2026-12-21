"""Fit one continuous log transition per shape on the eight training splits."""
import argparse
from functools import partial
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from . import cli, control_landmark_select as placement, control_model, control_protection as model
from . import control_protection_select as previous, control_slope as study, control_three_select as three
from . import control_toning_search as search, control_toning_select as trials, cpu, full_search


SEEDS = 64
PLACEMENT_STEPS = 600
LOG_RANGE = np.log(model.UPPER_J)


def seeds():
    """Same reference, nearby starts and wide log-space starts for all shapes."""
    draws = qmc.Sobol(1, scramble=True, seed=full_search.SEED + 7).random_base2(6)[:, 0]
    center = np.log(study.BASELINE.transition) / LOG_RANGE
    local = control_model.local_rows(SEEDS)
    draws[local] = center + (draws[local] - .5) * .8 / LOG_RANGE
    draws[[0, 16, 17]] = center, 0., 1.
    return draws


def knots(u, layout):
    return (np.minimum(np.exp(u * LOG_RANGE), model.UPPER_J),)


def knots_jac(u, layout):
    return (np.diag(knots(u, layout)[0] * LOG_RANGE),)


@partial(jax.jit, static_argnames=("mode", "design", "shape"))
def gradient(unit, join, blocks, mode, design, *, shape):
    # Keep all five anchors constant during differentiation. Sum weighted
    # block gradients so every supported pixel contributes on every step.
    def cost(z, a, rows):
        locations = (*map(jnp.asarray, design.knots), a[0])
        return placement._loss(z, locations, rows, mode, design, slope_shape=shape) * jnp.sum(rows[-1])

    evaluate = jax.value_and_grad(cost, (0, 1))
    values = jax.lax.map(lambda rows: evaluate(unit, join, rows), blocks)
    return jax.tree.map(lambda v: jnp.sum(v, axis=0) / jnp.sum(blocks[-1]), values)


def problem(rows, shape):
    expanded = [(mode, initial, search._blocks(data, min(1024, len(data[0]))), scale, study.BASELINE.landmarks)
                for mode, initial, data, scale in rows]
    return placement.joint_solver(expanded, shape, 1, knots, knots_jac, shared_transition=True,
                                  grade_grad=partial(gradient, shape=study.SHAPES[shape]))


def fit(problem, shape, index, *, steps=PLACEMENT_STEPS):
    solve, settings = problem
    u = seeds()[index]
    result = solve(np.r_[u, settings], steps)
    return {"shape": shape, "seed": index, "initial": float(knots(np.array([u]), shape)[0][0]),
            "transition": float(knots(result.x[:1], shape)[0][0]), "ratio": float(result.fun),
            "grades": result.ratios, "iterations": int(result.nit), "stop": str(result.message)}


def nearest(transition):
    return float(np.clip(5. * np.floor(transition / 5. + .5), 5., model.UPPER_J))


def select(training, records):
    if set(training) != {study.BASELINE.key} or len(records) != len(study.SHAPES) * SEEDS:
        raise ValueError("Incomplete slope reference or seed results")
    reference = training[study.BASELINE.key]
    if reference["design"] != study.BASELINE.fields():
        raise ValueError("Unexpected reference anchors")
    studies, batches = [], []
    starts = knots(seeds(), None)[0]
    for shape in study.SHAPES:
        results = sorted((r for r in records if r["shape"] == shape), key=lambda r: r["seed"])
        if [r["seed"] for r in results] != list(range(SEEDS)):
            raise ValueError(f"Missing or repeated placement seed for {shape}")
        for r in results:
            if (not np.isclose(r["initial"], starts[r["seed"]]) or not 1. <= r["transition"] <= model.UPPER_J
                    or len(r["grades"]) != len(reference["grades"]) or not np.isfinite(r["ratio"])
                    or not np.isclose(r["ratio"], np.mean(r["grades"]), rtol=1.e-10)
                    or not 0 <= r["iterations"] <= PLACEMENT_STEPS):
                raise ValueError(f"Invalid slope placement for {shape}")
        winner = previous.best(results)
        rounded = study.design(shape, nearest(winner["transition"]))
        studies.append({"shape": shape, "seeds": results, "winner": winner["seed"], "rounded": rounded.key})
        batches.append([] if rounded == study.BASELINE else [rounded.fields()])
    return {"training": training, "studies": studies, "batches": batches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    trials.add_common(prepare)
    prepare.add_argument("--trials", type=Path, required=True)
    seed = sub.add_parser("seed")
    seed.add_argument("--shape", choices=study.SHAPES, required=True)
    seed.add_argument("--index", type=int, required=True)
    seed.add_argument("--count", type=int, required=True)
    collect = sub.add_parser("select")
    collect.add_argument("--seed", type=Path, action="append", required=True)
    for p in (seed, collect):
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        result = previous.prepare(args, experiment=study, references=(study.BASELINE,))
    elif args.command == "seed":
        total = len(study.SHAPES) * args.count
        slots = cpu.partitions(total, total, cpus_per_worker=1)
        slot = list(study.SHAPES).index(args.shape) * args.count + args.index
        cli._pin(slots[slot % len(slots)])
        rows = three._rows(args.cache / study.BASELINE.curve)
        joint = problem(rows, args.shape)
        result = [fit(joint, args.shape, i) for i in range(args.index, SEEDS, args.count)]
    else:
        records = [item for path in args.seed for item in json.loads(path.read_text())]
        result = select(json.loads((args.cache / "selection.json").read_text()), records)
    (args.output_dir / "selection.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
