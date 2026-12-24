"""Training-only placement of five shared landmarks at each fixed shadow transition."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from . import cli, control_landmark_select as placement, control_landmarks as model, control_model
from . import control_protection_select as previous, control_refinement as study, control_three_select as three
from . import control_toning_select as trials, cpu, full_search


SEEDS = 64
PLACEMENT_STEPS = 600


def seeds():
    """Use the same reference, 47 nearby positions and 16 wide seeds at each transition."""
    draws = qmc.Sobol(5, scramble=True, seed=full_search.SEED + 6).random_base2(6)
    base = study.BASELINE
    result = draws.copy()
    for i in np.flatnonzero(control_model.local_rows(SEEDS)):
        if i == 0:
            result[i] = np.r_[three._unit(base.tone), three._unit(base.toning)]
        else:
            ev = np.array([-8., -2.5, -6.5, -3.5, -2.]) + (draws[i] - .5) * [4., 2., 3., 1.25, 1.25]
            levels = model.neutral(203. * np.exp2(ev))
            result[i] = np.r_[three._unit(levels[:2]), three._unit(levels[2:])]
    return result


def _knots(u, transition):
    return three._levels(u[:2]), three._levels(u[2:]), jnp.array([transition])


knots = jax.jit(_knots)
knots_jac = jax.jit(jax.jacfwd(_knots))


def fit(rows, transition, index, *, steps=PLACEMENT_STEPS):
    if transition not in study.TRANSITIONS:
        raise ValueError("Unexpected refinement transition")
    u = seeds()[index]
    expanded = previous.placement_rows(rows, np.asarray(knots(u, transition)[1]))
    # Only the five locations have shared derivatives. The shadow join has
    # neither a per-grade variable nor a coordinate in the optimizer.
    solve, settings = placement.joint_solver(expanded, transition, len(u), knots, knots_jac,
                                             shared_transition=True)
    result = solve(np.r_[u, settings], steps)
    x, z, _ = knots(result.x[:len(u)], transition)
    d = study.Design("current", transition, "continuous", tuple(x[1:-2].tolist()), tuple(z[1:-2].tolist()))
    return dict(previous._brief(previous._record(d, result)), seed=index)


def nearest(d):
    tone, toning = (tuple(three.half_stops(v, nearest=True)[0].tolist()) for v in (d.tone, d.toning))
    original = tone == study.BASELINE.tone and toning == study.BASELINE.toning
    return study.Design("current", d.transition, "baseline" if original else "rounded", tone, toning)


def select(training, results):
    if set(training) != {study.BASELINE.key} or len(results) != SEEDS * len(study.TRANSITIONS):
        raise ValueError("Incomplete reference or placement results")
    studies, batches = [], []
    for j in study.TRANSITIONS:
        records = sorted((r for r in results if r["design"]["transition"] == j), key=lambda r: r["seed"])
        if [r["seed"] for r in records] != list(range(SEEDS)):
            raise ValueError(f"Missing or repeated refinement seed for {j}")
        for record in records:
            d = study.Design.read(record["design"])
            if (d.curve != "current" or d.grid != "continuous" or not np.isfinite(record["ratio"])
                    or not np.isclose(record["ratio"], np.mean(record["grades"]))
                    or len(record["grades"]) != len(training[study.BASELINE.key]["grades"])
                    or not 0 <= record["iterations"] <= PLACEMENT_STEPS):
                raise ValueError(f"Invalid placement for {j}")
        winner = previous.best(records)
        rounded = nearest(study.Design.read(winner["design"]))
        studies.append({"transition": j, "seeds": records, "winner": winner["seed"], "rounded": rounded.key})
        batches.append([] if rounded == study.BASELINE else [rounded.fields()])
    return {"training": training, "studies": studies, "batches": batches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    trials.add_common(prepare)
    prepare.add_argument("--trials", type=Path, required=True)
    seed = sub.add_parser("seed")
    seed.add_argument("--transition", type=float, choices=study.TRANSITIONS, required=True)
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
        total = len(study.TRANSITIONS) * args.count
        slots = cpu.partitions(total, total, cpus_per_worker=1)
        slot = study.TRANSITIONS.index(args.transition) * args.count + args.index
        cli._pin(slots[slot % len(slots)])
        rows = three._rows(args.cache / study.BASELINE.curve)
        result = [fit(rows, args.transition, i) for i in range(args.index, SEEDS, args.count)]
    else:
        records = [item for path in args.seed for item in json.loads(path.read_text())]
        result = select(json.loads((args.cache / "selection.json").read_text()), records)
    (args.output_dir / "selection.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
