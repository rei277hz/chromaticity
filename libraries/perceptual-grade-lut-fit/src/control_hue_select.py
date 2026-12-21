"""Learn shared Warp input hues using only the supported training colors."""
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

from . import cli, control_curvature as curvature, control_hue as study, control_landmark_select as placement
from . import control_model, control_protection_select as previous, control_toning_search as search
from . import control_toning_select as trials, control_warp_tone as geometry, cpu


PHASES = ("capacity", "learned")
SEEDS = 8
FINALISTS = 3
STEPS = 250
SIZE = len(study.NAMES)


def _interval(i, angles):
    # A legal partial chain always leaves at least 10° of choice, even for
    # Magenta where both the Blue and the Red constraints apply.
    lo, hi = study.CENTERS[i] - study.LIMIT, study.CENTERS[i] + study.LIMIT
    if i:
        lo = jnp.maximum(lo, angles[i - 1] + study.MIN_SPAN)
    if i == SIZE - 1:
        hi = jnp.minimum(hi, angles[0] + 360. - study.MIN_SPAN)
    return lo, hi


def _knots(u, layout=None):
    angles = []
    for i in range(SIZE):
        lo, hi = _interval(i, angles)
        angles.append(lo + (hi - lo) * u[i])
    return (jnp.stack(angles),)


knots = jax.jit(_knots)
knots_jac = jax.jit(jax.jacfwd(_knots))


def unit(angles):
    if not study.valid(angles):
        raise ValueError("Invalid shared input angles")
    out = []
    for i, value in enumerate(angles):
        lo, hi = _interval(i, angles)
        out.append((value - lo) / (hi - lo))
    return np.clip(out, 0., 1.)


def encode_destinations(z, angles):
    """Preserve Red's rotation and encode the next five gaps as shares of the remaining arc."""
    rotations = study.PARENT.warp_values(z)[2:-1:5]
    gaps = np.mod(study.spans(angles) + np.roll(rotations, -1) - rotations, 360.)
    if min(gaps) < geometry._MIN_GAP or abs(gaps.sum() - 360.) > 1.e-8:
        raise ValueError("Uncertified seed destinations")
    excess = gaps - geometry._MIN_GAP
    remaining = np.cumsum(excess[::-1])[::-1]
    result = np.array(z)
    result[study.ROTATIONS[1:]] = np.divide(excess[:-1], remaining[:-1], out=np.zeros(SIZE - 1),
                                            where=remaining[:-1] > 0.)
    return result


def destinations(z, angles):
    # Allocate a positive share to each sector before dividing up the rest.
    # The closing sector receives the remainder, enforcing a single turn.
    fractions = z[study.ROTATIONS[1:]]
    available = 360. - SIZE * geometry._MIN_GAP
    remaining = available * jnp.cumprod(jnp.r_[1., 1. - fractions])
    gaps = geometry._MIN_GAP + fractions * remaining[:-1]
    shifts = angles[0] - angles[1:] + jnp.cumsum(gaps)
    return z.at[study.ROTATIONS[1:]].set(jnp.mod(z[study.ROTATIONS[0]] + shifts / 360., 1.))


def _coordinates(z, angles, opened, mode):
    z = destinations(z, angles)
    theta = study.decode(z, study.BASELINE.mask(mode), study.BASELINE)
    return study.from_opened(theta, opened, angles, mode)[1]


@partial(jax.jit, static_argnames=("mode", "design"))
def gradient(unit, locations, blocks, mode, design):
    def cost(z, knots, rows):
        opened, target, mass = rows
        coords = _coordinates(z, knots[0], opened, mode)
        return jnp.sum(mass * jnp.sum((coords - target)**2, axis=1))

    evaluate = jax.value_and_grad(cost, (0, 1))
    results = jax.lax.map(lambda rows: evaluate(unit, locations, rows), blocks)
    return jax.tree.map(lambda a: jnp.sum(a, axis=0) / jnp.sum(blocks[-1]), results)


@partial(jax.jit, static_argnames="mode")
def _diagonal(z, u, pixels, mass, mode):
    """Initial column scales for L-BFGS-B, including the six shared angles."""
    def one(point, locations, pixel):
        return _coordinates(point, _knots(locations)[0], pixel[None], mode)[0]
    jac = jax.vmap(jax.jacrev(one, (0, 1)), in_axes=(None, None, 0))(z, u, pixels)
    return tuple(jnp.sum(2. * mass[:, None, None] * part**2, axis=(0, 1)) for part in jac)


def fit(rows, d, *, steps=STEPS):
    u = unit(d.angles)
    joint = []
    shared = np.zeros(SIZE)
    diagonals = []
    for mode, initial, data, scale in rows:
        z = encode_destinations(initial, d.angles)
        pixels, _, weights = data
        indices, mass = curvature.sample(weights)
        dz, du = _diagonal(z, u, pixels[indices], mass, mode)
        shared += np.asarray(du) / scale
        active = placement._downstream(mode, d, fit_warp=True)
        diagonals.append(np.asarray(dz)[active] / scale)
        blocks = search._blocks(data, min(1024, len(pixels)))
        joint.append((mode, z, blocks, scale, study.BASELINE))

    solve, settings = placement.joint_solver(joint, None, SIZE, knots, knots_jac, fit_warp=True, grade_grad=gradient)
    scale = np.sqrt(curvature._regularized(np.concatenate([shared, *diagonals]) / len(rows)))
    result = solve(np.r_[u, settings], steps, scale=scale)
    layout = study.Design(tuple(knots(result.x[:SIZE])[0].tolist()))
    return {"seed": d.key, "design": layout.fields(), "ratio": float(np.mean(result.ratios)),
            "grades": result.ratios, "iterations": int(result.nit), "stop": str(result.message)}


def prepare(args):
    training, units, samples = {}, {}, {}
    for name, mode, d, start, loss, z, _, data in previous.training_winners(args, study, study):
        entry = training.setdefault(d.key, {"design": d.fields(), "grades": {}})
        entry["grades"][name] = {"loss": loss, "start": start}
        units.setdefault(d.key, []).append(z)
        samples.setdefault(name, (mode, *data))
    # Keep the input chart and weights once. Only the seed's winning Linear
    # transform is frozen during the joint search, so Warp remains trainable.
    modes, scenes, targets, weights = zip(*samples.values(), strict=True)
    np.savez(args.output_dir / "training.npz", modes=modes, names=list(samples), scene=scenes[0],
             targets=np.stack(targets), weights=weights[0], **units)
    return training


_enter = jax.jit(control_model.enter)


def rows(folder, training, design):
    baseline = training[study.BASELINE.key]["grades"]
    with np.load(folder / "training.npz", allow_pickle=False) as data:
        scene, weights = data["scene"], data["weights"]
        for name, mode, z, target in zip(data["names"], data["modes"], data[design.key], data["targets"], strict=True):
            mode = str(mode)
            theta = study.decode(z, design.mask(mode), design)
            yield mode, z, (np.asarray(_enter(theta, scene)), target, weights), baseline[name]["loss"]


def training_scores(training):
    if set(training) != {d.key for d, in study.INITIAL}:
        raise ValueError("Expected the complete reference layout set")
    base = training[study.BASELINE.key]["grades"]
    if not base or any(v["loss"] <= 0. for v in base.values()):
        raise ValueError("Expected positive reference losses")
    scores = {}
    for d, in study.INITIAL:
        row = training[d.key]
        if row["design"] != d.fields() or row["grades"].keys() != base.keys():
            raise ValueError(f"Mismatched training inputs for {d.key}")
        ratios = [row["grades"][name]["loss"] / base[name]["loss"] for name in sorted(base)]
        if not np.isfinite(ratios).all() or min(ratios) < 0.:
            raise ValueError(f"Invalid training losses for {d.key}")
        scores[d.key] = float(np.mean(ratios))
    return scores


def seeds(training):
    scores = training_scores(training)
    rotations = sorted(study.UNIFORM, key=lambda d: (scores[d.key], d.angles))
    return (study.BASELINE, study.BLUE, study.WARM, *rotations[:SEEDS - 3])


def select(training, records):
    starts = seeds(training)
    by_key = {r["seed"]: r for r in records}
    if len(records) != SEEDS or set(by_key) != {d.key for d in starts}:
        raise ValueError("Missing or repeated hue placement seed")
    count = len(training[study.BASELINE.key]["grades"])
    choices = []
    for r in sorted(records, key=lambda row: (row["ratio"], max(row["grades"]), row["seed"])):
        d = study.Design.read(r["design"])
        if (len(r["grades"]) != count or not np.isfinite(r["grades"]).all() or min(r["grades"]) < 0.
                or not np.isclose(np.mean(r["grades"]), r["ratio"], rtol=1.e-10, atol=1.e-12)
                or not 0 <= r["iterations"] <= STEPS):
            raise ValueError(f"Invalid placement score for {r['seed']}")
        # Ignore roundoff-level duplicates. Keep all six angles at solver precision.
        previous_designs = [study.BLUE, study.WARM, *choices]
        if not d.uniform and not any(np.allclose(d.angles, a.angles, rtol=0., atol=1.e-8) for a in previous_designs):
            choices.append(d)
    batches = [[d.fields()] for d in choices[:FINALISTS]]
    batches.extend([] for _ in range(FINALISTS - len(batches)))
    return {"training": training, "mean_training_ratio": training_scores(training),
            "placements": [by_key[d.key] for d in starts], "batches": batches}


def batches(selection):
    if selection != select(selection["training"], selection["placements"]):
        raise ValueError("Inconsistent hue placement shortlist")
    return [[study.Design.read(fields) for fields in group] for group in selection["batches"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    trials.add_common(p)
    p.add_argument("--trials", type=Path, required=True)
    seed = sub.add_parser("seed")
    seed.add_argument("--index", type=int, required=True)
    collect = sub.add_parser("select")
    collect.add_argument("--seed", type=Path, action="append", required=True)
    for p in (seed, collect):
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        result = prepare(args)
    else:
        training = json.loads((args.cache / "selection.json").read_text())
        if args.command == "seed":
            slots = cpu.partitions(SEEDS, SEEDS, cpus_per_worker=1)
            cli._pin(slots[args.index % len(slots)])
            design = seeds(training)[args.index]
            result = fit(list(rows(args.cache, training, design)), design)
        else:
            result = select(training, [json.loads(path.read_text()) for path in args.seed])
    (args.output_dir / "selection.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
