"""Learn common ordered locations for each layout using training colors only."""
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

from . import cli, control_landmark_select as placement, control_landmarks as model
from . import control_three_anchor as study, control_toning as parent, control_toning_select as previous, cpu, tone


# Each seed gives the two outside locations and an interpolation fraction in
# neutral J_A. The shared layout has one triple. The other two learn five levels.
SEEDS = (
    (model.PAIR, .5), (study.HALF, .5),
    (model.PAIR, .25), (study.HALF, .75),
    (parent.GRID[[1, 3]], .5), (parent.GRID[[3, 5]], .5),
    (model.neutral([.125, 36.54]), .35), (model.neutral([1., 100.]), .6),
)


def _levels(u):
    low = model.LOW[0] + (model.HIGH[0] - model.LOW[0]) * u[0]
    floor = jnp.maximum(model.LOW[1], low + (len(u) - 1) * model.GAP)
    high = floor + (model.HIGH[1] - floor) * u[1]
    inner = [] if len(u) == 2 else [low + model.GAP + (high - low - 2. * model.GAP) * u[2]]
    return jnp.stack([0., low, *inner, high, 100., model.PEAK])


def _unit(levels):
    low, high = levels[0], levels[-1]
    floor = max(model.LOW[1], low + (len(levels) - 1) * model.GAP)
    result = [(low - model.LOW[0]) / (model.HIGH[0] - model.LOW[0]), (high - floor) / (model.HIGH[1] - floor)]
    if len(levels) == 3:
        span = high - low - 2. * model.GAP
        result.append((levels[1] - low - model.GAP) / span if span > 1.e-10 else .5)
    return np.clip(result, 0., 1.)


def _knots(u, layout):
    triple = _levels(u[:3])
    if layout == "shared3":
        return triple, triple
    pair = _levels(u[3:])
    return (triple, pair) if layout == "tone3" else (pair, triple)


make_knots = jax.jit(_knots, static_argnames="layout")
knots_jac = jax.jit(jax.jacfwd(_knots), static_argnames="layout")


def seed_units(layout, index):
    if layout not in model.THREE:
        raise ValueError("Unknown three-anchor layout")
    pair, fraction = SEEDS[index]
    a, b = pair
    triple = _unit([a, a + fraction * (b - a), b])
    return triple if layout == "shared3" else np.r_[triple, _unit(pair)]


def design_at(layout, u, *, rounded=False):
    x, z = (np.asarray(k)[1:-2].tolist() for k in make_knots(u, layout))
    return model.Design(layout=layout, tone_pair=(x[0], x[-1]), toning_pair=(z[0], z[-1]),
                        extra_tone=x[1] if len(x) == 3 else None, extra_toning=z[1] if len(z) == 3 else None,
                        rounded=rounded)


def positions(d):
    if d.extra_tone is None:
        return (d,)
    return d, replace(d, middle_contrast=True)


def half_stops(values, *, nearest=False):
    """Take adjacent half stops or snap directly to the nearest ordered tuple in EV."""
    ev = 2. * np.log2(parent.nits(values) / 203.)
    first, last = np.ceil(2. * np.log2(tone.LOWER[:2] / 203.)), np.floor(2. * np.log2(tone.UPPER[:2] / 203.))
    domain = [np.arange(first[0], last[0] + 1.)]
    if len(values) == 3:
        domain.append(np.arange(first[0] + 1., last[1]))
    domain.append(np.arange(first[1], last[1] + 1.))

    def ordered(options):
        return [s for s in product(*options) if all(a < b for a, b in zip(s, s[1:]))]

    neighbors = [] if nearest else ordered([g[(np.floor(v) <= g) & (g <= np.ceil(v))]
                                           for g, v in zip(domain, ev, strict=True)])
    if not neighbors:
        neighbors = [min(ordered(domain), key=lambda s: np.sum((s - ev)**2))]
    return [model.neutral(203. * np.exp2(np.array(s) / 2.)) for s in neighbors]


def nearby(d):
    x, z = (levels[1:-2] for levels in d.knots)
    triple = x if len(x) == 3 else z
    pair = z if len(z) == 2 else x
    if d.layout == "shared3":
        return [_unit(t) for t in half_stops(triple)]
    return [np.r_[_unit(t), _unit(p)] for t, p in product(half_stops(triple), half_stops(pair))]


def _prepare(args):
    training, rows = placement.training_rows(args, study.INITIAL, starts=study.STARTS, cache=True)
    modes, units, samples, scales = zip(*rows, strict=True)
    warped, target, weights = zip(*samples, strict=True)
    np.savez(args.output_dir / "samples.npz", modes=modes, units=units, warped=np.stack(warped),
             target=np.stack(target), weights=np.stack(weights), scales=scales)
    return training


def _rows(folder):
    with np.load(folder / "samples.npz", allow_pickle=False) as data:
        samples = zip(data["warped"], data["target"], data["weights"], strict=True)
        return [(str(mode), unit, tuple(map(jnp.asarray, sample)), scale)
                for mode, unit, sample, scale in zip(data["modes"], data["units"], samples, data["scales"], strict=True)]


def problem(rows, layout, u):
    # From the two-anchor training winner, interpolate the initial tint onto
    # the proposed grid. Both contrast placements start from identical values.
    expanded = []
    for d in positions(design_at(layout, u)):
        for mode, unit, data, scale in rows:
            start = unit.copy()
            if d.extra_tone is not None:
                start[model.MIDDLE] = d.origin[model.MIDDLE]
            for indices, old in zip(d.colors.T, model.COLOR.T, strict=True):
                start[indices] = np.interp(d.knots[1][1:], parent.GRID[::2], np.r_[.5, unit[old]])
            expanded.append((mode, start, data, scale, d))
    return placement.joint_solver(expanded, layout, len(u), make_knots, knots_jac)


def _describe(result, layout, n, *, rounded=False):
    return {"design": design_at(layout, result.x[:n], rounded=rounded).fields(), "ratio": float(result.fun),
            "iterations": int(result.nit), "stop": str(result.message)}


def fit_seed(rows, layout, seed, *, steps=350):
    u = seed_units(layout, seed)
    solve, settings = problem(rows, layout, u)
    result = solve(np.r_[u, settings], steps)
    return dict(_describe(result, layout, len(u)), seed=seed, point=result.x.tolist())


def polish(rows, layout, best, shard, shards, *, steps=55):
    d = model.Design.read(best["design"])
    candidates = nearby(d)[shard::shards]
    if not candidates:
        return []
    n = len(candidates[0])
    point = best["point"]
    solve, _ = problem(rows, layout, np.asarray(point[:n]))
    return [_describe(solve(np.r_[u, point[n:]], steps, fixed=True), layout, n, rounded=True)
            for u in candidates]


def _best(records):
    return min(records, key=lambda r: r["ratio"])


def select(training, seeds, rounded, count):
    studies, designs = [], []
    for layout in model.THREE:
        exact = [r for r in seeds if r["design"]["layout"] == layout]
        neighbors = [r for r in rounded if r["design"]["layout"] == layout]
        if sorted(r["seed"] for r in exact) != list(range(len(SEEDS))):
            raise ValueError(f"Missing or repeated placement seed for {layout}")
        best = model.Design.read(_best(exact)["design"])
        if len(neighbors) != len(nearby(best)):
            raise ValueError(f"Incomplete rounded search for {layout}")
        designs.extend(positions(best))
        designs.extend(positions(model.Design.read(_best(neighbors)["design"])))
        studies.append({"layout": layout, "continuous": [{k: v for k, v in r.items() if k != "point"} for r in exact],
                        "neighbors": neighbors})
    return {"training": training, "studies": studies,
            "batches": [[d.fields() for d in designs[i::count]] for i in range(count)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    previous.add_common(prepare)
    prepare.add_argument("--trials", type=Path, required=True)
    for command in ("seed", "round", "select"):
        p = commands.add_parser(command)
        for key in ("cache", "output-dir"):
            p.add_argument("--" + key, type=Path, required=True)
        if command != "select":
            p.add_argument("--layout", choices=model.THREE, required=True)
            p.add_argument("--index", type=int, required=True)
        if command != "seed":
            p.add_argument("--seed", type=Path, action="append", required=True)
            p.add_argument("--count", type=int, required=True)
        if command == "select":
            p.add_argument("--rounded", type=Path, action="append", required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        result = _prepare(args)
    elif args.command == "select":
        training = json.loads((args.cache / "selection.json").read_text())
        seeds = [json.loads(p.read_text()) for p in args.seed]
        rounded = [r for p in args.rounded for r in json.loads(p.read_text())]
        result = select(training, seeds, rounded, args.count)
    else:
        count = len(SEEDS) if args.command == "seed" else args.count
        total = count * len(model.THREE)
        slots = cpu.partitions(total, total, cpus_per_worker=1)
        cli._pin(slots[(model.THREE.index(args.layout) * count + args.index) % len(slots)])
        rows = _rows(args.cache)
        if args.command == "seed":
            result = fit_seed(rows, args.layout, args.index)
        else:
            best = _best([json.loads(p.read_text()) for p in args.seed])
            result = polish(rows, args.layout, best, args.index, count)
    (args.output_dir / "selection.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
