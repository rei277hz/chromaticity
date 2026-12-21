"""Training-only placement of common landmarks and selection of local edits."""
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
from scipy.optimize import minimize

from . import chart_fit, chart_weights, cli, control_landmarks as model, control_toning as parent
from . import control_toning_select as previous, cpu, full, optimizer, tone, xyz


PHASES = ("capacity", "anchors", "bends", "ablation")
BASE = model.BASELINE
# During placement cache the grade's incoming Warp. Every ranked comparison
# subsequently refits Linear and Warp as well, with the same three starts.
_before = jax.jit(parent.before_tone)


def _pairs(u):
    unit = u.reshape((-1, 2))
    shadow = model.LOW[0] + (model.HIGH[0] - model.LOW[0]) * unit[:, 0]
    floor = jnp.maximum(model.LOW[1], shadow + model.GAP)
    mid = floor + (model.HIGH[1] - floor) * unit[:, 1]
    return jnp.stack((shadow, mid), axis=-1)


def _unit(pair):
    s, m = pair
    floor = max(model.LOW[1], s + model.GAP)
    return [(s - model.LOW[0]) / (model.HIGH[0] - model.LOW[0]), (m - floor) / (model.HIGH[1] - floor)]


def _layout(pairs, layout):
    original = jnp.asarray(model.PAIR)
    tone_pair = original if layout == "toning" else pairs[0]
    tint_pair = original if layout == "tone" else pairs[-1]
    return jnp.stack((tone_pair, tint_pair))


def _knots(u, layout):
    return jnp.asarray(BASE.knots).at[:, 1:3].set(_layout(_pairs(u), layout))


def half_stop_pairs(pair):
    """Floor and ceiling in stops, restricted to the legal ordered domain."""
    ev = 2. * np.log2(parent.nits(pair) / 203.)
    grid = [np.arange(np.ceil(2. * np.log2(lo / 203.)), np.floor(2. * np.log2(hi / 203.)) + 1.)
            for lo, hi in zip(tone.LOWER[:2], tone.UPPER[:2], strict=True)]
    allowed = [s for s in product(*grid) if model.valid(model.neutral(203. * np.exp2(np.array(s) / 2.)))]
    options = [s for s in allowed if np.all(np.floor(ev) <= s) and np.all(s <= np.ceil(ev))]
    if not options:
        # Both levels can fall between the same adjacent ticks at a bound.
        options = [min(allowed, key=lambda s: np.sum((s - ev)**2))]
    return [tuple(map(float, model.neutral(203. * np.exp2(np.array(s) / 2.)))) for s in options]


def _loss(unit, knots, inputs, mode, design=BASE, *, slope_shape=1.):
    warped, target, weights = inputs
    theta = model.decode(unit, design.mask(mode), design)
    points, slope = parent.map_brightness(warped, lambda x: model.curve(x, theta, design, knots[0]))
    lifted = parent.after_tone(theta, points, slope)
    colored = model.tint(lifted, theta, design, knots[1])
    shadow = knots[2][0] if len(knots) == 3 else theta[model.TRANSITION]
    _, coords = parent.finish(theta, colored, mode, shadow=shadow, shape=slope_shape)
    return jnp.average(jnp.sum((coords - target)**2, axis=-1), weights=weights)


_grade_grad = jax.jit(jax.value_and_grad(_loss, (0, 1)), static_argnames=("mode", "design"))
_knots_jac = jax.jit(jax.jacfwd(_knots), static_argnames="layout")
_make_knots = jax.jit(_knots, static_argnames="layout")


def _downstream(mode, design, *, fit_warp=False):
    active = design.mask(mode)
    active[:9] = False
    if not fit_warp:
        active[full.WARP] = False
    return np.flatnonzero(active)


def joint_solver(rows, layout, n, make_knots, knots_jac, *, shared_transition=False, grade_grad=_grade_grad,
                 fit_warp=False):
    """Share nominal locations. Give every grade and contrast position its own settings."""
    indices = [_downstream(mode, design, fit_warp=fit_warp) for mode, _, _, _, design in rows]
    if shared_transition:
        indices = [idx[idx != model.TRANSITION] for idx in indices]
    offsets = np.cumsum([0, *map(len, indices)])
    settings = np.concatenate([unit[idx] for (_, unit, *_), idx in zip(rows, indices, strict=True)])

    def objective(point, *, ratios=False):
        u = point[:n]
        knots = make_knots(u, layout)
        values, derivatives = [], []
        for i, (mode, unit, data, scale, design) in enumerate(rows):
            z = unit.copy()
            z[indices[i]] = point[n + offsets[i]:n + offsets[i + 1]]
            value, (dz, dk) = grade_grad(z, knots, data, mode, design)
            values.append(value)
            derivatives.append((dz, dk, scale))
        if ratios:
            return [float(v) / scale for v, (_, _, scale) in zip(values, derivatives, strict=True)]
        gk = [np.zeros(len(k)) for k in knots]
        grad = np.zeros_like(point)
        score = 0.
        for i, (dz, dk, scale) in enumerate(derivatives):
            score += float(values[i]) / scale
            for acc, part in zip(gk, dk, strict=True):
                acc += np.asarray(part) / scale
            grad[n + offsets[i]:n + offsets[i + 1]] = np.asarray(dz)[indices[i]] / scale
        for acc, jac in zip(gk, knots_jac(u, layout), strict=True):
            grad[:n] += acc @ np.asarray(jac)
        if not np.isfinite(score) or not np.isfinite(grad).all():
            raise FloatingPointError("Invalid common landmark objective")
        return score / len(rows), grad / len(rows)

    def solve(initial, limit, *, fixed=False, scale=None):
        def scaled(point):
            value, grad = objective(np.clip(point / scale, 0., 1.))
            return value, grad / scale

        upper = np.ones_like(initial) if scale is None else scale
        bounds = [(v, v) if fixed and i < n else (0., upper[i]) for i, v in enumerate(initial * upper)]
        result = minimize(objective if scale is None else scaled, initial * upper, jac=True,
                          method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": limit, "maxcor": 25, "ftol": 1.e-11, "gtol": 1.e-7})
        if scale is not None:
            result.x = np.clip(result.x / scale, 0., 1.)
            result.jac *= scale
        if shared_transition or fit_warp:
            result.ratios = objective(result.x, ratios=True)
        return result

    return solve, settings


def learn(rows, layout, *, steps=350, polish=55):
    """Jointly optimize common locations and per-grade settings below Warp."""
    if layout not in model.LAYOUTS:
        raise ValueError("Unknown landmark arrangement")
    count = 2 if layout == "independent" else 1
    n = count * 2
    solve, settings = joint_solver([(*row, BASE) for row in rows], layout, n, _make_knots, _knots_jac)

    def design(result, rounded=False):
        x, z = np.asarray(_make_knots(result.x[:n], layout))[:, 1:3].tolist()
        return model.Design(layout=layout, tone_pair=tuple(x), toning_pair=tuple(z), rounded=rounded)

    def describe(result, rounded=False):
        return {"design": design(result, rounded).fields(), "ratio": float(result.fun),
                "iterations": int(result.nit), "stop": str(result.message)}

    # Start near the existing pair and both sides of it. These are seeds
    # for continuous optimization, never additional design candidates.
    trials = [solve(np.r_[_unit(pair) * count, settings], steps) for pair in
              (model.PAIR, parent.GRID[[1, 3]], parent.GRID[[3, 5]])]
    best = min(trials, key=lambda r: r.fun)
    neighbors = [half_stop_pairs(pair) for pair in np.asarray(_pairs(best.x[:n]))]
    rounded = []
    for pairs in product(*neighbors):
        init = np.r_[np.concatenate([_unit(p) for p in pairs]), best.x[n:]]
        rounded.append(solve(init, polish, fixed=True))
    snapped = min(rounded, key=lambda r: r.fun)
    return {"layout": layout, "continuous": [describe(r) for r in trials],
            "neighbors": [describe(r, True) for r in rounded],
            "winners": [design(best).fields(), design(snapped, True).fields()]}


def batches(selection):
    if selection is None:
        return model.INITIAL
    return [[model.Design.read(fields) for fields in batch] for batch in selection["batches"]]


def training_rows(args, groups, *, starts=model.STARTS, cache=False, only_base=False):
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    training = {}
    cached = []
    for name, mode in args.target:
        grade = args.grades / (name + ".exr")
        data = chart_fit.training_inputs(source, xyz.read_image(grade, source.size), weights, mode)
        scene, target, mass = data
        _, coords = model.render(BASE.reset, scene, mode=mode, design=BASE)
        reset = optimizer.replay_loss(np.asarray(coords) - target, mass)
        trials, _ = previous.read_trials(args.trials, groups, grade, source, profile, mode, starts=starts)
        for d, records in trials.items():
            if only_base and d != BASE:
                continue
            theta, start, loss = previous.training_winner(d, records, data, mode, reset, model=model)
            row = training.setdefault(d.key, {"design": d.fields(), "grades": {}})
            row["grades"][name] = {"loss": loss, "start": start}
            if cache and d == BASE:
                unit = d.origin if start is None else np.asarray(records[start]["best_unit"])
                cached.append((mode, unit, (_before(theta, scene), jnp.asarray(target), jnp.asarray(mass)), loss))
    return training, cached


def training(args, selection):
    history = {} if selection is None else selection["training"].copy()
    training, cached = training_rows(args, batches(selection), cache=bool(args.layout), only_base=bool(args.layout))
    if args.layout:
        return learn(cached, args.layout)
    if training.keys() & history.keys():
        raise ValueError("Duplicate landmark refits")
    history.update(training)
    reference = history[BASE.key]["grades"]
    for row in training.values():
        row["ratio"] = float(np.mean([s["loss"] / reference[k]["loss"] for k, s in row["grades"].items()]))
    return history


def propose(phase, history, count, studies):
    ranked = [model.Design.read(row["design"]) for _, row in sorted(
        history.items(), key=lambda item: (item[1]["ratio"], item[0]))]
    if phase == "anchors":
        if [s["layout"] for s in studies] != list(model.LAYOUTS):
            raise ValueError("Missing landmark experiment")
        parents = [BASE]
        candidates = [model.Design.read(winner) for s in studies for winner in s["winners"]]
    elif phase == "bends":
        revised = next(d for d in ranked if d.layout != "original")
        parents = [BASE, revised]
        candidates = [replace(d, intervals=b) for d in parents for b in model.bends()]
        candidates.append(replace(revised, probe=True))
    elif phase == "ablation":
        # Compare the best single and double edit on each layout. A strict
        # subset of edits already has a matched full refit in an earlier round.
        parents = [next(d for d in ranked if len(d.intervals) == size and (d.layout == "original") == old)
                   for old in (True, False) for size in (1, 2)]
        candidates = [replace(d, omit=(i,)) for d in parents for i in (model.FIT, model.SHADOW)]
    else:
        raise ValueError("Unexpected phase")
    fresh = [d for d in dict.fromkeys(candidates) if d.key not in history]
    return {"phase": phase, "parents": [d.key for d in parents], "training": history,
            "batches": [[d.fields() for d in fresh[i::count]] for i in range(count)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    previous.add_common(parser)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--phase", choices=PHASES[1:])
    parser.add_argument("--count", type=int)
    parser.add_argument("--layout", choices=model.LAYOUTS)
    parser.add_argument("--study", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.layout:
        cli._pin(cpu.partitions(len(model.LAYOUTS), len(model.LAYOUTS), cpus_per_worker=1)[model.LAYOUTS.index(args.layout)])
    prior = json.loads(args.previous.read_text()) if args.previous else None
    output = training(args, prior)
    if not args.layout:
        studies = prior["studies"] if prior else [json.loads(p.read_text()) for p in args.study]
        output = propose(args.phase, output, args.count, studies)
        rounds = prior["rounds"] if prior else {}
        rounds[args.phase] = output["parents"]
        output.update(studies=studies, rounds=rounds)
        print("Training parents", *output["parents"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(json.dumps(output, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
