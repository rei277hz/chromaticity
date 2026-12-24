"""Select fixed locations and parents using only the supported training split."""
import argparse
from dataclasses import replace
from itertools import combinations, product
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import lsq_linear

from . import chart_fit, chart_weights, control_toning as model, control_toning_search as search
from . import full, optimizer, xyz


PHASES = ("capacity", "locations", "responses", "finalists", "ablation")
BASE = model.BASELINE
RICH = model.Design(levels=model.DENSE)
OPEN_LIMIT, DISPLAY_LIMIT = 61, 68


def check_fit(record, fit):
    if (any(record.get(k) != v for k, v in fit.items())
            or not 0 <= record["iterations"] <= fit["max_iterations"]):
        raise ValueError(f"Mismatched solver or iteration budget for {record['design']} start {record['start']}")


def read_trials(root, batches, grade, source, profile, mode, *, starts=model.STARTS, fit=None, offset=0):
    result, timing = {}, []
    for i, batch in enumerate(batches, start=offset):
        if batch is None:
            continue  # A display-only design has no corresponding open XYZ trial.
        path = root / f"{grade.stem}-{i}.json"
        data = json.loads(path.read_text())
        for field, expected in search.metadata(grade, source, profile, mode, batch, starts=starts, fit=fit).items():
            if data.get(field) != expected:
                raise ValueError(f"{path} has mismatched {field}")
        timing.append(data["cpu_usage"])
        jobs = {(d.key, k): (d, initial) for d, k, initial in search.tasks(batch, mode, starts=starts)}
        for record in data["records"]:
            key = record["design"]
            pair = (key, record["start"])
            if pair not in jobs:
                raise ValueError(f"Unexpected or repeated trial in {path}")
            design, z = jobs.pop(pair)
            if fit is not None:
                check_fit(record, fit)
            theta = np.asarray(record["settings"])
            active = design.mask(mode)
            unit = np.asarray(record["best_unit"])
            warp = model.PARENT.warp_values(unit)
            if (not np.array_equal(z, record["initial_unit"]) or not np.isfinite(record["jax_loss"])
                    or not np.isfinite(theta).all() or not np.all((unit >= 0.) & (unit <= 1.))
                    or not np.array_equal(theta[~active], design.reset[~active])
                    or not np.array_equal(theta[full.WARP], warp)
                    or not model.PARENT.certified(warp, widths=getattr(design, "sector_widths", 60.))):
                raise ValueError(f"Unmatched or invalid trial in {path} for {pair}")
            result.setdefault(design, []).append(record)
        if jobs:
            raise ValueError(f"Missing trials in {path}")
    for records in result.values():
        records.sort(key=lambda r: r["start"])
    return result, timing


def _samples():
    # Both signs, the J_A=0 plane, nearly neutral and strongly chromatic
    # points. Include the two sides of each actual interpolation knot.
    radii = np.array([.002, .05, .25, 1., 3., 8., 18., 35., 60., 100., 170., 300.])
    heights = np.r_[.002, .05, .5, 1., np.arange(2., 252., 2.), 400.,
                    model.GRID[1:] - .001, model.GRID[1:] + .001]
    j, c, h = np.meshgrid(np.r_[-heights, 0., heights], radii, np.arange(24) * np.pi / 12.,
                          indexing="ij")
    return np.stack((j, c * np.cos(h), c * np.sin(h)), axis=-1).reshape(-1, 3)


SIGNED_GRID = _samples()


def _jacobians(points, theta, *, design):
    def move(p):
        return model.tint(p, theta, design)
    return jax.vmap(jax.jacfwd(move))(points)


_jacobian = jax.jit(_jacobians, static_argnames=("design",))
_tint = jax.jit(model.tint, static_argnames=("design",))
_incoming = jax.jit(model.incoming, static_argnames=("design",))


def screen(theta, design, samples=SIGNED_GRID):
    """Screen actual settings, with no claim of a global inverse proof."""
    # A tone curve or an upstream placement cannot affect isolated Toning.
    isolated = replace(design, shape="current", before_lift=False, omit=(), shared=False)
    j = np.asarray(_jacobian(samples, theta, design=isolated))
    with np.errstate(invalid="ignore"):
        det = np.linalg.det(j)
    valid = np.isfinite(det)
    flipped = valid & (det <= 0.)
    # Sweep the selector across joins with constant chroma fraction. Test
    # continuity separately because the piecewise-linear derivative can jump.
    x = np.unique(np.r_[model.GRID[1:], model.GRID[1:] - 5., model.GRID + 5.])
    levels = x[x > 0.][:, None, None] + np.array([-1.e-7, 1.e-7])
    hue = np.arange(12)[None, :, None] * (np.pi / 6.)
    c = levels**2 * (.5 / model.tone.HK)
    ja = levels / np.sqrt(2.) if isolated.select_m else levels
    knots = np.stack(np.broadcast_arrays(ja, c * np.cos(hue), c * np.sin(hue)), axis=-1)
    mapped = np.asarray(_tint(knots.reshape(-1, 3), theta, design=isolated)).reshape(knots.shape)
    jump = np.max(np.abs(mapped[..., 1, :] - mapped[..., 0, :]))
    return {
        "tested": len(det), "nonfinite": int((~valid).sum()), "nonpositive": int(flipped.sum()),
        "minimum": float(np.min(det[valid])) if valid.any() else None,
        "worst_point": samples[np.argmin(np.where(valid, det, -np.inf))].tolist(),
        "max_join_jump": float(jump) if np.isfinite(jump) else None,
        "passed": bool(valid.all() and not flipped.any() and jump < 1.e-3),
    }


def _linear_basis(z, levels):
    x = model.GRID[[0, *levels]]
    t = np.clip((z[:, None] - x[:-1]) / np.diff(x), 0., 1.)
    return t - np.pad(t[:, 1:], ((0, 0), (0, 1)))


def location_data(theta, scene, weights):
    points = _incoming(theta, scene, design=RICH)
    basis = _linear_basis(np.abs(np.asarray(points[:, 0])), model.DENSE)
    # Project the entire rich curve using its small weighted Gram matrix.
    # A linear spline on any subset is also a spline on the dense grid.
    gram = basis.T @ (basis * (weights / weights.sum())[:, None])
    eig, vectors = np.linalg.eigh(gram)
    root = np.sqrt(np.maximum(0., eig))[:, None] * vectors.T
    return root, root @ theta[model.COLOR]


def locations(training):
    def cost(indices):
        interpolation = _linear_basis(model.GRID[1:], indices)
        total = 0.
        for root, target in training:
            matrix = root @ interpolation
            for values in target.T:
                fit = lsq_linear(matrix, values, bounds=(-100., 100.), method="bvls")
                if not fit.success:
                    raise ValueError("Failed to fit Toning destinations")
                total += 2. * fit.cost
        return total / len(training)

    candidates = {str(n): list(combinations(model.DENSE, n)) for n in (3, 4, 5)}
    candidates["shared"] = [(s, m, 6, 8) for s, m in combinations(range(1, 6), 2)
                            if s < 4 and (s, m) != (2, 4)]
    choices = {}
    for key, options in candidates.items():
        score, indices = min((cost(indices), indices) for indices in options)
        grid = model.GRID[list(indices)]
        choices[key] = {"levels": list(indices), "j": grid.tolist(), "nits": model.nits(grid).tolist(),
                        "mse_ab": score, "examined": len(options)}
    return choices


def layouts(choices):
    grids = [model.BASE_LEVELS, *(tuple(v["levels"]) for v in choices.values())]
    designs = [model.Design(levels=g, family=f) for g in grids for f in ("linear", "cubic")]
    designs.extend(model.Design(levels=grids[-1], family=f, shared=True) for f in ("linear", "cubic"))
    designs.extend(model.Design(family="broad", levels=g) for g in ((2, 4, 8), model.BASE_LEVELS))
    return designs


def practical(d):
    return (not d.capacity and d.mask("xyz").sum() <= OPEN_LIMIT
            and d.mask("aces").sum() <= DISPLAY_LIMIT)


def propose(phase, ranked, choices=None):
    """ranked holds practical, screened designs ordered by normalized training loss."""
    if phase == "locations":
        return layouts(choices), [RICH]
    if phase == "ablation":
        # Refit each shape control and each two-axis color adjustment at reset.
        parent = ranked[0]
        mask = parent.mask("xyz")
        groups = [(i,) for i in (model.FIT, model.HIGH_FIT, *range(model.TANGENTS.start, model.TANGENTS.stop),
                                 model.BASE - 2, model.BASE - 4) if mask[i]]
        groups += [tuple(map(int, pair)) for pair in model.COLOR[:len(parent.levels)]]
        return [replace(parent, omit=g) for g in groups], [parent]
    parents = [next(d for d in ranked if (d.family == "broad") == broad and d.shape == "current")
               for broad in (False, True)]
    if phase == "responses":
        candidates = [replace(d, responsive=c, select_m=m, preserve_m=p)
                      for d in parents for c, m, p in product((False, True), repeat=3)]
    elif phase == "finalists":
        shapes = [d for d in ranked if d.shape != "current" and replace(d, shape="current") == BASE]
        candidates = []
        for d in parents:
            best = next(s for s in shapes if practical(replace(d, shape=s.shape)))
            # Also measure the strongest combination without a count restriction.
            for s in dict.fromkeys([BASE, shapes[0], best]):
                for first in (False, True):
                    candidates.append(replace(d, shape=s.shape, before_lift=first))
        parents += [shapes[0]]
    else:
        raise ValueError(f"Unknown round {phase}")
    return candidates, parents


def propose_batches(phase, count, history, choices=None):
    all_designs = {key: model.Design.read(row["design"]) for key, row in history.items()}
    by_loss = sorted(all_designs, key=lambda k: (history[k]["mean_ratio"], k))
    ranked = [all_designs[k] for k in by_loss if history[k]["screened"] and practical(all_designs[k])]
    proposed, parents = propose(phase, ranked, choices)
    new = [d for d in dict.fromkeys(proposed) if d.key not in history]
    batches = [[d.fields() for d in new[i::count]] for i in range(count)]
    return {"parents": [d.key for d in parents], "batches": batches}


def training_winner(design, records, data, mode, reset, *, model=model):
    scene, target, weights = data
    best = min(records, key=lambda r: r["jax_loss"])
    settings = np.array(best["settings"])
    pixels, coords = model.render(settings, scene, design=design, mode=mode)
    replay = optimizer.replay_loss(np.asarray(coords) - target, weights)
    if not np.isfinite(pixels).all() or not np.isclose(replay, best["jax_loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError(f"Invalid training replay for {design.key}")
    if replay >= reset:
        return design.reset, None, reset
    return settings, best["start"], replay


def batches_from(selection):
    return [[model.Design.read(fields) for fields in b] for b in selection["batches"]]


def select(chart, profile_path, directory, targets, trials, phase, count, previous):
    study = PHASES[PHASES.index(phase) - 1]
    source = xyz.load_chart(chart)
    weights, profile = chart_weights.load_profile(profile_path, source)
    history = {} if previous is None else previous["training"]
    batches = model.INITIAL if previous is None else batches_from(previous)
    training = {}
    dense = []
    for name, mode in targets:
        grade = directory / (name + ".exr")
        data = chart_fit.training_inputs(source, xyz.read_image(grade, source.size), weights, mode)
        scene, target, mass = data
        _, coords = model.render(BASE.reset, scene, mode=mode, design=BASE)
        reset = optimizer.replay_loss(np.asarray(coords) - target, mass)
        groups, _ = read_trials(trials, batches, grade, source, profile, mode)
        for d, records in groups.items():
            settings, start, loss = training_winner(d, records, data, mode, reset)
            entry = training.setdefault(d.key, {"phase": study, "design": d.fields(), "grades": {}})
            entry["grades"][name] = {"loss": loss, "start": start, "screen": screen(settings, d)}
            if d == RICH:
                dense.append(location_data(settings, scene, mass))
    if history.keys() & training.keys():
        raise ValueError("A later round repeated a previous design")
    history.update(training)
    reference = history[BASE.key]["grades"]
    for entry in training.values():
        grades = entry["grades"]
        entry["mean_ratio"] = float(np.mean([g["loss"] / reference[n]["loss"] for n, g in grades.items()]))
        entry["screened"] = all(g["screen"]["passed"] for g in grades.values())
    choices = locations(dense) if phase == "locations" else previous["locations"]
    next_round = propose_batches(phase, count, history, choices)
    rounds = {} if previous is None else previous["rounds"]
    rounds[phase] = next_round["parents"]
    return {"phase": phase, **next_round, "training": history, "locations": choices, "rounds": rounds}


def add_common(parser):
    for arg in ("chart", "profile", "grades", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--target", nargs=2, action="append", required=True, metavar=("NAME", "MODE"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common(parser)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--phase", choices=PHASES[1:], required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    previous = json.loads(args.previous.read_text()) if args.previous else None
    result = select(args.chart, args.profile, args.grades, args.target, args.trials, args.phase,
                    args.count, previous)
    print(args.phase, "training parents", *result["parents"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selection.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
