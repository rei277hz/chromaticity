"""Matched photo and uniform training, preserving all eligible source colors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_creative_pool as creative, alt_dataset, alt_interleave as model, alt_model as original
from . import alt_order_pool as pool, alt_orders as orders, chart_fit, chart_weights, cli
from . import control_convergence as solver, control_curvature as curvature, control_model
from . import control_toning_search as search, control_toning_select as trials, cpu, full_search, optimizer, xyz


OBJECTIVES = ("photo", "uniform")
REF = orders.REFERENCE
REFINE_STARTS = 16
REFINE_STEPS = 500
SHORT_PARTS = 3


def read(path):
    return json.loads(path.read_text())


def save(root, data, name="result.json"):
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(json.dumps(data, allow_nan=False) + "\n")


def pin(index, count=32):
    slots = cpu.partitions(count, count, cpus_per_worker=1)
    slot = slots[index % len(slots)]
    cli._pin(slot)
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    return len(slot)


def objectives(source, graded, mode, photo):
    keep = alt_dataset.rec709_mask(graded) if mode == "aces" else np.ones(len(graded), bool)
    if np.any(photo[~keep] > 0.):
        raise ValueError("Photo training includes out-of-domain graded pixels")
    return keep, {"photo": photo, "uniform": chart_weights._normalize(keep, source)}


def inputs(source, grade, mode, profile):
    graded = xyz.read_image(grade, source.size)
    photo, meta = chart_weights.load_profile(profile, source)
    keep, weights = objectives(source, graded, mode, photo)
    train = {k: chart_fit.training_inputs(source, graded, w, mode) for k, w in weights.items()}
    return graded, meta, keep, weights, train


def winner(design, mode, data, records):
    scene, target, mass = data
    _, coords = model.render(design.reset, scene, mode=mode, design=design)
    reset = optimizer.replay_loss(np.asarray(coords) - target, mass)
    _, start, loss = trials.training_winner(design, records, data, mode, reset, model=model)
    unit = design.origin if start is None else records[start]["best_unit"]
    return {"loss": loss, "start": start, "unit": np.asarray(unit).tolist(),
            "starts": [{"loss": r["jax_loss"], "iterations": r["iterations"], "start": r["start"],
                        "stop": r["termination"]} for r in records]}


def jobs_for(d, mode, refined):
    if not refined:
        return search.tasks([d], mode, starts=original.STARTS)
    # The 32-start sequence keeps the original local and wide draws at
    # the beginning of each half. Use balanced prefixes for the 16-start fit.
    parent = search.tasks([d], mode, starts=original.REFINE_STARTS)
    half = REFINE_STARTS // 2
    mid = len(parent) // 2
    return [(design, i, z) for i, (design, _, z) in enumerate(parent[:half] + parent[mid:mid + half])]


def solve(d, mode, data, workers, *, refined=False):
    count, limit = (REFINE_STARTS, REFINE_STEPS) if refined else (original.STARTS, original.FULL_FIT["max_iterations"])
    jobs = jobs_for(d, mode, refined)
    runs = {k: solver.worker(rows, jobs, mode, "scaled", limit, trace=False, model=model)[0]
            for k, rows in data.items()}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = {(k, i): executor.submit(run, i)
                 for i in sorted(range(count), key=lambda j: j % (count // 2)) for k, run in runs.items()}
    return {k: winner(d, mode, data[k], [tasks[k, i].result() for i in range(count)]) for k in data}


def prior(args, source, profile, train):
    """Import existing photo fits after checking starts, settings and chart metadata."""
    shortlist = read(args.photo_short)
    candidates = [original.Design.read(f) for f in shortlist["next"]]
    result = {}
    for folder, designs in ((args.reference, [original.BASELINE]), (args.orders, candidates)):
        rows, _ = trials.read_trials(folder, [[d] for d in designs], args.grade, source, profile, args.mode,
                                     starts=original.STARTS, fit=original.FULL_FIT)
        for d, records in rows.items():
            if d == original.BASELINE:
                result[REF] = winner(model.BASELINE, args.mode, train, records)
            else:
                reset = read(folder / f"{args.grade.stem}-{designs.index(d)}.json")["reset_loss"]
                best = min(records, key=lambda r: r["jax_loss"])
                fitted = best["jax_loss"] < reset
                result[d.order] = {
                    "loss": min(reset, best["jax_loss"]), "start": best["start"] if fitted else None,
                    "unit": best["best_unit"] if fitted else d.origin.tolist(),
                    "starts": [{"loss": r["jax_loss"], "iterations": r["iterations"], "start": r["start"],
                                "stop": r["termination"]} for r in records],
                }
    return result


def sample(data):
    ids, mass = curvature.sample(data[2], orders.ROWS)
    return data[0][ids], data[1][ids], mass


def sweep(args, source, meta, training, workers):
    baseline = model.BASELINE
    photo = prior(args, source, meta, training["photo"])
    uniform = solve(baseline, args.mode, {"uniform": training["uniform"]}, workers)["uniform"]
    theta = model.decode(np.array(uniform["unit"]), baseline.mask(args.mode), baseline)
    codes = np.stack(list(map(orders.indices, orders.catalog())))
    scores = np.asarray(orders.sweep(theta, sample(training["uniform"]), codes, args.mode))
    return {"grade": args.grade.stem, "photo": photo, "uniform": {REF: uniform},
            "loss": scores.tolist(), "chart": source.digest, "target": sha256(args.grade.read_bytes()).hexdigest()}


def collect_sweep(results, photo_short):
    by_grade = {r["grade"]: r for r in results}
    names = photo_short["grades"]
    if len(results) != 9 or set(by_grade) != set(names) or len({r["chart"] for r in results}) != 1:
        raise ValueError("Mismatched uniform sweeps")
    ratios = {code: [by_grade[n]["photo"][code]["loss"] / by_grade[n]["photo"][REF]["loss"] for n in names]
              for code in results[0]["photo"]}
    losses = np.asarray([by_grade[n]["loss"] for n in names])
    codes = pool.pool(photo_short, ratios, losses) + creative.pool(ratios, losses)
    for code in codes:
        model.Design(code)
    return {"codes": codes, "grades": names, "previous": ratios, "screened": len(orders.catalog())}


def dynamic(theta, scene, code, mode):
    # Use the same compiled derivative for every split schedule. Only the
    # settings of the current operation are divided between its two passes.
    def branch(token):
        return lambda p: model.advance(token, theta, p)
    functions = tuple(map(branch, model.TOKENS)) + (lambda p: p,)

    def step(points, index):
        return jax.lax.switch(index, functions, points), None

    points, _ = jax.lax.scan(jax.checkpoint(step), control_model.enter(theta, scene), code)
    return original.output(theta, points, mode, original.BASELINE)[1]


def indices(code):
    if len(code) > 10:
        raise ValueError("At most two splits in a creative schedule")
    return np.array([model.TOKENS.index(k) for k in code] + [len(model.TOKENS)] * (10 - len(code)), np.int32)


def split_fit(codes, data, sampled, unit, mode, *, steps=orders.STEPS):
    ref = model.BASELINE
    decode = jax.jit(partial(model.decode, active=ref.mask(mode), design=ref))

    def loss(theta, rows, code):
        scene, target, weights = rows
        error = dynamic(theta, scene, code, mode) - target
        return jnp.average(jnp.sum(error**2, axis=1), weights=weights)
    gradient = jax.jit(jax.value_and_grad(lambda z, code: loss(decode(z), sampled, code)))
    evaluate = jax.jit(lambda theta, code: loss(theta, data, code))
    starts = unit, ref.origin
    diagonals = [np.asarray(curvature.curvature(z, sampled[0], sampled[2], design=ref, mode=mode,
                                               diagonal=True, model=model)) for z in starts]
    values = []
    for key in codes:
        code = indices(key)
        scores = []
        for z, diagonal in zip(starts, diagonals, strict=True):
            stepper = curvature.Stepper("scaled", lambda _: diagonal)
            result = full_search.solve(lambda x, *_: gradient(x, code), z, None, None, max_iterations=steps,
                                       decode=decode, decode_warp=model.PARENT.warp_values,
                                       certify=model.PARENT.certified, stepper=stepper)
            scores.append(float(evaluate(np.array(result["settings"]), code)))
        values.append(scores)
    return values


def short(args, training):
    selection = read(args.selection)
    objective = args.objective
    grade = args.grade.stem
    start = read(args.sweep)[objective][REF]["unit"]
    data = training[objective]
    codes = selection["codes"][512 * args.batch:512 * (args.batch + 1)]
    scores = {}
    if objective == "photo":
        previous = read(args.photo_short)
        table = dict(zip(previous["orders"], previous["loss"][previous["grades"].index(grade)], strict=True))
        scores = {k: table[k] for k in codes if k in table}
    missing = [k for k in codes if k not in scores]
    if missing:
        run = split_fit if args.batch == 2 else orders.fit
        values = run(missing, data, sample(data), np.asarray(start), args.mode)
        scores.update(zip(missing, np.min(values, axis=1).tolist(), strict=True))
    return {"grade": grade, "objective": objective, "loss": scores}


def collect_short(results, selection):
    codes = selection["codes"]
    rows = {(k, g): {} for k in OBJECTIVES for g in selection["grades"]}
    for result in results:
        row = rows[result["objective"], result["grade"]]
        if set(result["loss"]).intersection(row):
            raise ValueError("Repeated order in matched short fits")
        row.update(result["loss"])
    if any(set(r) != set(codes) for r in rows.values()):
        raise ValueError("Incomplete matched short fits")
    scores = {k: np.array([[rows[k, g][code] for code in codes] for g in selection["grades"]])
              for k in OBJECTIVES}
    photo, uniform = [scores[k] for k in OBJECTIVES]
    standard = pool.select(codes[:pool.POOL], photo[:, :pool.POOL], uniform[:, :pool.POOL], selection["previous"])
    split = creative.select(codes[pool.POOL:], photo[:, pool.POOL:], uniform[:, pool.POOL:], photo[:, 0], uniform[:, 0])
    return {**selection, "loss": {k: v.tolist() for k, v in scores.items()}, "next": standard + split}


def fit(args, source, training, workers):
    selection = read(args.selection)
    refined = args.phase == "refine"
    code = selection["next"][args.batch]
    d = model.Design(code, tuple(selection["locations"][code]) if refined else None)
    records = {}
    if not refined:
        sweep = read(args.sweep)
        if (sweep["grade"] != args.grade.stem or source.digest != sweep["chart"]
                or sha256(args.grade.read_bytes()).hexdigest() != sweep["target"]):
            raise ValueError("Unmatched grade in order search")
        records.update({k: sweep[k][code] for k in OBJECTIVES if code in sweep[k]})
    records.update(solve(d, args.mode, {k: v for k, v in training.items() if k not in records}, workers,
                         refined=refined))
    return {"grade": args.grade.stem, "mode": args.mode, "design": d.fields(), "winners": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("sweep", "short", "fit", "refine"))
    parser.add_argument("--mode", choices=chart_fit.MODES)
    parser.add_argument("--objective", choices=OBJECTIVES)
    parser.add_argument("--result", type=Path, action="append")
    for arg in ("chart", "grade", "profile", "reference", "orders", "photo-short", "sweep", "selection",
                "previous", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=arg == "output-dir")
    for arg in ("batch", "shard"):
        parser.add_argument("--" + arg, type=int)
    args = parser.parse_args()
    if args.result:
        rows = [read(p) for p in args.result]
        result = (collect_sweep(rows, read(args.photo_short)) if args.phase == "sweep"
                  else collect_short(rows, read(args.selection)))
    else:
        workers = pin(args.shard, 64 if args.phase == "short" else 32)
        source = xyz.load_chart(args.chart)
        _, meta, _, _, training = inputs(source, args.grade, args.mode, args.profile)
        if args.phase == "sweep":
            result = sweep(args, source, meta, training, workers)
        elif args.phase == "short":
            result = short(args, training)
        else:
            result = fit(args, source, training, workers)
    save(args.output_dir, result)
    (args.output_dir / "done").write_text("complete\n")


if __name__ == "__main__":
    main()
