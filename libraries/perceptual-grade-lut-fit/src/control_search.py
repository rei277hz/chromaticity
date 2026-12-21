"""Optimize a batch of matched designs for one EXR target."""
import argparse
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax.numpy as jnp
import numpy as np

from . import chart_fit, chart_weights, cli, control_compact, control_density, control_model
from . import control_warp_tone, cpu, full_search, xyz


STUDIES = {"control": control_model, "compact": control_compact, "density": control_density,
           "warp-tone": control_warp_tone}


def names(model, design):
    return design.names() if model is control_warp_tone else model.NAMES


def batches(model):
    if model in (control_density, control_warp_tone):
        return model.BATCHES
    return {part: tuple(d for d in model.DESIGNS if d.lightness == part) for part in model.LIGHTNESS}


def initial(model, design, mode, point):
    if model in (control_density, control_warp_tone):
        return model.start(design, mode, point)
    return np.where(design.mask(mode), point, model.RESET_UNIT)


def fixed_correct(model, design, settings, active):
    if model is control_density:
        return design.fixed_correct(settings, active)
    return np.array_equal(settings[~active], model.RESET[~active])


def jobs(mode, lightness, model=control_model, *, groups=None):
    points = model.initial_points(mode)
    designs = (groups if groups is not None else batches(model))[lightness]
    return [(design, i, initial(model, design, mode, point))
            for i, point in enumerate(points) for design in designs]


def prepare_worker(training, mode, tasks, *, model=control_model, max_iterations=None, second=False):
    scene, target, weights = map(jnp.asarray, training)
    first, _, point = tasks[0]
    before = perf_counter()
    static = {"second": True} if second else {}
    compiled = model.gradient.lower(point, scene, target, weights, first.mask(mode),
                                    mode=mode, **first.options(), **static).compile()
    seconds = perf_counter() - before

    def fit(index):
        start = perf_counter()
        design, number, initial = tasks[index]
        active = design.mask(mode)
        mask = jnp.asarray(active)
        options = design.options()
        decode = partial(model.decode, active=mask)
        solver = {"decode_warp": design.warp_values} if model is control_density else {}
        if model is control_warp_tone:
            if options.pop("geometry") != first.geometry:
                raise ValueError("Each compiled batch must share its Warp geometry")
            decode = partial(decode, geometry=design.geometry)
            solver = {"decode_warp": design.warp_values, "certify": design.certified}
        record = full_search.solve(
            lambda z, pixels, values: compiled(z, pixels, values, weights, mask, **options),
            initial, scene, target, max_iterations=max_iterations,
            decode=decode, include_unit=True, **solver,
        )
        if not fixed_correct(model, design, np.asarray(record["settings"]), active):
            raise ValueError("A disabled control moved")
        record.update(design=design.key, start=number, initial_unit=initial.tolist(),
                      seconds=perf_counter() - start)
        print(f"{design.key} start {number} fit {record['jax_loss']:.6g}", flush=True)
        return record

    return fit, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "grade", "profile", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--parents", type=Path)
    parser.add_argument("--lightness", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    model = STUDIES[args.study]
    groups = batches(model)
    if args.parents:
        if model is not control_density:
            parser.error("Only Density has a follow-up round")
        groups = model.followup(json.loads(args.parents.read_text())["parents"])
    if args.lightness not in groups:
        parser.error(f"Unknown lightness model {args.lightness!r} for {args.study}")
    # The actions for a chart can share one worker. Reserve a distinct
    # slice before starting XLA, then split that slice among solver processes.
    slots = cpu.partitions(args.shards, args.shards, cpus_per_worker=1)
    cli._pin(slots[args.shard % len(slots)])
    source = xyz.load_chart(args.chart)
    target = xyz.read_image(args.grade, source.size)
    weights, profile = chart_weights.load_profile(args.profile, source)
    training = chart_fit.training_inputs(source, target, weights, args.mode)
    tasks = jobs(args.mode, args.lightness, model, groups=groups)
    partitions = cpu.partitions(len(tasks), None, cpus_per_worker=2)
    with TemporaryDirectory(prefix="control-search-") as cache:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache
        prepare = partial(prepare_worker, training, args.mode, tasks, model=model,
                          second=args.parents is not None)
        workers, usage = cli.run_full(prepare, len(tasks), partitions)
    records = sorted((r for w in workers for r in w["records"]),
                     key=lambda r: (r["design"], r["start"]))
    report = {
        "target": args.grade.name, "target_sha256": sha256(args.grade.read_bytes()).hexdigest(),
        "chart_sha256": source.digest, "weights_sha256": profile["weights_sha256"],
        "mode": args.mode, "lightness": args.lightness,
        "designs": {d.key: asdict(d) for d, _, _ in tasks},
        "controls": names(model, tasks[0][0]), "seed": full_search.SEED,
        "max_iterations": full_search.MAX_ITERATIONS, "start_count": model.STARTS,
        "cpu_usage": usage, "records": records,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "search.json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
