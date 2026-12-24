"""Search a small batch of Tone and Toning designs on one chart, training pixels only."""
import argparse
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import chart_fit, chart_weights, cli, control_toning as study, cpu, full_search, xyz


def tasks(batch, mode, *, starts=study.STARTS):
    draws = study.prior.initial_points(mode, count=starts)
    return [(design, i, design.start(mode, point))
            for design in batch for i, point in enumerate(draws)]


def metadata(grade, source, profile, mode, batch, *, starts=study.STARTS, fit=None):
    return {
        "target": grade.name, "target_sha256": sha256(grade.read_bytes()).hexdigest(),
        "mode": mode, "chart_sha256": source.digest, "weights_sha256": profile["weights_sha256"],
        "seed": full_search.SEED, **(fit or {"max_iterations": full_search.MAX_ITERATIONS}),
        "start_count": starts, "designs": {d.key: d.fields() for d in batch},
        "controls": {d.key: list(d.names()) for d in batch},
    }


def _blocks(training, size):
    # Accumulate one value and gradient for the entire supported chart. Keeping
    # the intermediate arrays small reduces memory traffic across solver workers.
    pad = -len(training[0]) % size
    result = []
    for x in training:
        tail = np.repeat(x[:1], pad, axis=0) if x.ndim == 2 else np.zeros(pad)
        result.append(jnp.asarray(np.concatenate((x, tail)).reshape((-1, size, *x.shape[1:]))))
    return tuple(result)


def block_gradient(z, inputs, *, design, mode, model=study):
    active = design.mask(mode)

    def cost(point, scene, target, weights):
        theta = model.decode(point, active, design)
        _, coords = model.predict(theta, scene, mode=mode, design=design)
        return jnp.sum(weights * jnp.sum((coords - target)**2, axis=-1))

    value_grad = jax.value_and_grad(cost)
    result = jax.lax.map(lambda rows: value_grad(z, *rows), inputs)
    return tuple(jnp.sum(a, axis=0) / jnp.sum(inputs[-1]) for a in result)


compiled = jax.jit(block_gradient, static_argnames=("design", "mode", "model"))


def worker(training, jobs, mode, max_iterations=None, *, model=study):
    inputs = _blocks(training, min(1024, len(training[0])))

    def run(i):
        design, start, z = jobs[i]
        mask = design.mask(mode)
        before = perf_counter()
        record = full_search.solve(
            lambda point, batch, _: compiled(point, batch, design=design, mode=mode, model=model), z, inputs, None,
            decode=partial(model.decode, active=mask, design=design),
            decode_warp=study.PARENT.warp_values, certify=study.PARENT.certified,
            include_unit=True, max_iterations=max_iterations,
        )
        record.update(design=design.key, start=start, initial_unit=z.tolist(), seconds=perf_counter() - before)
        print(f"{design.key} start {start} fit {record['jax_loss']:.6g}", flush=True)
        return record

    return run, 0.


def standard_search(training, jobs, mode, model):
    partitions = cpu.partitions(len(jobs), None, cpus_per_worker=2)
    with TemporaryDirectory(prefix="tone-search-") as cache:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache
        workers, usage = cli.run_full(partial(worker, training, jobs, mode, model=model),
                                      len(jobs), partitions)
    return sorted((r for w in workers for r in w["records"]), key=lambda r: (r["design"], r["start"])), usage


def main(model=study, *, run_search=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "grade", "profile", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    for arg in ("batch", "shard", "shards"):
        parser.add_argument("--" + arg, type=int, required=True)
    args = parser.parse_args()
    if args.selection:
        proposals = json.loads(args.selection.read_text())["batches"][args.batch]
        batch = [model.Design.read(fields) for fields in proposals]
    else:
        batch = model.INITIAL[args.batch]
    slots = cpu.partitions(args.shards, args.shards, cpus_per_worker=1)
    cli._pin(slots[args.shard % len(slots)])
    source = xyz.load_chart(args.chart)
    weights, profile = chart_weights.load_profile(args.profile, source)
    fit = model.FULL_FIT if run_search is not None else None
    data = metadata(args.grade, source, profile, args.mode, batch, starts=model.STARTS, fit=fit)
    jobs = tasks(batch, args.mode, starts=model.STARTS)
    if jobs:
        target = xyz.read_image(args.grade, source.size)
        training = chart_fit.training_inputs(source, target, weights, args.mode)
        if run_search is None:
            records, usage = standard_search(training, jobs, args.mode, model)
        else:
            records, usage = run_search(training, jobs, args.mode, fit["solver"], fit["max_iterations"], trace=False)
        data.update(records=records, cpu_usage=usage)
    else:
        data.update(records=[], cpu_usage=None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "search.json").write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
