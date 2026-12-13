"""Run four matched starts across concurrent Kodak control configurations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .cli import _pin, load_worker_profile
from .contribution_design import configurations, STARTS
from .cpu import partitions


def prepare(cube, weights):
    import jax.numpy as jnp
    import numpy as np

    from . import contribution_model as model
    from . import full, full_search, optimizer, oracle

    scene, targets = optimizer.inputs(cube)
    # Zero-mass rows have exactly zero contribution to the fitting objective.
    supported = weights > 0.
    scene, targets, weights = scene[supported], targets[supported], weights[supported]
    inputs, reference, mass = map(jnp.asarray, (scene, targets, weights))
    sequence = full_search.initial_points()
    from .contribution_design import Configuration
    example = model.policy(Configuration())
    gradient = model.value_gradient.lower(sequence[0], inputs, reference, mass, *example,
                                          full.warp_from_unit(sequence[0])).compile()

    @lru_cache(maxsize=None)
    def starts(config):
        return model.projected_starts(config, sequence)

    def run(config, label):
        before = perf_counter()
        if config.degrees:
            source, initial = starts(config)[label]
            active, fixed, tied, fixed_scale = model.policy(config)
            params = tuple(map(jnp.asarray, (active, fixed, tied, fixed_scale)))

            def decode_warp(z):
                return model.warp_from_unit(z, active, fixed, tied, np)

            def compiled(z, ap1, target):
                return gradient(z, ap1, target, mass, *params, decode_warp(z))

            record = full_search.solve(compiled, initial, inputs, reference,
                                       decode=lambda z: model.native_settings(z, *params), decode_warp=decode_warp)
            record.update(start=label, source_start=source, initial_unit=initial.tolist())
        else:
            record = {"start": None, "source_start": None, "settings": model.REFERENCE.tolist(),
                      "termination": "all controls locked", "iterations": 0, "evaluations": 0,
                      "certificate_rejections": 0, "nonfinite_trials": 0}
        _, ucs = oracle.replay(record["settings"], scene)
        record["reference_loss"] = optimizer.replay_loss(ucs - targets, weights)
        if not np.isfinite(record["reference_loss"]):
            raise ValueError(f"Nonfinite replay for {config.key} / {label}")
        record["seconds"] = perf_counter() - before
        return config.key, record
    return run


def _init(cube, weights, groups, counter, ready):
    global _fit
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    _pin(groups[i])
    if i:
        ready.wait()
    try:
        _fit = prepare(cube, weights)
    finally:
        if i == 0:
            ready.set()


def _run(config, label):
    return _fit(config, label)


def jobs(configs):
    for label in STARTS:
        for config in configs:
            if config.degrees:
                yield config, label
            elif label == STARTS[0]:
                yield config, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    configs = configurations()
    tasks = list(jobs(configs))
    weights, profile = load_worker_profile(None)
    groups = partitions(len(tasks), None, cpus_per_worker=2)
    context = get_context("fork")
    records = {config.key: [] for config in configs}
    before = perf_counter()
    print(f"Fitting {len(configs)} configurations, {len(tasks)} jobs, {len(groups)} workers", flush=True)
    with TemporaryDirectory(prefix="contribution-jax-") as cache:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache
        with ProcessPoolExecutor(len(groups), mp_context=context, initializer=_init,
                                 initargs=(args.cube, weights, groups, context.Value("i", 0),
                                           context.Event())) as pool:
            futures = {pool.submit(_run, config, label): (config.key, label) for config, label in tasks}
            for i, result in enumerate(as_completed(futures), 1):
                try:
                    key, record = result.result()
                except Exception as exc:
                    pool.shutdown(wait=False, cancel_futures=True)
                    key, label = futures[result]
                    raise RuntimeError(f"Fit failed for {key} / {label}") from exc
                records[key].append(record)
                print(f"{i}/{len(tasks)} {key} {record['start']}: {record['reference_loss']:.7g}", flush=True)
    for runs in records.values():
        runs.sort(key=lambda row: STARTS.index(row["start"]) if row["start"] else 0)
    from . import full

    data = {"target_sha256": sha256(args.cube.read_bytes()).hexdigest(), "profile": profile,
            "control_order": list(full.NAMES), "fixed_settings": full.FIXED_SETTINGS,
            "elapsed_seconds": perf_counter() - before, "workers": groups, "records": records}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fits.json").write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
