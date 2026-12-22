"""Trace Warp arithmetic for forward display, forward open and inverse open grading."""
import argparse
from functools import cache, partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax.numpy as jnp

from . import alt_order_run as run, warp_cost as cost, warp_model as model


PATHS = ("display", "open", "inverse")


def designs(family):
    count = len(model.kernels.CHOICES) if family in model.FAMILIES else 1
    return [model.Design(family, i) for i in range(count)]


def profiles(family):
    """Each interpolation changes just one stage. Check both ends against full traces."""
    candidates = designs(family)
    parent = candidates[0]
    theta, scene = jnp.asarray(parent.reset), jnp.ones((1, 3))

    def full(design, path):
        fn = partial(model.grade, design=design, display=path == "display", inverse=path == "inverse")
        return cost.measure(fn, theta, scene)

    @cache
    def stage(token, choice, inverse):
        def apply(t, x):
            return model.advance(token, t, x, None, parent, choice, inverse=inverse)
        record = cost.measure(apply, theta, scene)["stages"]
        if record.keys() != {token}:
            raise ValueError(f"Unexpected scopes in {token} trace {sorted(record)}")
        return record[token]

    base = {path: full(parent, path) for path in PATHS}
    if len(candidates) == 1:
        return {parent.key: base}

    density = "X" if "X" in parent.order else "D"
    records = {}
    for design in candidates:
        e, scale, d = design.choice
        paths = {}
        for path in PATHS:
            inverse = path == "inverse"
            stages = base[path]["stages"].copy()
            stages["E"] = stage("E", (e, scale, 0), inverse)
            stages[density] = stage(density, (0, 1, d), inverse)
            paths[path] = cost.combine(stages)
            if design in (parent, candidates[-1]):
                expected = base[path] if design == parent else full(design, path)
                if paths[path] != expected:
                    raise ValueError(f"Stage costs disagree with full trace for {design.key} {path}")
        records[design.key] = paths
    return records


def collect(results):
    records = {}
    for path in results:
        group = run.read(path)
        if records.keys() & group.keys():
            raise ValueError(f"Duplicate Warp cost records in {path}")
        records.update(group)
    expected = {design.key for family in model.CONTROLS for design in designs(family)}
    if records.keys() != expected or any(set(paths) != set(PATHS) for paths in records.values()):
        raise ValueError("Incomplete Warp arithmetic matrix")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--family", choices=model.CONTROLS)
    mode.add_argument("--result", action="append", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run.pin(args.shard)
    run.save(args.output_dir, profiles(args.family) if args.family else collect(args.result))


if __name__ == "__main__":
    main()
