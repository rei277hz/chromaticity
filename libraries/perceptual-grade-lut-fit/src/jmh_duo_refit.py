"""Run matching nine-grade fits of automatic shadow tangents."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, required=True)
    lanes = cpu.partitions(36, 36, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[early.parse_known_args()[0].lane % len(lanes)])

from . import alt_order_run as run, jmh_duo_model as model, jmh_trial


def selected(mode, screen=None):
    if mode == "short":
        return list(model.IDS)
    keys = screen["next"]
    if len(keys) != len(set(keys)) or len(keys) > 2 or set(keys) - set(model.IDS):
        raise ValueError("Invalid two-control shortlist")
    return keys


def fit(args):
    args.steps = jmh_trial.SHORT if args.budget == "short" else jmh_trial.FULL
    ids = run.read(args.selection)[args.slot::args.stride]
    return [jmh_trial.fit_design(args, model.design(key)) for key in ids]


if __name__ == "__main__":
    import jax
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "profile", "grade", "selection"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("slot", "lane", "stride"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--budget", choices=("short", "full"), required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    args = parser.parse_args()
    run.save(args.output_dir, fit(args))
