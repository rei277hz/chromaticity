"""Refit only the saturation continuations that change the chart response."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output-dir", "chart", "profile", "grade"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    parser.add_argument("--budget", choices=("short", "full"), required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    lanes = cpu.partitions(36, 36, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

    import jax
    from . import alt_order_run as run, jmh_six_model as model, jmh_trial
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    if args.key not in model.TAILS or (args.screen is not None) != (args.budget == "full"):
        raise ValueError("Expected a matched refit of a changed saturation branch")
    args.steps = jmh_trial.SHORT if args.budget == "short" else jmh_trial.FULL
    selected = not args.screen or args.key in run.read(args.screen)["next"]
    run.save(args.output_dir, [jmh_trial.fit_design(args, model.design(args.key))] if selected else [])
