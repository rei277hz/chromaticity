"""Run independent Toe fits without rebuilding the Study 004 fit shards."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "profile", "grade", "selection"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("slot", "lane", "stride"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--budget", choices=("short", "full"), required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    args = parser.parse_args()
    lanes = cpu.partitions(36, 36, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

    import jax
    from . import alt_order_run as run, jmh_black_toe_model as model, jmh_trial
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    args.steps = jmh_trial.SHORT if args.budget == "short" else jmh_trial.FULL
    ids = run.read(args.selection)[args.slot::args.stride]
    run.save(args.output_dir, [jmh_trial.fit_design(args, model.design(key)) for key in ids])
