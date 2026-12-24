"""Share compiled gradients between same-mode grades and keep one start running per CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter, process_time

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_model as model, chart_fit, chart_weights, cli, control_convergence as solver
from . import control_toning_search as search, cpu, optimizer, xyz


def solve(training, jobs, mode, fit, workers):
    """Bind a separate stepper to each solve while sharing read-only data and XLA executables."""
    start, elapsed = process_time(), perf_counter()
    # control_convergence.worker closes over the training blocks. Its per-start
    # state is local to run(), including the curvature estimate and L-BFGS history.
    runs, times = zip(*(solver.worker(rows, jobs, mode, fit["solver"], fit["max_iterations"],
                                      trace=False, model=model) for rows in training), strict=True)
    records = [[] for _ in runs]
    queue = [(grade, i) for i in sorted(range(len(jobs)), key=lambda i: i % (len(jobs) // 2))
             for grade in range(len(runs))]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(grade, pool.submit(runs[grade], i)) for grade, i in queue]
        for grade, future in futures:
            records[grade].append(future.result())
    wall = perf_counter() - elapsed
    seconds = process_time() - start
    evaluations = sum(r["evaluations"] for group in records for r in group)
    usage = {"wall_seconds": wall, "cpu_seconds": seconds, "allocated_vcpus": workers,
             "processes": 1, "threads": workers, "batch_grades": len(training),
             "cpu_capacity_fraction": seconds / (wall * workers),
             "gradient_evaluations_per_second": evaluations / wall, "compilation_seconds": times}
    return [sorted(group, key=lambda r: r["start"]) for group in records], usage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", nargs=2, type=Path, required=True)
    for arg in ("chart", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("shard", "shards", "batch", "count"):
        parser.add_argument("--" + arg, type=int, required=True)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    slots = cpu.partitions(args.shards, args.shards, cpus_per_worker=1)
    slot = slots[args.shard % len(slots)]
    cli._pin(slot)
    # Submit synchronous CPU work directly from each solve. A shared async
    # dispatch queue would serialize the threads behind a single device.
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    starts, fit = ((model.REFINE_STARTS, model.REFINE) if args.stage == "refine"
                   else (model.STARTS, model.FULL_FIT))
    if args.selection:
        designs = [model.Design.read(d) for d in json.loads(args.selection.read_text())["next"]]
    else:
        designs = model.initial(args.stage)
    if len(designs) > args.count or (not args.selection and len(designs) != args.count):
        raise ValueError(f"Wrong {args.stage} capacity for {len(designs)} designs")
    result = {path.stem: None for path, _ in args.input}
    if args.batch < len(designs):
        d = designs[args.batch]
        if args.mode == "aces" or d.order != model.DEFAULT_ORDER or tuple(d.laws) != ("output",):
            source = xyz.load_chart(args.chart)
            rows = []
            for grade, path in args.input:
                weights, profile = chart_weights.load_profile(path, source)
                result[grade.stem] = search.metadata(grade, source, profile, args.mode, [d], starts=starts, fit=fit)
                rows.append(chart_fit.training_inputs(source, xyz.read_image(grade, source.size), weights, args.mode))
            jobs = search.tasks([d], args.mode, starts=starts)
            records, usage = solve(rows, jobs, args.mode, fit, len(slot))
            for data, values, (scene, target, weights) in zip(result.values(), records, rows, strict=True):
                # Keep the selection actions cheap and independent of holdout.
                # The subsequent replay recomputes and checks this comparison.
                _, coords = model.render(d.reset, scene, mode=args.mode, design=d)
                reset = optimizer.replay_loss(np.asarray(coords) - target, weights)
                data.update(records=values, cpu_usage=usage, reset_loss=reset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in result.items():
        (args.output_dir / (name + ".json")).write_text(json.dumps(data, allow_nan=False) + "\n")
    (args.output_dir / "done").write_text("complete\n")


if __name__ == "__main__":
    main()
