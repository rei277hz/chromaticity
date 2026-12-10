"""Distribute independent, full-lattice fits across CPU-pinned Linux processes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def _cpu_partitions(starts, requested_workers):
    # Keep sibling threads and nearby cores together on a multi-socket worker.
    allowed = os.sched_getaffinity(0)
    cpu_order = []
    node_root = Path("/sys/devices/system/node")
    for node in sorted(node_root.glob("node[0-9]*"), key=lambda path: int(path.name[4:])):
        local_ids = (int(path.name[3:]) for path in node.glob("cpu[0-9]*"))
        cpu_order.extend(sorted(allowed.intersection(local_ids)))
    cpu_order.extend(sorted(allowed.difference(cpu_order)))

    budget = len(cpu_order)
    limit_file = Path("/sys/fs/cgroup/cpu.max")
    if limit_file.exists():
        quota, period = limit_file.read_text().split()
        if quota != "max":
            budget = min(budget, max(1, int(quota) // int(period)))
    default_workers = max(1, min(16, budget // 8))
    workers = min(requested_workers or default_workers, starts, budget)

    partitions = []
    for i in range(workers):
        # Spreading slices over the worker avoids competing for one NUMA node.
        start = i * len(cpu_order) // workers
        width = (i + 1) * budget // workers - i * budget // workers
        partitions.append(cpu_order[start:start + min(width, 16)])
    return partitions


def _pin(cpus):
    os.sched_setaffinity(0, cpus)
    # XLA sizes its CPU pools from affinity at startup. Nested BLAS threads
    # would otherwise compete with those pools during the SciPy solve.
    os.environ.update(
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_X64="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )


def _run(cube, indices, cpus):
    _pin(cpus)
    from .optimizer import run_starts

    result = run_starts(cube, indices)
    result["cpus"] = list(cpus)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, help="Override the parallel process count")
    parser.add_argument("--starts", type=int, default=32, help="Use the first 1–32 deterministic starts")
    args = parser.parse_args()
    if not 1 <= args.starts <= 32:
        parser.error("--starts must be between 1 and 32")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")

    partitions = _cpu_partitions(args.starts, args.workers)
    count = len(partitions)
    # The cache is private to a remote action. Each process keeps its compiled
    # functions warm across starts, and final replay may reuse cached binaries.
    with TemporaryDirectory(prefix="grade-lut-fit-jax-") as cache:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache
        if count == 1:
            results = [_run(args.cube, list(range(args.starts)), partitions[0])]
        else:
            # The parent has only imported the standard library. Fork keeps the
            # Buck Python import paths intact and starts before any XLA pools.
            with ProcessPoolExecutor(max_workers=count, mp_context=get_context("fork")) as pool:
                jobs = [
                    pool.submit(_run, args.cube, list(range(i, args.starts, count)), cpus)
                    for i, cpus in enumerate(partitions)
                ]
                results = [job.result() for job in jobs]
        _pin(partitions[0])
        from .optimizer import finish

        finish(args.cube, args.output_dir, results)


if __name__ == "__main__":
    main()
