"""Distribute independent, full-lattice fits across CPU-pinned Linux processes."""
import argparse
from concurrent.futures import as_completed, ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from .cpu import partitions as full_partitions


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
    # XLA sizes its CPU pools from affinity at startup.
    os.sched_setaffinity(0, cpus)
    os.environ.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")


def load_worker_profile(selection):
    # Load NumPy with single-threaded BLAS before forking the solver workers.
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from .weights import load_profile

    return load_profile(selection)


def _run(cube, indices, cpus, variant, weights, start_count):
    _pin(cpus)
    from .optimizer import run_starts

    result = run_starts(cube, indices, variant, weights, start_count)
    result["cpus"] = list(cpus)
    return result


def _init_full_worker(cube, variant, weights, partitions, counter, warm_cache, start_count):
    global _fit_one, _worker_id, _compile_seconds, _launched_cpu
    with counter.get_lock():
        _worker_id = counter.value
        counter.value += 1
    _pin(partitions[_worker_id])
    _launched_cpu = process_time()
    # Prime XLA's on-disk cache once before the other workers compile the
    # identical full-lattice program. Keep the forking parent free of XLA.
    if _worker_id != 0:
        warm_cache.wait()
    try:
        from .optimizer import prepare_worker
        _fit_one, _compile_seconds = prepare_worker(cube, variant, weights, start_count)
    finally:
        if _worker_id == 0:
            warm_cache.set()


def _full_start(index):
    record = _fit_one(index)
    return _worker_id, _compile_seconds, process_time() - _launched_cpu, record


def _run_full(cube, variant, starts, partitions, weights):
    context = get_context("fork")
    workers = [{"cpus": group, "records": [], "cpu_seconds": 0.} for group in partitions]
    before = perf_counter()
    with ProcessPoolExecutor(max_workers=len(partitions), mp_context=context,
                             initializer=_init_full_worker,
                             initargs=(cube, variant, weights, partitions,
                                       context.Value("i", 0), context.Event(), starts)) as pool:
        futures = [pool.submit(_full_start, i) for i in range(starts)]
        for job in as_completed(futures):
            worker_id, compile_seconds, cpu_seconds, record = job.result()
            worker = workers[worker_id]
            worker["records"].append(record)
            worker["compile_seconds"] = compile_seconds
            worker["cpu_seconds"] = max(worker["cpu_seconds"], cpu_seconds)
    wall = perf_counter() - before
    cpus = sum(map(len, partitions))
    cpu_seconds = sum(w["cpu_seconds"] for w in workers)
    return workers, {"wall_seconds": wall, "cpu_seconds": cpu_seconds,
                     "allocated_vcpus": cpus, "processes": len(workers),
                     "cpu_capacity_fraction": cpu_seconds / (wall * cpus),
                     "gradient_evaluations_per_second": sum(
                         r["evaluations"] for w in workers for r in w["records"]) / wall}


def add_profile_option(parser):
    parser.add_argument("--profile", metavar="NPZ|uniform",
                        help="Use a weight profile file or 'uniform' (default: packaged photo profile)")


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import ap1_guard, output_fit
    from .optimizer import FULL_FIT_VARIANTS, VARIANTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, help="Override the parallel process count")
    parser.add_argument("--starts", type=int, help="Use a prefix of the variant's deterministic starts")
    parser.add_argument("--variant", choices=VARIANTS, default="linear")
    parser.add_argument("--search-only", action="store_true", help="Save raw starts for a separate replay action")
    add_profile_option(parser)
    args = parser.parse_args()
    limit = 128 if args.variant == "full" else 64
    if args.starts is None:
        args.starts = limit
    if not 1 <= args.starts <= limit:
        parser.error(f"--starts must be between 1 and {limit} for {args.variant}")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")

    if args.search_only and args.variant not in output_fit.MODELS:
        parser.error("--search-only requires an Output comparison variant")
    if args.variant in output_fit.MODELS:
        gamut = output_fit.MODELS[args.variant].gamut
        if gamut:
            ap1_guard._capacity_atlas(gamut)
    full_search = args.variant in FULL_FIT_VARIANTS
    if full_search:
        partitions = full_partitions(args.starts, args.workers, cpus_per_worker=2)
    else:
        partitions = _cpu_partitions(args.starts, args.workers)
    count = len(partitions)
    weights, weight_metadata = load_worker_profile(args.profile)
    # The cache is private to a remote action. Each process keeps its compiled
    # functions warm across starts, and final replay may reuse cached binaries.
    with TemporaryDirectory(prefix="grade-lut-fit-jax-") as cache:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache
        utilization = None
        if full_search:
            results, utilization = _run_full(args.cube, args.variant, args.starts, partitions, weights)
        elif count == 1:
                results = [_run(args.cube, list(range(args.starts)), partitions[0], args.variant,
                                weights, args.starts)]
        else:
            # Fork keeps the Buck Python import paths intact and starts before any XLA pools.
            with ProcessPoolExecutor(max_workers=count, mp_context=get_context("fork")) as pool:
                jobs = [
                    pool.submit(_run, args.cube, list(range(i, args.starts, count)), cpus,
                                args.variant, weights, args.starts)
                    for i, cpus in enumerate(partitions)
                ]
                results = [job.result() for job in jobs]
        if args.search_only:
            from hashlib import sha256
            import json

            args.output_dir.mkdir(parents=True, exist_ok=True)
            raw = {"variant": args.variant, "workers": results, "cpu_usage": utilization,
                   "target_sha256": sha256(args.cube.read_bytes()).hexdigest(), "profile": weight_metadata}
            (args.output_dir / "fits.json").write_text(json.dumps(raw, allow_nan=False) + "\n")
            return
        _pin(partitions[0])
        from .optimizer import finish

        finish(args.cube, args.output_dir, results, args.variant, weights, weight_metadata,
               utilization=utilization)


if __name__ == "__main__":
    main()
