"""Process management for chart fitting and the Kodak research tools."""
from concurrent.futures import as_completed, ProcessPoolExecutor
from multiprocessing import get_context
import os
from time import perf_counter, process_time


def _pin(cpus):
    # XLA sizes its CPU pools from affinity at startup.
    os.sched_setaffinity(0, cpus)
    os.environ.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")


def load_worker_profile(selection):
    # Load NumPy with single-threaded BLAS before forking the solver workers.
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from .weights import load_profile

    return load_profile(selection)


def _init_full_worker(prepare, partitions, counter, warm_cache):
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
        _fit_one, _compile_seconds = prepare()
    finally:
        if _worker_id == 0:
            warm_cache.set()


def _full_start(index):
    record = _fit_one(index)
    return _worker_id, _compile_seconds, process_time() - _launched_cpu, record


def run_full(prepare, starts, partitions):
    """Share CPU placement and the per-action compilation cache across full fits."""
    context = get_context("fork")
    workers = [{"cpus": group, "records": [], "cpu_seconds": 0.} for group in partitions]
    before = perf_counter()
    with ProcessPoolExecutor(max_workers=len(partitions), mp_context=context,
                             initializer=_init_full_worker,
                             initargs=(prepare, partitions, context.Value("i", 0),
                                       context.Event())) as pool:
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
