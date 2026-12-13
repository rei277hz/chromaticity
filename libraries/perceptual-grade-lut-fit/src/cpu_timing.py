"""Measure steady-state full-fit throughput on a fixed 16-vCPU NUMA allocation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import resource
from time import perf_counter, process_time, sleep

from .cli import _pin, add_profile_option, load_worker_profile


# Reset, prior winner, two nearby starts, and four broadly sampled starts.
_STARTS = (0, 1, 8, 29, 64, 79, 96, 115)
_ITERATIONS = 20


def _cpu_times():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields and fields[0][3:].isdigit() and fields[0].startswith("cpu"):
            # The two guest fields already contribute to user/nice.
            times = list(map(int, fields[1:9]))
            total = sum(times)
            result[int(fields[0][3:])] = (total, total - times[3] - times[4])
    return result


def _busy(cpus, before, after):
    total = sum(after[c][0] - before[c][0] for c in cpus)
    busy = sum(after[c][1] - before[c][1] for c in cpus)
    return busy / total if total else 0.


def _choose_cpus():
    allowed = os.sched_getaffinity(0)
    limit = Path("/sys/fs/cgroup/cpu.max")
    if limit.exists():
        quota, period = limit.read_text().split()
        if quota != "max" and int(quota) < 16 * int(period):
            raise RuntimeError("CPU timing requires at least 16 vCPUs of quota")
    candidates = {}
    for node in Path("/sys/devices/system/node").glob("node[0-9]*"):
        local_cpus = sorted(allowed.intersection(int(cpu.name[3:]) for cpu in node.glob("cpu[0-9]*")))
        cores = {}
        for cpu in local_cpus:
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            siblings = (topology / "thread_siblings_list").read_text().strip()
            cores.setdefault(siblings, []).append(cpu)
        # Use adjacent groups of physical cores, including both SMT threads.
        # Benchmarking whole sibling pairs also keeps first-touch memory local.
        pairs = [core for core in cores.values() if len(core) == 2]
        if len(pairs) >= 8:
            candidates[int(node.name[4:])] = [cpu for pair in pairs[:8] for cpu in pair]
    if not candidates:
        raise RuntimeError("CPU timing requires eight complete SMT2 core pairs on one NUMA node")
    before = _cpu_times()
    sleep(1.)
    after = _cpu_times()
    fractions = {node: _busy(cpus, before, after) for node, cpus in candidates.items()}
    node = min(candidates, key=lambda n: (fractions[n], n))
    return node, candidates[node], fractions


def _set_barrier(barrier):
    global _ready
    _ready = barrier


def _worker(cube, cpus, indices, weights):
    # Fork each fresh process before initializing LLVM or XLA CPU pools.
    try:
        _pin(cpus)
        os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
        import jax
        import jax.numpy as jnp

        from . import full, full_search, objective, optimizer

        scene, targets = map(jnp.asarray, optimizer.inputs(cube))
        starts = full_search.initial_points()
        started = perf_counter()
        compiled = objective.compile_unit_gradient(starts[0], scene, targets, weights)
        jax.block_until_ready(compiled(starts[0], scene, targets))
        jax.block_until_ready(full.from_unit(starts[0]))
        compile_warm_seconds = perf_counter() - started
        _ready.wait(timeout=1800)
    except BaseException:
        _ready.abort()
        raise

    before = _cpu_times()
    start_cpu = process_time()
    start_wall = perf_counter()
    records = []
    for index in indices:
        result = full_search.solve(compiled, starts[index], scene, targets, max_iterations=_ITERATIONS)
        records.append({"start": index, **{key: result[key] for key in (
            "jax_loss", "evaluations", "iterations", "termination", "certificate_rejections")}})
    end_wall = perf_counter()
    cpu_seconds = process_time() - start_cpu
    return {
        "cpus": cpus, "starts": records, "start_wall": start_wall, "end_wall": end_wall,
        "cpu_seconds": cpu_seconds, "wall_seconds": end_wall - start_wall,
        "pinned_cpus_busy_fraction": _busy(cpus, before, _cpu_times()),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "compile_and_warm_seconds": compile_warm_seconds,
    }


def _measure(cube, cpus, width, weights):
    workers = len(cpus) // width
    ctx = get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_set_barrier,
                             initargs=(ctx.Barrier(workers),)) as pool:
        futures = [
            pool.submit(_worker, cube, cpus[i * width:(i + 1) * width], _STARTS[i::workers], weights)
            for i in range(workers)
        ]
        results = [future.result() for future in futures]
    seconds = max(row.pop("end_wall") for row in results) - min(row.pop("start_wall") for row in results)
    cpu_seconds = sum(row["cpu_seconds"] for row in results)
    evaluations = sum(r["evaluations"] for row in results for r in row["starts"])
    return {
        "workers": workers, "vcpus_per_worker": width, "wall_seconds": seconds,
        "gradient_evaluations": evaluations, "gradient_evaluations_per_second": evaluations / seconds,
        "cpu_seconds": cpu_seconds, "cpu_capacity_fraction": cpu_seconds / (seconds * len(cpus)),
        "sum_worker_peak_rss_kib": sum(row["peak_rss_kib"] for row in results),
        "worker_results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    add_profile_option(parser)
    args = parser.parse_args()
    weights, weight_metadata = load_worker_profile(args.profile)
    node, cpus, fractions = _choose_cpus()
    report = {
        "numa_node": node, "cpus": cpus, "candidate_node_busy_fraction_before": fractions,
        "start_indices": _STARTS, "max_iterations_per_start": _ITERATIONS,
        "lattice": {"size": 33, "order": "red fastest", **weight_metadata},
        "method": "Identical production starts and full 33^3 lattice, independent per-worker warmup, "
                  "then synchronized timed solves. CPU capacity is summed process CPU time divided by "
                  "makespan times 16. Sum of peak RSS includes compilation and shared pages. "
                  "Other jobs can contend for CPUs, memory bandwidth and caches during measurement.",
        "layouts": [],
    }
    for width in (16, 4, 2):
        result = _measure(args.cube, cpus, width, weights)
        report["layouts"].append(result)
        print(f"{result['workers']} workers × {width} vCPUs: "
              f"{result['gradient_evaluations_per_second']:.2f} gradient evaluations/s; "
              f"{result['cpu_capacity_fraction']:.1%} of CPU capacity", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cpu-timing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
