"""Linux CPU placement for independent JAX fits on multithreaded NUMA hosts."""
from pathlib import Path
import os


_CGROUP_ROOT = Path("/sys/fs/cgroup")
_CPU_ROOT = Path("/sys/devices/system/cpu")
_WORKER_BYTES = 5 * 2**28  # 1.25 GiB per full-fit process.


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _cgroup_dirs():
    # A container's cgroup namespace commonly reports "/" as its own path.
    # A host process can have stricter quotas in ancestors of its leaf cgroup.
    groups = _read(Path("/proc/self/cgroup")).splitlines()
    path = next((line[3:] for line in groups if line.startswith("0::")), "/")
    relative = Path(path.lstrip("/"))
    leaf = _CGROUP_ROOT / relative
    if ".." in relative.parts or not leaf.is_dir():
        leaf = _CGROUP_ROOT
    while True:
        yield leaf
        if leaf == _CGROUP_ROOT:
            return
        leaf = leaf.parent


def _cpu_budget(available, groups):
    budget = available
    for group in groups:
        limit = _read(group / "cpu.max").split()
        if len(limit) == 2 and limit[0].isdigit() and int(limit[1]) > 0:
            budget = min(budget, max(1, int(limit[0]) // int(limit[1])))
    return budget


def _available_memory(groups):
    # Take the tighter of system-wide availability and the remaining cgroup
    # allowance. The leaf's current usage may be shared with sibling jobs.
    values = []
    for line in _read(Path("/proc/meminfo")).splitlines():
        if line.startswith("MemAvailable:"):
            values.append(1024 * int(line.split()[1]))
            break
    for group in groups:
        current = _read(group / "memory.current")
        if not current.isdigit():
            continue
        for name in ("memory.max", "memory.high"):
            limit = _read(group / name)
            if limit.isdigit():
                values.append(max(0, int(limit) - int(current)))
    return min(values) if values else None


def _topology(allowed):
    # thread_siblings_list is identical for siblings even when the affinity
    # mask exposes only one thread of a core. Missing sysfs implies singletons.
    nodes = {}
    for cpu in sorted(allowed):
        path = _CPU_ROOT / f"cpu{cpu}"
        node = next((int(p.name[4:]) for p in path.glob("node[0-9]*")), 0)
        core = _read(path / "topology/thread_siblings_list") or str(cpu)
        nodes.setdefault(node, {}).setdefault(core, []).append(cpu)
    return [list(nodes[node].values()) for node in sorted(nodes)]


def _select_cpus(nodes, budget):
    """Use distinct physical cores across available nodes before adding SMT."""
    if budget == sum(len(core) for node in nodes for core in node):
        return nodes
    selected = [[[] for core in node] for node in nodes]
    count = 0
    for thread in range(max(len(core) for node in nodes for core in node)):
        for core_index in range(max(map(len, nodes))):
            for index, node in enumerate(nodes):
                if len(node) > core_index and len(node[core_index]) > thread:
                    selected[index][core_index].append(node[core_index][thread])
                    count += 1
                    if count == budget:
                        return [[core for core in node if core] for node in selected]


def _assign(nodes, budget, workers):
    """Pack balanced process affinities, favoring whole nodes and SMT cores."""
    nodes = [[core.copy() for core in node] for node in _select_cpus(nodes, budget)]
    sizes = [sum(map(len, node)) for node in nodes]
    result = []
    base, extras = divmod(budget, workers)
    for index in range(workers):
        remaining = base + int(index < extras)
        cpus = []
        while remaining:
            fits = [i for i, size in enumerate(sizes) if size >= remaining]
            if fits:
                # Use divisible chunks first so a shorter NUMA node can take
                # the smaller remainder partitions without crossing sockets.
                node = min(fits, key=lambda i: (sizes[i] % remaining != 0, sizes[i]))
            else:
                node = max(range(len(nodes)), key=sizes.__getitem__)
            count = min(remaining, sizes[node])
            remaining -= count
            sizes[node] -= count
            cores = nodes[node]
            while count:
                core_index = next((i for i, core in enumerate(cores) if len(core) <= count), 0)
                core = cores[core_index]
                take = min(count, len(core))
                cpus.extend(core[:take])
                del core[:take]
                if not core:
                    cores.pop(core_index)
                count -= take
        result.append(cpus)
    return result


def partitions(starts, requested_workers, *, cpus_per_worker, max_workers=None):
    """Return disjoint affinities. An explicit worker count overrides automatic sizing."""
    if (starts < 1 or cpus_per_worker < 1 or
            (max_workers is not None and max_workers < 1) or
            (requested_workers is not None and requested_workers < 1)):
        raise ValueError("Worker planning requires positive counts")
    allowed = os.sched_getaffinity(0)
    groups = list(_cgroup_dirs())
    budget = _cpu_budget(len(allowed), groups)
    workers = requested_workers
    if workers is None:
        workers = (budget + cpus_per_worker - 1) // cpus_per_worker
        if max_workers is not None:
            workers = min(workers, max_workers)
        else:
            available = _available_memory(groups)
            if available is not None:
                # Reserve a tenth for the parent, JIT spikes and concurrent
                # users, then budget 1.25 GiB for each full-fit worker.
                workers = min(workers, max(1, (available * 9 // 10) // _WORKER_BYTES))
    return _assign(_topology(allowed), budget, min(workers, starts, budget))
