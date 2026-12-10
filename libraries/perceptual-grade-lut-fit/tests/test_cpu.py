from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import cpu


class WorkerPlacementTests(unittest.TestCase):
    def test_even_numa_and_smt_placement_on_the_254_cpu_shape(self):
        nodes = [[[core, core + 128] for core in range(node * 8, node * 8 + 8) if core != 123]
                 for node in range(16)]
        allowed = {i for node in nodes for core in node for i in core}
        for workers in (16, 32, 64, 127, 128):
            parts = cpu._assign(nodes, len(allowed), workers)
            widths = list(map(len, parts))
            self.assertEqual(len(parts), workers)
            self.assertEqual(set().union(*parts), allowed)
            self.assertEqual(sum(widths), len(allowed))
            self.assertLessEqual(max(widths) - min(widths), 1)
            # Sixteen strictly balanced workers share 254 CPUs as 14x16
            # and 2x15. Only that layout must cross the 14-thread last node.
            crossings = sum(len({(i % 128) // 8 for i in part}) > 1 for part in parts)
            self.assertEqual(crossings, int(workers == 16))
            if workers == 127:
                self.assertTrue(all(high - low == 128 for low, high in parts))

    def test_quota_uses_physical_cores_spread_over_nodes(self):
        nodes = [[[0, 4], [1, 5]], [[2, 6], [3, 7]]]
        parts = cpu._assign(nodes, 3, 3)
        selected = {part[0] for part in parts}
        self.assertEqual(selected, {0, 1, 2})
        self.assertEqual(cpu._assign(nodes, 8, 1), [[0, 4, 1, 5, 2, 6, 3, 7]])

    def test_cgroup_limits_and_memory_headroom(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            child = parent / "child"
            child.mkdir()
            (child / "cpu.max").write_text("max 100000")
            (parent / "cpu.max").write_text("250000 100000")
            (child / "memory.max").write_text(str(2**32))
            (child / "memory.current").write_text(str(2**30))
            (parent / "memory.high").write_text(str(2**32))
            (parent / "memory.current").write_text(str(3 * 2**30))
            self.assertEqual(cpu._cpu_budget(20, [child, parent]), 2)
            self.assertLessEqual(cpu._available_memory([child, parent]), 2**30)
        nodes = [[[i] for i in range(16)]]
        with (patch.object(cpu, "_topology", return_value=nodes),
              patch.object(cpu.os, "sched_getaffinity", return_value=set(range(16))),
              patch.object(cpu, "_cgroup_dirs", return_value=[]),
              patch.object(cpu, "_available_memory", return_value=4 * 2**30)):
            # 90% of 4 GiB gives two complete 1.25 GiB worker budgets.
            self.assertEqual(len(cpu.partitions(16, None, cpus_per_worker=1)), 2)
            self.assertEqual(len(cpu.partitions(16, 10, cpus_per_worker=1)), 10)
            self.assertEqual(len(cpu.partitions(5, 10, cpus_per_worker=1)), 5)
            self.assertEqual(len(cpu.partitions(16, None, cpus_per_worker=2, max_workers=4)), 4)
