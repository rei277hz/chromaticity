"""Retain every independent local Color gate for the persistent graph builder."""
from functools import partial
from color_tools.template_build.persistent import _PersistentGraph
from . import test_color_stages as stages
import unittest


class PersistentColorStageTests(stages.ColorStageTests):
    @classmethod
    def setUpClass(cls):
        cls.original_graph, cls.original_prepare = stages.color_local.Graph, stages.prepare
        stages.color_local.Graph = _PersistentGraph
        stages.prepare = partial(stages.prepare, full_fields=True)
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        try:
            super().tearDownClass()
        finally:
            stages.color_local.Graph, stages.prepare = cls.original_graph, cls.original_prepare


def load_tests(loader, tests, pattern):
    return stages.filter_test_suite(tests)


if __name__ == '__main__':
    unittest.main()
