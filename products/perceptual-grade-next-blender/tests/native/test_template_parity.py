"""Production template outputs agree with their build-time graph emitters."""

from dataclasses import replace
from functools import partial
import os
import unittest

import numpy as np

from color_tools.kernel import OutputSettings, Settings, prepare
from color_tools.kernel.boundary import inspect_rgb
from color_tools.kernel.node_templates import (
    instantiate_grade, instantiate_stack, structure_digest,
)
from color_tools.template_build.stage2_graph import build_stage2_group
from color_tools.template_build.stack_graph import build_stack_group
from tools.perceptual_grade.reports import cases
from tools.perceptual_grade.reports.native import NativeFixture

from .template_support import (
    SPACES, complete_prepared, production_fixture_builder, stack_prepared,
)


def samples():
    values = cases.rgba(64)
    probes = ((-.2, 1., 1.), (1., -.2, 1.), (1., 1., -.2),
              (1200., 500., 500.), (500., 1200., 500.), (500., 500., 1200.),
              (-2., -2., -2.), (2048., 2048., 2048.), (1., 0., 0.),
              (.18, .18, .18), (500., 500., 500.))
    values[:len(probes), :3] = probes
    return values


def clipped_samples():
    values = np.tile(np.array((.18, .18, .18, .5), dtype=np.float32), (64, 1))
    values[:5] = ((.18, .18, .18, .1), (-.2, 1., 1., .3), (1., -.2, 1., .5),
                  (1200., 500., 500., .7), (500., 500., 500., 1.))
    return values


SOFT_OUTPUT = OutputSettings(
    cyan_threshold=.25, cyan_limit=1.9, magenta_threshold=.4, magenta_limit=1.6,
    yellow_threshold=.5, yellow_limit=1.3, roll_off=1.45,
)


def in_gamut_samples():
    values = np.tile(np.array((.18, .18, .18, .5), dtype=np.float32), (64, 1))
    values[:4] = ((.08, 1., 1., .25), (1., .08, 1., .5), (1., 1., .08, .75),
                  (.5, .49, .48, .875))
    return values


class TemplateParityTests(unittest.TestCase):
    def assert_affected_only(self, prepared, values, context, instantiate, expected, mask):
        self.assertTrue(np.any(mask), "fixture must include affected pixels")
        self.assertTrue(np.any(~mask), "fixture must include unaffected pixels")
        fixture = NativeFixture(
            prepared, values, context, threads=2,
            builder=production_fixture_builder(instantiate),
        )
        try:
            normal = fixture.render()
            if context == "compositor":
                tree = fixture.comp
            else:
                obj = fixture.scene.objects["Evaluation Plane"]
                tree = obj.active_material.node_tree
            instance = next(node for node in tree.nodes
                            if getattr(node, "node_tree", None) == fixture.built.tree)
            instance.inputs["Affected Only"].default_value = 1.
            affected = fixture.render()
        finally:
            fixture.close()

        np.testing.assert_allclose(normal["rgb"], expected[:, :3], rtol=.05, atol=1e-4)
        np.testing.assert_allclose(affected["rgb"], normal["rgb"] * mask[:, None],
                                   rtol=2e-6, atol=2e-6)
        np.testing.assert_array_equal(normal["alpha"], values[:, 3])
        np.testing.assert_array_equal(affected["alpha"], values[:, 3])
        if context == "compositor":
            np.testing.assert_array_equal(normal["embedded_alpha"], values[:, 3])
            np.testing.assert_array_equal(affected["embedded_alpha"], values[:, 3])

    def assert_parity(self, prepared, context, emitter, instantiate, values):
        results = []
        for builder in (emitter, instantiate):
            fixture = NativeFixture(prepared, values, context, threads=2,
                                    builder=production_fixture_builder(builder))
            try:
                results.append(fixture.render())
            finally:
                fixture.close()
        expected, actual = results
        np.testing.assert_allclose(actual["rgb"], expected["rgb"], rtol=2e-6, atol=2e-6)
        np.testing.assert_array_equal(actual["alpha"], values[:, 3])
        np.testing.assert_array_equal(actual["alpha"], expected["alpha"])
        if context == "compositor":
            np.testing.assert_array_equal(actual["embedded_alpha"], values[:, 3])
        return actual["rgb"]

    def test_grade_production_rgb_and_alpha_match_emitter(self):
        values = samples()
        context = os.environ["PG_TEMPLATE_CONTEXT"]
        for space in SPACES:
            for adjusted in (False, True):
                prepared = complete_prepared(space, adjusted=adjusted)
                with self.subTest(space=space, adjusted=adjusted, context=context):
                    rgb = self.assert_parity(prepared, context, build_stage2_group,
                                             instantiate_grade, values)
                    expected = prepared.forward_rgb(values)[:, :3]
                    np.testing.assert_allclose(rgb, expected, rtol=.05, atol=1e-4)
                    on_face = np.isclose(expected, 0., rtol=0., atol=1e-10) | np.isclose(
                        expected, 1024., rtol=0., atol=1e-10)
                    np.testing.assert_allclose(rgb[on_face], expected[on_face],
                                               rtol=0., atol=.001)
                    self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)))
                    if space == "Linear Rec.709" and not adjusted:
                        probes = clipped_samples()
                        opened, limited, mask = prepared.inspect_rgb(probes)
                        for limit in (True, False):
                            grade = replace(prepared, output=OutputSettings(limit))
                            self.assert_affected_only(grade, probes, context, instantiate_grade,
                                                     limited if limit else opened, mask)
                        probes = in_gamut_samples()
                        grade = replace(prepared, output=SOFT_OUTPUT)
                        opened, limited, mask = grade.inspect_rgb(probes)
                        np.testing.assert_array_equal(opened, probes)
                        np.testing.assert_array_equal(mask, np.arange(len(probes)) < 3)
                        self.assert_affected_only(grade, probes, context, instantiate_grade,
                                                  limited, mask)

    def test_stack_production_rgb_and_alpha_match_emitter(self):
        values = samples()
        receipts = set()
        context = os.environ["PG_TEMPLATE_CONTEXT"]
        for space in SPACES:
            for size in (33, 65):
                prepared = stack_prepared(space, size, scale=0.8)
                with self.subTest(space=space, size=size, context=context):
                    self.assert_parity(prepared, context, build_stack_group,
                                       instantiate_stack, values)
                    if space == "Linear Rec.709" and size == 65:
                        clip_prepared = stack_prepared(space, size, scale=1.4)
                        probes = np.tile(np.array((.18, .18, .18, .5), dtype=np.float32),
                                         (64, 1))
                        probes[:4] = ((.18, .18, .18, .1), (1., 0., 0., .3),
                                      (0., 1., 0., .7), (1024., 1024., 1024., 1.))
                        stacked = clip_prepared.cube.apply(probes[:, :3])
                        stacked_rgba = np.column_stack((stacked, probes[:, 3]))
                        opened, limited, mask = inspect_rgb(stacked_rgba, space)
                        for limit in (True, False):
                            builder = partial(instantiate_stack, output=OutputSettings(limit))
                            self.assert_affected_only(clip_prepared, probes, context, builder,
                                                     limited if limit else opened, mask)
                        probes = in_gamut_samples()
                        stacked = prepared.cube.apply(probes[:, :3])
                        self.assertTrue(np.all((stacked > 0.) & (stacked < 1024.)))
                        inspector = prepare(Settings(space=space, output=SOFT_OUTPUT))
                        _, limited, mask = inspector.inspect_output_rgb(
                            np.column_stack((stacked, probes[:, 3])))
                        np.testing.assert_array_equal(mask, np.arange(len(probes)) < 3)
                        builder = partial(instantiate_stack, output=SOFT_OUTPUT)
                        self.assert_affected_only(prepared, probes, context, builder,
                                                  limited, mask)
                    instance = instantiate_stack(prepared, {
                        "shader": "ShaderNodeTree",
                        "compositor": "CompositorNodeTree",
                    }[context])
                    try:
                        receipts.add(structure_digest(instance.tree))
                    finally:
                        instance.dispose()
        self.assertEqual(len(receipts), 1, context)


def load_tests(_loader, _tests, _pattern):
    return unittest.TestSuite([TemplateParityTests(os.environ["PG_TEMPLATE_TEST_METHOD"])])


if __name__ == "__main__":
    unittest.main()
