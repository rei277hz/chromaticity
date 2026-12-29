"""Production template outputs agree with their build-time graph emitters."""

import os
import unittest

import numpy as np

from color_tools.kernel import (
    AppearanceSettings, OutputSettings, Settings, ToneSettings, ToningSettings, Warp6Settings,
    pg01_spec, inspect_output_rgb, output_rgb, prepare,
)
from color_tools.kernel.grade_ui import OUTPUT_INPUTS
from color_tools.kernel.node_templates import (
    instantiate_grade, instantiate_stack, structure_digest,
)
from color_tools.template_build.grade_graph import build_grade_group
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
    compression_strength=.8, compression_knee=.45, compression_density=.35,
)
BRIGHT_OUTPUT = OutputSettings(
    compression_strength=1., compression_knee=.5, compression_density=-.6,
)


def in_gamut_samples():
    values = np.tile(np.array((.18, .18, .18, .5), dtype=np.float32), (64, 1))
    values[:4] = ((.08, 1., 1., .25), (1., .08, 1., .5), (1., 1., .08, .75),
                  (.5, .49, .48, .875))
    return values


class TemplateParityTests(unittest.TestCase):
    def assert_affected_only(self, prepared, values, context, instantiate, expected, mask, output):
        self.assertTrue(np.any(mask), "fixture must include affected pixels")
        self.assertTrue(np.any(~mask), "fixture must include unaffected pixels")
        fixture = NativeFixture(
            prepared, values, context, threads=2,
            builder=production_fixture_builder(instantiate),
        )
        try:
            if context == "compositor":
                tree = fixture.comp
            else:
                obj = fixture.scene.objects["Evaluation Plane"]
                tree = obj.active_material.node_tree
            instance = next(node for node in tree.nodes
                            if getattr(node, "node_tree", None) == fixture.built.tree)
            for field, name in OUTPUT_INPUTS.items():
                instance.inputs[name].default_value = float(getattr(output, field))
            normal = fixture.render()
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

    def assert_dynamic_knots(self, context):
        grade = prepare(Settings(
            warp=Warp6Settings(
                radial_hue_offset=(3., -5., 7., 5., -4., 2.),
                radial_density=(12., -11., 9., -15., 17., -8.),
                midpoint_hue=(7., 2., -3., 9., -11., 2.),
                midpoint_density=(.1, .2, -.1, .15, -.2, .3),
                exposure_stops=(.3, -.15, -.25, .1, .2, -.2),
            ),
            tone=ToneSettings(input_ev=(.75, -.7, .5), shadow_contrast=.25, midtone_contrast=.3, white_contrast=.5),
            appearance=AppearanceSettings(shadow_saturation=.6, highlight_saturation=-.3),
            toning=ToningSettings(targets=((1., -.5), (-.3, .9), (-1., -1.), (.5, .25), (.25, -.4))),
        ))
        # Bracket every primary and midpoint, then every Tone and Toning
        # boundary, including both ends of the signed lightness axis.
        offsets = np.array([-.02, 0., .02])
        angles = np.deg2rad((np.arange(0., 360., 30.)[:, None] + offsets).ravel())
        wheel = np.column_stack((np.full_like(angles, 48.), 20.*np.cos(angles), 20.*np.sin(angles)))
        tone = grade.tone.source[1:] * 100.
        heights = np.r_[tone, grade.tone.inverse(pg01_spec.TONING_J)]
        heights = (heights[:, None] + offsets).ravel()
        heights = np.r_[heights, -heights]
        neutral = np.column_stack((heights, np.zeros((len(heights), 2))))
        rgb = grade._decode(np.vstack((wheel, neutral)))
        values = np.column_stack((rgb, np.linspace(0., 1., len(rgb)))).astype(np.float32)
        actual = self.assert_parity(grade, context, build_grade_group, instantiate_grade, values)
        expected = output_rgb(grade.forward_rgb(values), space=grade.space)[:, :3]
        peak = np.max(np.abs(expected), axis=1)
        np.testing.assert_array_less(np.max(np.abs(actual - expected), axis=1),
                                     np.maximum(1.e-6, .001*peak))

    def test_grade_production_rgb_and_alpha_match_emitter(self):
        values = samples()
        context = os.environ["PG_TEMPLATE_CONTEXT"]
        self.assert_dynamic_knots(context)
        for space in SPACES:
            for adjusted in (False, True):
                prepared = complete_prepared(space, adjusted=adjusted)
                with self.subTest(space=space, adjusted=adjusted, context=context):
                    rgb = self.assert_parity(prepared, context, build_grade_group,
                                             instantiate_grade, values)
                    expected = output_rgb(prepared.forward_rgb(values), space=space)[:, :3]
                    np.testing.assert_allclose(rgb, expected, rtol=.05, atol=1e-4)
                    self.assertTrue(np.any(rgb < 0.))
                    if space == "Linear Rec.709" and not adjusted:
                        probes = clipped_samples()
                        for output in (OutputSettings(clip_negative=True), SOFT_OUTPUT, BRIGHT_OUTPUT):
                            _, limited, mask = inspect_output_rgb(prepared.forward_rgb(probes), output, space)
                            self.assert_affected_only(prepared, probes, context, instantiate_grade,
                                                      limited, mask, output)
                        probes = in_gamut_samples()
                        opened, limited, mask = inspect_output_rgb(prepared.forward_rgb(probes), SOFT_OUTPUT, space)
                        np.testing.assert_array_equal(opened, probes)
                        np.testing.assert_array_equal(mask, np.arange(len(probes)) < 3)
                        self.assert_affected_only(prepared, probes, context, instantiate_grade,
                                                  limited, mask, SOFT_OUTPUT)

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
                        probes[:4] = ((.18, .18, .18, .1), (1., -.15, .35, .3),
                                      (.4, 1., -.1, .7), (1024., 1024., 1024., 1.))
                        stacked = clip_prepared.cube.apply(probes[:, :3])
                        stacked_rgba = np.column_stack((stacked, probes[:, 3]))
                        for output in (OutputSettings(clip_negative=True), SOFT_OUTPUT, BRIGHT_OUTPUT):
                            _, limited, mask = inspect_output_rgb(stacked_rgba, output, space)
                            self.assert_affected_only(clip_prepared, probes, context, instantiate_stack,
                                                      limited, mask, output)
                        probes = in_gamut_samples()
                        stacked = prepared.cube.apply(probes[:, :3])
                        self.assertTrue(np.all((stacked > 0.) & (stacked < 1024.)))
                        _, limited, mask = inspect_output_rgb(
                            np.column_stack((stacked, probes[:, 3])), SOFT_OUTPUT, space)
                        np.testing.assert_array_equal(mask, np.arange(len(probes)) < 3)
                        self.assert_affected_only(prepared, probes, context, instantiate_stack,
                                                  limited, mask, SOFT_OUTPUT)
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
