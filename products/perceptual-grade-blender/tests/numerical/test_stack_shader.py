"""The verified Stack shader must contain the same equations as the Grade template."""

import re
from types import SimpleNamespace
import unittest

import numpy as np

from color_tools.features.grade.stack.lut_shader import grade_source
from color_tools.template_build.grade_graph import ParameterBindings, ParameterGraph
from color_tools.kernel import AppearanceSettings, Settings, ToneSettings, Warp6Settings, prepare
from color_tools.kernel.grade_parameters import (
    PARAMETER_SHAPE, TONING_ORIGIN_SLOT, TONE_BOUNDS_SLOTS, TONE_SEGMENT_SLOTS, WARP_ANCHOR_SLOTS,
    REGIONAL_SLOT, REGIONAL_CELLS, WARP_EXPOSURE_SLOTS, WARP_SEGMENT_SLOTS, prepare_parameters,
)
from color_tools.template_build.stack_shader_emitter import grade_source as emit_grade_source


class LUTShaderTests(unittest.TestCase):
    def test_float32_midpoint_and_chromatic_zero_j_in_both_directions(self):
        # Evaluate the scalar stage emitter against packed bank data so we can
        # probe J = 0 exactly without an RGB conversion shifting the point.
        class NumericGraph(ParameterGraph):
            def op(self, operation, *values):
                return float(np.float32(super().op(operation, *values)))

            def split(self, value):
                return tuple(map(float, value))

        grade = prepare(Settings(
            tone=ToneSettings(input_ev=(1.25, -.25, 0.)),
            appearance=AppearanceSettings(shadow_saturation=1.),
            warp=Warp6Settings(radial_density=(10., 20., -30., -50., 101., 5.),
                               midpoint_density=(.5, -.75, 1., .5, .25, -1.)),
        ))
        bank = prepare_parameters(grade).pixels[0]
        graph = NumericGraph(SimpleNamespace(bl_idname="ShaderNodeTree"), grade)

        def sample(slot):
            return bank[slot, :3], float(bank[slot, 3])

        def indexed(base, i, *, stride=1):
            return sample(base + stride * int(i))

        graph.parameters = SimpleNamespace(sample=sample, indexed=indexed)
        for hue in (239.999641, 240., 240.000359):
            point = (0., 25. * np.cos(np.radians(hue)), 25. * np.sin(np.radians(hue)))
            original = graph._state(*point)
            moved = graph.warp6(original)
            # At J = 0 the invariant fixes M. Probe the gain off that plane.
            self.assertAlmostEqual(moved.chroma, 25., delta=2.e-5)
            for j in (-40., 40.):
                probe = graph.warp6(graph._state(j, *point[1:]))
                ratio = (probe.chroma / probe.j) / (25. / j)
                self.assertAlmostEqual(ratio, np.sqrt(.5 * 2.01) * 2.**.5, delta=2.e-5)
                self.assertAlmostEqual(probe.j**2 + 50.*probe.chroma, j**2 + 50.*25., delta=.002)
            moved = graph.regional(graph.tone(moved))
            self.assertEqual(moved.j, 0.)
            np.testing.assert_allclose((moved.j, moved.a, moved.b), grade.forward_chart(np.array(point)),
                                       atol=1.e-5, rtol=2.e-6)
            restored = graph.warp6(graph.tone(graph.regional(moved, inverse=True), inverse=True), inverse=True)
            np.testing.assert_allclose((restored.j, restored.a, restored.b), point, atol=2.e-5)

    def test_dynamic_texel_centers_survive_binary16(self):
        class HalfPrecision:
            @staticmethod
            def madd(a, b, c):
                return np.float16(a) * np.float16(b) + np.float16(c)

            @staticmethod
            def vector(values):
                return np.array(values, dtype=np.float16)

        bindings = object.__new__(ParameterBindings)
        bindings.graph = HalfPrecision()
        bindings.sample_uv = lambda uv, **kwargs: uv
        groups = [
            (TONE_BOUNDS_SLOTS[0], 4, 1), (TONE_SEGMENT_SLOTS[0], 4, 1),
            (TONING_ORIGIN_SLOT, 5, 1), (TONING_ORIGIN_SLOT + 1, 5, 1),
            *((base, 6, 3) for base in WARP_ANCHOR_SLOTS[:3]),
            (WARP_SEGMENT_SLOTS[0], 12, 1),
            (WARP_EXPOSURE_SLOTS[0], 6, 1),
            (REGIONAL_SLOT, REGIONAL_CELLS, 1),
        ]
        for base, count, stride in groups:
            for i in range(count):
                u, v, alpha = bindings.indexed(base, i, stride=stride)
                self.assertEqual(float(u) * PARAMETER_SHAPE[1], base + i * stride + .5)
                self.assertEqual((v, alpha), (.5, 1.))

    def test_asset_matches_build_and_stage_order(self):
        actual = grade_source().strip()
        expected = emit_grade_source().strip()
        # Platform-dependent BLAS and scalar constants can round in the last digit.
        number = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?![A-Za-z0-9_])")
        self.assertEqual(number.sub("<number>", actual), number.sub("<number>", expected))
        np.testing.assert_allclose([float(x) for x in number.findall(actual)],
                                   [float(x) for x in number.findall(expected)],
                                   rtol=1e-12, atol=1e-15)
        entry = actual.split("vec3 grade_value(vec3 input_value) {", 1)[1].split("}", 1)[0]
        self.assertEqual(re.findall(r"stage_(\w+)\(", entry),
                         ["warp6", "tone", "regional", "black", "toning", "saturate", "expose"])
        self.assertIn("stack_enter(input_value)", entry)
        self.assertRegex(entry, r"stage_expose\(chart\);\s+return stack_release\(chart\);")
        self.assertIn("vec3 stack_inverse(vec3 target, out float residual)", actual)
        self.assertIn("vec3 chart = encode_open_cones(cones);", actual)
        self.assertIn("inverse_linear(decode_cones(chart))", actual)
        inverse = actual.split("vec3 stack_inverse(", 1)[1]
        self.assertEqual(re.findall(r"undo_(\w+)\(", inverse),
                         ["expose", "saturate", "toning", "black", "regional", "tone", "warp6"])
        self.assertNotRegex(actual, r"\b(?:for|while)\s*\(")
        self.assertNotIn("close_chart(", actual)
        self.assertNotIn("open_chart(", actual)


if __name__ == "__main__":
    unittest.main()
