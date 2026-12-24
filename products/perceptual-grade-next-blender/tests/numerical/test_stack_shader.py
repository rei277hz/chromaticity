"""The verified Stack shader must contain the same equations as the Grade template."""

import re
import unittest

import numpy as np

from color_tools.features.grade.stack.lut_shader import grade_source
from color_tools.template_build.grade_graph import ParameterBindings
from color_tools.kernel.grade_parameters import (
    PARAMETER_SHAPE, TONING_ORIGIN_SLOT, TONE_BOUNDS_SLOTS, TONE_SEGMENT_SLOTS, WARP_ANCHOR_SLOTS,
    WARP_DENSITY_SLOTS, WARP_EXPOSURE_SLOTS, WARP_SEGMENT_SLOTS,
)
from color_tools.template_build.stack_shader_emitter import grade_source as emit_grade_source


class LUTShaderTests(unittest.TestCase):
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
            (WARP_SEGMENT_SLOTS[0], 12, 1), (WARP_DENSITY_SLOTS[0], 12, 1),
            (WARP_EXPOSURE_SLOTS[0], 6, 1),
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
                         ["warp6", "tone", "black", "toning", "saturate", "chroma_shoulder", "expose"])
        self.assertIn("stack_enter(input_value)", entry)
        self.assertRegex(entry, r"stage_expose\(chart\);\s+return stack_release\(chart\);")
        self.assertIn("vec3 stack_inverse(vec3 target, out float residual)", actual)
        self.assertIn("vec3 chart = encode_open_cones(cones);", actual)
        self.assertIn("inverse_linear(decode_cones(chart))", actual)
        inverse = actual.split("vec3 stack_inverse(", 1)[1]
        self.assertEqual(re.findall(r"undo_(\w+)\(", inverse),
                         ["shoulder", "expose", "saturate", "toning", "black", "tone", "warp6"])
        self.assertNotRegex(actual, r"\b(?:for|while)\s*\(")
        self.assertNotIn("close_chart(", actual)
        self.assertNotIn("open_chart(", actual)


if __name__ == "__main__":
    unittest.main()
