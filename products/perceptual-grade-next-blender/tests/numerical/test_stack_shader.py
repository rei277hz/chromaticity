"""The verified Stack shader must contain the same equations as the Grade template."""

import re
import unittest

import numpy as np

from color_tools.features.grade.stack.lut_shader import grade_source
from color_tools.template_build.stack_shader_emitter import grade_source as emit_grade_source


class LUTShaderTests(unittest.TestCase):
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
                         ["warp6", "tone", "adaptance6", "appearance6"])
        self.assertIn("stack_enter(input_value)", entry)
        self.assertRegex(entry, r"stage_appearance6\(chart\);\s+return stack_release\(chart\);")
        self.assertIn("vec3 stack_inverse(vec3 target, out float residual)", actual)
        self.assertIn("vec3 chart = encode_open_cones(cones);", actual)
        self.assertIn("inverse_linear(decode_cones(chart))", actual)
        self.assertNotIn("close_chart(", actual)
        self.assertNotIn("open_chart(", actual)


if __name__ == "__main__":
    unittest.main()
