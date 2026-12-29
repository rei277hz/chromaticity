"""Actual Blender compute renderer versus the scene-linear CPU picker."""
import unittest

import gpu
import numpy as np

from bl_ext.picker_tests.hdr_color_picker import hdr_color_picker_core as model
from bl_ext.picker_tests.hdr_color_picker.hdr_color_picker_blender import gpu as renderer


class PickerGPUConformanceTests(unittest.TestCase):
    def test_actual_compute_renderer_matches_all_five_cpu_modes(self):
        gpu.init()
        program = renderer.Program()
        self.assertGreater(program.conformance['samples'], 5000)
        for mode in model.MODES:
            for j in (0, 50, model.REFERENCE_WHITE_J, .8 * model.j_hk_max(mode), model.j_hk_max(mode)):
                with self.subTest(j=j, mode=mode):
                    actual = program.render_slice(j, 47, 41, mode)
                    expected = model.render_slice(j, 47, 41, mode)
                    np.testing.assert_array_equal(actual[..., 3], expected[..., 3])
                    self.assertTrue(np.isfinite(actual).all())
                    np.testing.assert_allclose(actual[..., :3], expected[..., :3], rtol=3e-4, atol=3e-5)

    def test_compute_shader_writes_matching_colors_before_cpu_boundary_repair(self):
        gpu.init()
        program = renderer.Program()
        for mode in model.MODES:
            with self.subTest(mode=mode):
                actual = program._dispatch(77, 47, 41, mode)
                expected = model.render_slice(77, 47, 41, mode)
                np.testing.assert_array_equal(actual[..., 3], expected[..., 3])
                self.assertGreater(actual[..., 3].sum(), 100)
                np.testing.assert_allclose(actual[..., :3], expected[..., :3], rtol=3e-4, atol=3e-5)

    def test_controller_owned_program_can_be_released_and_recreated(self):
        instance = renderer.Renderer()
        first = instance.render_slice(100, 9, 9, model.ACESCG)
        instance.reset()
        second = instance.render_slice(100, 9, 9, model.ACESCG)
        np.testing.assert_array_equal(first, second)
        instance.reset()


if __name__ == '__main__':
    unittest.main()
