"""Exercise the actual Stack shader, lattice textures, readback and composition."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import gpu
import numpy as np

from color_tools.kernel import lut
from color_tools.kernel.prepare import prepare
from color_tools.kernel.settings import (
    ToningSettings, AppearanceSettings, LinearSettings,
    Settings, ToneSettings, Warp6Settings,
)
from color_tools.features.grade.stack.lut_gpu import StackGPUBackend

from .gpu_support import initialize


class LUTGPUComputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        initialize()

    def bake(self, settings, space="ACEScg", directions=None, progressive=False):
        settings = tuple(replace(item, space=space) for item in settings)
        prepared = tuple(prepare(item) for item in settings)
        backend = StackGPUBackend()
        job = backend.create_prepared(prepared, space, progressive, settings=settings,
                                      directions=directions)
        receipts = {}
        try:
            while "full" not in receipts:
                receipt = job.advance()
                if receipt:
                    phase, result = receipt
                    receipts[phase] = result
        finally:
            job.close()
            backend.close()
        return prepared, receipts

    def test_empty_identity_preview_full_and_adjacent_edges(self):
        _, receipts = self.bake((), progressive=True)
        cube = receipts["full"].cube
        axis = lut.axis()
        expected = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
        np.testing.assert_allclose(cube.values, expected, rtol=1e-7, atol=1e-7)
        np.testing.assert_array_equal(receipts["preview"].cube.values, cube.values[::2, ::2, ::2])
        for axis in range(3):
            selected = [slice(None)] * 4
            selected[axis] = slice(None, -1)
            np.testing.assert_array_equal(cube.edge_values[axis][tuple(selected)],
                                          np.diff(cube.values, axis=axis))

    def test_a02_grade_matches_cpu_in_non_native_basis(self):
        grade = Settings(
            linear=LinearSettings(exposure=.3),
            warp=Warp6Settings(exposure_stops=(.15, -.1, .2, .1, -.15, 0.),
                               neutral_protection=.4,
                               midpoint_hue=(10., -20., 30., 5., 20., -10.),
                               midpoint_density=(-.25, .25, .3, .2, .1, -.1),
                               radial_density=(5., -10., -20., 0., 10., 25.),
                               radial_hue_offset=(4., -3., 1., 0., -2., 3.)),
            tone=ToneSettings(input_ev=(.8, .1, -.25), merged_black_level=.15,
                              color_follows_contrast=.5, tone_tangent_stops=.7, shadow_contrast=.25),
            toning=ToningSettings(targets=((.25, .6), (.3, -.5), (1., -.4), (.5, .15), (-.2, .3))),
            appearance=AppearanceSettings(saturation_contrast=.9,
                                          saturation_stops=.2,
                                          sqrt_chroma_compression_strength=1.5, compression_slope=-.4,
                                          saturation_knee=.35),
        )
        prepared, receipts = self.bake((grade, Settings()), space="Linear Rec.2020")
        cube = receipts["full"].cube
        ids = np.array(((0, 0, 0), (12, 14, 16), (20, 17, 18), (32, 25, 30),
                        (42, 44, 46), (48, 42, 46), (52, 50, 55), (64, 64, 64)))
        values = lut.axis()[ids] @ cube.from_lut.T
        rgba = np.column_stack((values, np.ones(len(values))))
        for item in prepared:
            rgba = item.forward_rgb(rgba)
        expected = rgba[:, :3] @ cube.to_lut.T
        actual = cube.values[tuple(ids.T)]
        error = np.max(abs(actual - expected), axis=-1) / (1. + np.max(abs(expected), axis=-1))
        self.assertLess(float(np.max(error)), 2e-4)

    def test_negative_slope_brightens_vertices_already_above_cube_white(self):
        grade = Settings(
            linear=LinearSettings(exposure=1.),
            appearance=AppearanceSettings(sqrt_chroma_compression_strength=1., saturation_knee=0.,
                                          compression_slope=-.5),
        )
        (prepared,), receipts = self.bake((grade,))
        ids = np.array(((64, 63, 62), (62, 64, 63), (63, 62, 64)))
        source = lut.axis()[ids]
        chart = prepared._encode(source)
        white = prepare(Settings(space="ACEScg"))._encode(np.full(3, lut.MAXIMUM))
        self.assertTrue(np.all(chart[:, 0] > white[0]))
        chroma = np.hypot(chart[:, 1], chart[:, 2])
        radius = chroma / (1. + np.sqrt(chroma / 100.))**2
        chart[:, 0] += .5 * (chroma - radius)
        chart[:, 1:] *= (radius / chroma)[:, None]
        expected = prepared._decode(chart)
        actual = receipts["full"].cube.values[tuple(ids.T)]
        np.testing.assert_allclose(actual, expected, rtol=2e-4)

    def test_mixed_direction_uses_each_grades_warp_pivot_and_inverts_tint(self):
        grade = Settings(
            linear=LinearSettings(exposure=.25),
            warp=Warp6Settings(radial_hue_offset=(4., -3., 1., 0., -2., 3.),
                               exposure_stops=(.5, -.25, .375, -.5, .125, .25),
                               neutral_protection=.125),
            tone=ToneSettings(input_ev=(.8, .1, -.25), merged_black_level=.15,
                              color_follows_contrast=.5, tone_tangent_stops=.7, shadow_contrast=.25),
            toning=ToningSettings(targets=((2., -3.), (-4., 2.), (3., -2.), (4., 1.), (5., -.2))),
            appearance=AppearanceSettings(saturation_contrast=.9,
                                          saturation_stops=-.2,
                                          sqrt_chroma_compression_strength=.25, compression_slope=.3,
                                          saturation_knee=.35),
        )
        second = replace(grade, warp=replace(grade.warp, neutral_protection=.75))
        grades, receipts = self.bake((grade, second), directions=("FORWARD", "INVERSE"))
        result = receipts["full"]
        ids = np.array(((0, 0, 0), (15, 24, 21), (32, 31, 35), (62, 54, 60), (64, 64, 64)))
        source = lut.axis()[ids]
        recovered = result.cube.values[tuple(ids.T)]
        alpha = np.ones(len(ids))
        expected = grades[0].forward_rgb(np.column_stack((source, alpha)))[:, :3]
        reconstructed = grades[1].forward_rgb(np.column_stack((recovered, alpha)))[:, :3]
        self.assertGreater(np.max(abs(source - recovered) / (1. + abs(source))), .01)
        error = np.max(abs(expected - reconstructed), axis=-1) / (1. + np.max(abs(expected), axis=-1))
        self.assertLess(float(np.max(error)), 3e-4,
                        (source.tolist(), recovered.tolist(), result.diagnostics))
        self.assertTrue(np.isfinite(result.diagnostics["inverse_max_residual"]))

    def test_forward_then_inverse_crosses_the_cone_response_join(self):
        grade = Settings(linear=LinearSettings(exposure=4.),
                         toning=ToningSettings(targets=((20., -10.),) * 5))
        (forward, _), receipts = self.bake((grade, grade), directions=("FORWARD", "INVERSE"))
        ids = np.array(((32, 32, 32), (64, 63, 60), (61, 64, 62), (64, 64, 64)))
        source = lut.axis()[ids]
        middle = forward.forward_rgb(np.column_stack((source, np.ones(len(ids)))))[:, :3]
        cone_power = (forward.fl * np.abs(middle @ forward.to_cones.T)) ** .42
        self.assertTrue(np.all(cone_power[0] < 27.13))
        self.assertTrue(np.all(cone_power[1:].max(axis=1) > 27.13))
        # Inverting only the exposure would leave the Toning tint in place.
        self.assertGreater(np.max(np.abs(middle[-1] / 16. - source[-1])), 1.)
        recovered = receipts["full"].cube.values[tuple(ids.T)]
        np.testing.assert_allclose(recovered, source, rtol=3.e-4, atol=3.e-5)

    def test_unreachable_chroma_is_reported_as_approximate(self):
        grade = Settings(appearance=AppearanceSettings(
            sqrt_chroma_compression_strength=2., saturation_knee=0., compression_slope=.2))
        _, receipts = self.bake((grade,), directions=("INVERSE",))
        result = receipts["full"]
        self.assertTrue(np.isfinite(result.cube.values).all())
        self.assertGreater(result.diagnostics["inverse_approximate_vertices"], 0)
        self.assertGreater(result.diagnostics["inverse_max_residual"], 1.)

    def test_singular_linear_and_gpu_failure_are_visible(self):
        grade = Settings(linear=LinearSettings(matrix=((1., 0., 0.),) * 3))
        with self.assertRaisesRegex(ValueError, "singular Linear"):
            self.bake((grade,), directions=("INVERSE",))
        with patch.object(gpu.capabilities, "compute_shader_support_get", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "requires GPU compute"):
                self.bake(())


if __name__ == "__main__":
    unittest.main()
