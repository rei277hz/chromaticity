"""Host-free preparation and signed working-space behavior."""
import sys
import unittest

import numpy as np

from color_tools.color_core import linear as color_linear
from color_tools.kernel import (
    AppearanceSettings, LinearSettings, OutputSettings, Settings, ToneSettings, ToningSettings,
    Warp6Settings, prepare, prepare_linear, prepare_update,
)
from color_tools.kernel.prepare import linear_matrix


class PreparationTests(unittest.TestCase):
    def test_signed_open_response_decode_including_hdr(self):
        grade = prepare()
        join = 27.13**(1./.42) / grade.fl
        cones = np.array([[join, -join, 0.], [join+1., -join+1., 42.], [1.e24, 1.e23, -1.e24]])
        chart = grade._encode_open_cones(cones)
        np.testing.assert_allclose(grade._decode_cones(chart), cones, atol=1.e-10, rtol=1.e-11)

    def test_singular_linear_inverse_is_rejected(self):
        grade = prepare(Settings(linear=LinearSettings(matrix=((1., 0., 0.),) * 3)))
        with self.assertRaisesRegex(ValueError, "singular Linear"):
            grade.inverse_rgb([1., 0., 0., .5])

    def test_inverse_rejects_collapsed_axes(self):
        for spread in ((-100., 0.), (50., -100.)):
            grade = prepare(Settings(linear=LinearSettings(spread=spread, heading=(16., 7.))))
            with self.assertRaisesRegex(ValueError, "singular Linear"):
                grade.inverse_rgb([.3, .2, .1, .5])

    def test_toning_interpolates_from_black_and_continues_beyond_white(self):
        targets = tuple((i, -i) for i in range(1, 6))
        grade = prepare(Settings(toning=ToningSettings(targets)))
        from color_tools.kernel import pg014_spec
        j = np.array([0., *pg014_spec.TONING_J, 2.*pg014_spec.TONING_J[-1]-pg014_spec.TONING_J[-2]])
        for sign in (-1., 1.):
            chart = np.column_stack((j*sign, np.zeros((len(j), 2))))
            mapped = grade._toning(chart)
            np.testing.assert_array_equal(mapped[:, 0], chart[:, 0])
            np.testing.assert_allclose(mapped[:, 1:], ((0., 0.), *targets, (6., -6.)))
            np.testing.assert_allclose(grade._toning(mapped, inverse=True), chart, atol=1.e-12)

    def test_import_is_host_free(self):
        self.assertNotIn("bpy", sys.modules)

    def test_linear_scalar_and_neutral_transforms(self):
        reset = prepare_linear()
        np.testing.assert_array_equal(reset.rgb_matrix, np.eye(3))
        for exposure in (-2., -.25, 0., .5, 2.):
            with self.subTest(exposure=exposure):
                settings = LinearSettings(exposure=exposure)
                expected = 2. ** exposure * np.eye(3)
                np.testing.assert_allclose(linear_matrix(settings), expected, atol=1.e-14)
                np.testing.assert_allclose(prepare_linear(settings).rgb_matrix, expected, atol=1.e-14)

    def test_balance_scales_rec709_bar_rays_in_every_working_space(self):
        # Decode 75% R'G'B' color bars, then repeat at a different intensity.
        rec709 = np.asarray(color_linear.rgb_to_xyz("Linear Rec.709"))
        bars = np.array([[1., 0., 0.], [0., 0., 1.]]) * ((.75 + .099) / 1.099)**(1. / .45)
        basis = np.vstack((np.ones(3), bars, 4. * bars)) @ rec709.T
        settings = LinearSettings(balance=(1., -1.))
        expected = basis * np.array([1., .5, 2., .5, 2.])[:, None]
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            with self.subTest(space=space):
                linear = prepare_linear(settings, space)
                rgb = basis @ linear.xyz_to_rgb.T
                mapped = rgb @ linear.rgb_matrix.T @ linear.rgb_to_xyz.T
                np.testing.assert_allclose(mapped, expected, rtol=1.e-12, atol=1.e-12)

    def test_linear_spread_and_heading_act_at_fixed_luminance(self):
        def chroma(rgb):
            luma = rgb @ np.array((.2126, .7152, .0722))
            return (rgb[:, [2, 0]] - luma[:, None]) / (1.8556, 1.5748)

        bars = np.array([[1., 0., 0.], [0., 0., 1.]])
        cb, cr = chroma(bars).T
        for spread, heading in (((0., 150.), (0., 0.)), ((100., -50.), (90., -90.)),
                                ((35., 20.), (-25., 47.))):
            with self.subTest(spread=spread, heading=heading):
                linear = prepare_linear(LinearSettings(spread=spread, heading=heading))
                np.testing.assert_allclose(linear.rgb_matrix @ np.ones(3), 1., atol=1.e-12)
                np.testing.assert_allclose(linear.xyz_matrix[1], (0., 1., 0.), atol=1.e-12)
                c, s = np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))
                expected = np.column_stack((c*cb - s*cr, s*cb + c*cr))
                expected *= 1. + np.asarray(spread)[:, None] / 100.
                mapped = bars @ linear.rgb_matrix.T
                np.testing.assert_allclose(chroma(mapped), expected, rtol=1.e-12, atol=1.e-12)

    def test_linear_white_and_balances_remain_finite(self):
        for settings in (
            LinearSettings(),
            LinearSettings(source_xy=(.34567, .3585)),
            LinearSettings(balance=(.4, -.2), spread=(45., -50.), heading=(-38., 72.)),
        ):
            with self.subTest(settings=settings):
                prepared = prepare_linear(settings)
                self.assertTrue(np.isfinite(prepared.rgb_matrix).all())
                self.assertEqual(prepared.rgb_matrix.shape, (3, 3))

    def test_full_grade_prepares_each_stage_and_preserves_alpha(self):
        settings = Settings(
            linear=LinearSettings(exposure=.2),
            tone=ToneSettings(merged_black_level=4.),
            warp=Warp6Settings(exposure_stops=(.1, 0., -.1, 0., .1, 0.)),
            toning=ToningSettings(targets=((1., -1.),) * 5),
            appearance=AppearanceSettings(saturation_stops=1.7),
        )
        prepared = prepare(settings)
        self.assertEqual(prepared.linear.settings, settings.linear)
        self.assertEqual(prepared.tone.settings, settings.tone)
        self.assertEqual(prepared.warp, settings.warp)
        self.assertEqual(prepared.toning, settings.toning)
        self.assertEqual(prepared.appearance, settings.appearance)
        self.assertFalse(hasattr(prepared, "output"))
        self.assertEqual(len(prepared.tone.rates), 4)
        rgba = np.array(((.18, .12, .08, .25), (.02, .04, .08, .75)), dtype=np.float64)
        result = prepared.forward_rgb(rgba)
        self.assertEqual(result.shape, rgba.shape)
        np.testing.assert_array_equal(result[:, 3], rgba[:, 3])
        self.assertTrue(np.isfinite(result).all())

    def test_full_pipeline_analysis_matches_forward_entrypoint(self):
        settings = Settings(
            warp=Warp6Settings(radial_density=(3., -2., 1., 0., -1., 2.)),
            appearance=AppearanceSettings(saturation_contrast=1.2, saturation_stops=.7),
        )
        prepared = prepare(settings)
        rgba = np.array(((.1, .2, .4, .4), (.5, .4, .3, .8)), dtype=np.float64)
        rgb = prepared.forward_rgb(rgba)
        analyzed, appearance = prepared.analyze_rgb(rgba)
        np.testing.assert_allclose(analyzed, rgb, rtol=1.e-12, atol=1.e-12)
        self.assertEqual(appearance.shape, rgba.shape)
        np.testing.assert_array_equal(appearance[:, 3], rgba[:, 3])

    def test_open_grade_preserves_each_working_space(self):
        rng = np.random.default_rng(17)
        rgba = np.concatenate((rng.uniform(.01, .8, (12, 3)),
                               np.ones((12, 1))), axis=-1)
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            with self.subTest(space=space):
                prepared = prepare(Settings(space=space))
                actual = prepared.forward_rgb(rgba)
                np.testing.assert_allclose(actual[..., :3], rgba[..., :3],
                                           rtol=2.e-10, atol=2.e-10)
                np.testing.assert_array_equal(actual[..., 3], rgba[..., 3])

    def test_legal_acescg_colors_can_have_signed_scene_channels(self):
        for space in ("Linear Rec.709", "Linear Rec.2020"):
            with self.subTest(space=space):
                to_acescg = prepare_linear(space="ACEScg").xyz_to_rgb @ prepare_linear(space=space).rgb_to_xyz
                ap1 = np.array((1., 0., 0.))
                scene = np.linalg.solve(to_acescg, ap1)
                grade = prepare(Settings(space=space))
                out = grade.forward_rgb(np.append(scene, .625))
                self.assertLess(min(out[:3]), 0.)
                np.testing.assert_allclose(out[:3] @ to_acescg.T, ap1,
                                           rtol=0., atol=1e-12)
                self.assertEqual(out[3], .625)

    def test_output_is_inactive_by_default(self):
        self.assertTrue(OutputSettings().compression_enabled)
        self.assertEqual(OutputSettings().compression_reach, 1.)
        self.assertFalse(OutputSettings().clip_negative)

    def test_update_reuses_only_unchanged_linear_and_tone_preparation(self):
        baseline = prepare(Settings())
        same = prepare_update(Settings(), baseline)
        self.assertIs(same.linear, baseline.linear)
        self.assertIs(same.tone, baseline.tone)

        changed_linear = prepare_update(
            Settings(linear=LinearSettings(exposure=.3)), baseline,
        )
        self.assertIsNot(changed_linear.linear, baseline.linear)
        self.assertIs(changed_linear.tone, baseline.tone)

        changed_tone = prepare_update(
            Settings(tone=ToneSettings(input_ev=(0., 0., 1.))), baseline,
        )
        self.assertIs(changed_tone.linear, baseline.linear)
        self.assertIsNot(changed_tone.tone, baseline.tone)

    def test_invalid_grade_settings_fail_during_construction(self):
        with self.assertRaises(ValueError):
            Settings(space="display-sRGB")
        with self.assertRaises(ValueError):
            Settings(warp=Warp6Settings(radial_hue_offset=(70., 0., 0., 0., 0., 0.)))
        with self.assertRaises(ValueError):
            ToneSettings(merged_black_level=100.)
        with self.assertRaises(ValueError):
            AppearanceSettings(saturation_stops=3.01)
        with self.assertRaises(ValueError):
            OutputSettings(clip_negative=1)


if __name__ == "__main__":
    unittest.main()
