"""Numerical behavior of the six-stage Grade preparation API."""

from dataclasses import asdict, replace
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from color_tools.kernel import (
    AppearanceSettings,
    AdaptanceSettings,
    LinearSettings,
    OutputSettings,
    Settings,
    ToneSettings,
    Warp6Settings,
    prepare,
    prepare_linear,
    prepare_tone,
    prepare_update,
)
from color_tools.kernel.prepare import _appearance_radius, linear_matrix
from color_tools.kernel.settings import D65
from color_tools.perceptual_grade_reference import (
    BakeStack,
    InverseResult,
    Model as PublicReferenceModel,
    Settings as PublicReferenceSettings,
    Stack as PublicReferenceStack,
    Warp6Settings as PublicReferenceWarp6Settings,
)
from color_tools.perceptual_grade_reference import appearance as reference_appearance
from color_tools.perceptual_grade_reference import model as reference
from color_tools.perceptual_grade_reference.warp6 import (
    Warp6,
    Warp6InvertibilityWitness,
    Warp6Settings as ReferenceWarp6Settings,
    certificate as reference_warp6_certificate,
    conservative_witness as reference_warp6_witness,
)
from color_tools.perceptual_grade_reference.stack import Stack as ReferenceStack
from color_tools.perceptual_grade_reference.stack_bake import BakeStack as ReferenceBakeStack


class PreparationTests(unittest.TestCase):
    def test_decode_signed_responses_across_the_open_chart_join(self):
        grade = prepare()
        responses = np.array(((0., 0., 0.), (199.99, 200., 200.01),
                              (-200.01, -200., -199.99), (650., -310., 15.),
                              (-41., 82., 0.), (-800., 400., -1.e5)))
        chart = grade._chart_from_response(responses)
        wire = reference_appearance.close_chart(responses)
        np.testing.assert_allclose(grade._closed_responses(chart), wire,
                                   rtol=2.e-13, atol=1.e-12)
        cones = reference_appearance.expand_wire(wire, grade.fl)
        np.testing.assert_allclose(grade._decode_cones(chart), cones, rtol=1.e-10, atol=1.e-12)
        np.testing.assert_allclose(grade._encode_open_cones(cones), chart,
                                   rtol=1.e-10, atol=1.e-10)

    def test_pole_failure_is_isolated_only_for_inverse_candidates(self):
        grade = prepare()
        chart = np.array(((0., 0., 0.), (1.e30, 0., 0.), (-100., 0., 0.)))
        with self.assertRaisesRegex(ValueError, "response decoder domain"):
            grade._decode_cones(chart)
        cones = grade._decode_cones(chart, strict=False)
        self.assertTrue(np.isnan(cones[1]).all())
        np.testing.assert_allclose(cones[[0, 2]], ((0., 0., 0.), (-1., -1., -1.)))

    def test_adaptance_translates_all_colors_and_preserves_signed_lightness(self):
        target = np.array((90., -100.))
        grade = prepare(Settings(adaptance=AdaptanceSettings(targets=(target,) * 4)))
        samples = np.array(((0., 0.), -target, -.5 * target, target, (40., 80.), (1.e30, 0.)))
        for height in (100., -100., 0.):
            chart = np.column_stack((np.full(len(samples), height), samples))
            displaced = grade._adaptance(chart)
            np.testing.assert_array_equal(displaced[:, 0], chart[:, 0])
            np.testing.assert_array_equal(displaced[:, 1:], samples + target if height else samples)
            np.testing.assert_array_equal(grade._adaptance(displaced, inverse=True), chart)

    def test_adaptance_interpolates_from_black_and_holds_the_final_target(self):
        targets = ((2., -1.), (4., 6.), (7., -3.), (0., 1.))
        grade = prepare(Settings(adaptance=AdaptanceSettings(targets=targets)))
        s, m, w, h = 100. * np.asarray(grade.tone.target[1:])
        chart = np.array(((s / 2., 0., 0.), (-(m + w) / 2., 1., 0.), (2. * h, 5., 5.)))
        expected = np.array(((1., -.5), (6.5, 1.5), (5., 6.)))
        displaced = grade._adaptance(chart)
        np.testing.assert_allclose(displaced[:, 1:], expected)
        np.testing.assert_allclose(grade._adaptance(displaced, inverse=True), chart, atol=1.e-14)

    def test_appearance_half_weight_interpolates_both_directions_in_stops(self):
        height = np.array([10., 39.375, 45., 50.625, 100.])
        knee = height * (35. / (75. * 9.))
        for stops in (-2., 2.):
            controls = AppearanceSettings(shadow_chroma=stops, highlight_chroma=stops,
                                          tone_crossover=.45, tone_crossover_width=.25)
            tonal_weight = np.array((1., .5, 0., .5, 1.))
            np.testing.assert_allclose(_appearance_radius(knee, height, controls),
                                       knee * np.exp2(.5 * stops * tonal_weight), rtol=1.e-15)

    def test_reference_package_exports_current_model_api(self):
        self.assertIs(PublicReferenceModel, reference.Model)
        self.assertIs(PublicReferenceSettings, reference.Settings)
        self.assertIs(PublicReferenceWarp6Settings, ReferenceWarp6Settings)
        self.assertIs(PublicReferenceStack, ReferenceStack)
        self.assertIs(BakeStack, ReferenceBakeStack)

    def test_reference_baker_is_open_and_checks_inverse_results(self):
        grade = reference.Settings(
            linear=reference.LinearSettings(
                exposure=.25, heading=(3., -2.), spread=(5., -4.),
            ),
            warp=dict(
                radial_spread=(3., -2., 1., 0., -1., 2.),
                perpendicular_hue_offset=(2., 1., -2., -1., 2., 0.),
                exposure_stops=(.25, 0., -.125, 0., .125, 0.),
            ),
            tone=dict(
                input_nits=(2., 30., 1300.), peak_nits=2000,
                black_compression_nits=3.,
            ),
            adaptance=dict(
                targets=((1., -1.), (2., .5), (-1., 1.), (0., -2.)),
            ),
            appearance=dict(
                saturation_contrast=1.1,
                shadow_chroma=.4, highlight_chroma=-.25,
                tone_crossover=.55, tone_crossover_width=1.75,
            ),
        )
        native = np.array([[[.2, .08, .04], [.3, .15, .12]]])
        forward = BakeStack([grade]).bake_native(native)
        expected = reference.Model(grade).forward_native(native)
        np.testing.assert_array_equal(forward, expected)
        self.assertGreater(np.max(abs(expected - native)), .01)
        inverse = BakeStack([grade], ["INVERSE"])
        np.testing.assert_allclose(inverse.bake_native(forward), native,
                                   rtol=3.e-8, atol=1.e-9)
        unverified = InverseResult(native, np.ones(native.shape[:-1]),
                                   np.full(native.shape[:-1], 'approximate'))
        with patch.object(inverse.models[0], 'inverse_xyz', return_value=unverified):
            with self.assertRaisesRegex(ValueError, 'verified preimage'):
                inverse.bake_native(forward)

    def test_reference_baker_checks_cancellation_before_each_chunk(self):
        baker = BakeStack([])
        values = np.ones((3, 1366, 3))
        checkpoint = Mock()
        with patch.object(baker, 'apply_native', wraps=baker.apply_native) as apply:
            np.testing.assert_array_equal(baker.bake_native(values, checkpoint=checkpoint),
                                          values)
            self.assertEqual([len(call.args[0]) for call in apply.call_args_list], [4096, 2])
            self.assertEqual(checkpoint.call_count, 3)
            apply.reset_mock()
            checkpoint.side_effect = [None, InterruptedError('cancelled')]
            with self.assertRaises(InterruptedError):
                baker.bake_native(values, checkpoint=checkpoint)
            apply.assert_called_once()

    def test_reference_baker_empty_batches_and_backend_requests(self):
        baker = BakeStack([])
        checkpoint = Mock()
        empty = baker.bake_native(np.empty((0, 4, 3)), checkpoint=checkpoint)
        self.assertEqual(empty.shape, (0, 4, 3))
        checkpoint.assert_called_once_with()
        with self.assertRaises(NotImplementedError):
            baker.bake_native(empty, backend='GPU')
        with self.assertRaises(ValueError):
            baker.bake_native(empty, program=object())

    def test_reference_warp_certificate_covers_conservative_box_boundary(self):
        settings = ReferenceWarp6Settings(
            exposure_stops=(.5, -.5, .5, -.5, .5, -.5),
            radial_spread=(10., -10., 10., -10., 10., -10.),
            radial_hue_offset=(12., -12., 12., -12., 12., -12.),
            perpendicular_spread=(-10., 10., -10., 10., -10., 10.),
            perpendicular_hue_offset=(-12., 12., -12., 12., -12., 12.),
        )

        self.assertIsInstance(reference_warp6_witness(settings),
                              Warp6InvertibilityWitness)
        self.assertIsNotNone(reference_warp6_certificate(settings))

    def test_reference_warp_inverse_round_trips_conservative_grades(self):
        rng = np.random.default_rng(20261207)
        values = rng.normal(size=(96, 3))
        values[:, 0] *= 100.
        values[:, 1:] *= 70.
        values = np.concatenate((values, np.array((
            (0., 0., 0.),
            (0., 1.e-10, -1.e-10),
            (100., 0., 0.),
        ))))

        for _ in range(8):
            settings = ReferenceWarp6Settings(
                exposure_stops=tuple(rng.uniform(-.5, .5, 6)),
                radial_spread=tuple(rng.uniform(-10., 10., 6)),
                radial_hue_offset=tuple(rng.uniform(-12., 12., 6)),
                perpendicular_spread=tuple(rng.uniform(-10., 10., 6)),
                perpendicular_hue_offset=tuple(rng.uniform(-12., 12., 6)),
            )
            warp = Warp6(settings)
            self.assertIsInstance(warp.conservative_witness,
                                  Warp6InvertibilityWitness)
            self.assertIsNotNone(reference_warp6_certificate(settings))
            restored = warp.inverse(warp.forward(values))
            with self.subTest(settings=settings):
                np.testing.assert_allclose(restored, values, rtol=2.e-10, atol=2.e-9)

    def test_reference_signed_identity_keeps_negative_and_hdr_neutrals(self):
        grade = reference.Model(reference.Settings())
        rgb = np.broadcast_to(np.array([-.5, 0., 1., 2048., 1.e5])[:, None], (5, 3))
        np.testing.assert_allclose(grade.forward(rgb), rgb, rtol=2.e-12, atol=1.e-14)
        np.testing.assert_allclose(grade.forward_xyz(rgb * grade.white), rgb * grade.white,
                                   rtol=2.e-12, atol=1.e-14)

    def test_reference_signed_hdr_full_grade_and_stack(self):
        linear = LinearSettings(exposure=.25, heading=(3., -2.), spread=(5., -4.))
        warp = Warp6Settings(radial_spread=(3., -2., 1., 0., -1., 2.),
                             perpendicular_hue_offset=(2., 1., -2., -1., 2., 0.),
                             exposure_stops=(.25, 0., -.125, 0., .125, 0.))
        tone = ToneSettings(input_nits=(2., 30., 1300.), peak_nits=2000.,
                            black_compression_nits=3.)
        adaptance = AdaptanceSettings(targets=((1., -1.), (2., .5), (-1., 1.), (0., -2.)))
        appearance = AppearanceSettings(saturation_contrast=1.1,
                                        shadow_chroma=.4, highlight_chroma=-.25,
                                        tone_crossover_width=1.75)
        settings = Settings(linear=linear, warp=warp, tone=tone, adaptance=adaptance,
                            appearance=appearance)
        oracle_settings = reference.Settings(
            linear=reference.LinearSettings(**asdict(linear)), warp=asdict(warp),
            tone=asdict(tone), adaptance=asdict(adaptance), appearance=asdict(appearance),
        )
        rgb = np.array(((.2, .08, .04), (-.1, .2, .55), (-.3, -.3, -.3),
                        (2050., 1800., 2600.), (-12000., -10000., -9000.)))
        rgba = np.column_stack((rgb, np.full(len(rgb), .5)))
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            with self.subTest(space=space):
                settings = replace(settings, space=space)
                expected = reference.Model(oracle_settings, space).forward(rgb)
                result = prepare(settings).forward_rgb(rgba)
                np.testing.assert_allclose(result[..., :3], expected, rtol=2.e-8, atol=1.e-9)
                np.testing.assert_array_equal(result[..., 3], rgba[..., 3])
        model = reference.Model(oracle_settings)
        sample = rgb[[0, 3]]
        expected = model.forward(sample)
        inverse = model.inverse(expected)
        self.assertTrue(np.all(inverse.status == 'root'))
        np.testing.assert_allclose(inverse.value, sample, rtol=3.e-8, atol=1.e-9)
        for native in (False, True):
            stack = ReferenceStack((oracle_settings, oracle_settings), ('FORWARD', 'INVERSE'))
            evaluate = stack.apply_native if native else stack.apply
            np.testing.assert_allclose(evaluate(sample), sample, rtol=3.e-8, atol=1.e-9)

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
            tone=ToneSettings(black_compression_nits=4.),
            warp=Warp6Settings(exposure_stops=(.1, 0., -.1, 0., .1, 0.)),
            adaptance=AdaptanceSettings(targets=((1., -1.),) * 4),
            appearance=AppearanceSettings(tone_crossover_width=1.7),
        )
        prepared = prepare(settings, full_fields=True)
        self.assertEqual(prepared.linear.settings, settings.linear)
        self.assertEqual(prepared.tone.settings, settings.tone)
        self.assertEqual(prepared.warp, settings.warp)
        self.assertEqual(prepared.adaptance, settings.adaptance)
        self.assertEqual(prepared.appearance, settings.appearance)
        self.assertFalse(hasattr(prepared, "output"))
        self.assertEqual(prepared.table.cells, 256)
        rgba = np.array(((.18, .12, .08, .25), (.02, .04, .08, .75)), dtype=np.float64)
        result = prepared.forward_rgb(rgba)
        self.assertEqual(result.shape, rgba.shape)
        np.testing.assert_array_equal(result[:, 3], rgba[:, 3])
        self.assertTrue(np.isfinite(result).all())

    def test_full_pipeline_analysis_matches_forward_entrypoint(self):
        settings = Settings(
            warp=Warp6Settings(radial_spread=(3., -2., 1., 0., -1., 2.)),
            appearance=AppearanceSettings(saturation_contrast=1.2, tone_crossover_width=.7),
        )
        prepared = prepare(settings, full_fields=True)
        rgba = np.array(((.1, .2, .4, .4), (.5, .4, .3, .8)), dtype=np.float64)
        rgb = prepared.forward_rgb(rgba)
        analyzed, appearance = prepared.analyze_rgb(rgba)
        np.testing.assert_allclose(analyzed, rgb, rtol=1.e-12, atol=1.e-12)
        self.assertEqual(appearance.shape, rgba.shape)
        np.testing.assert_array_equal(appearance[:, 3], rgba[:, 3])

    def test_disabled_output_limiter_preserves_each_working_space(self):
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
                oracle = reference.Model(reference.Settings(), space)
                ap1 = np.array((1., 0., 0.))
                scene = np.linalg.solve(oracle.to_acescg, ap1)
                grade = prepare(Settings(space=space))
                out = grade.forward_rgb(np.append(scene, .625))
                self.assertLess(min(out[:3]), 0.)
                np.testing.assert_allclose(out[:3] @ oracle.to_acescg.T, ap1,
                                           rtol=0., atol=1e-12)
                self.assertEqual(out[3], .625)

    def test_limiter_is_enabled_by_default(self):
        self.assertTrue(OutputSettings().limit_to_gamut)

    def test_update_reuses_only_unchanged_linear_and_tone_preparation(self):
        baseline = prepare(Settings(), full_fields=True)
        same = prepare_update(Settings(), baseline)
        self.assertIs(same.linear, baseline.linear)
        self.assertIs(same.tone, baseline.tone)

        changed_linear = prepare_update(
            Settings(linear=LinearSettings(exposure=.3)), baseline,
        )
        self.assertIsNot(changed_linear.linear, baseline.linear)
        self.assertIs(changed_linear.tone, baseline.tone)

        changed_tone = prepare_update(
            Settings(tone=ToneSettings(peak_nits=2000.)), baseline,
        )
        self.assertIs(changed_tone.linear, baseline.linear)
        self.assertIsNot(changed_tone.tone, baseline.tone)

    def test_invalid_grade_settings_fail_during_construction(self):
        with self.assertRaises(ValueError):
            Settings(space="display-sRGB")
        with self.assertRaises(ValueError):
            Settings(warp=Warp6Settings(radial_hue_offset=(70.,) * 6))
        with self.assertRaises(ValueError):
            ToneSettings(black_compression_nits=10.01)
        with self.assertRaises(ValueError):
            AppearanceSettings(tone_crossover_width=2.01)
        with self.assertRaises(ValueError):
            OutputSettings(limit_to_gamut=1)


if __name__ == "__main__":
    unittest.main()
