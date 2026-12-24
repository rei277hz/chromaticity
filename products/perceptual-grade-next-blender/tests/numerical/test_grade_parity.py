"""Compare the Blender Grade and Output kernels with the independent XYZ reference."""

from dataclasses import asdict, replace
import unittest

import numpy as np

from color_tools.kernel import (
    AdaptanceSettings, AppearanceSettings, LinearSettings, OutputSettings,
    Settings, ToneSettings, Warp6Settings, output_rgb, prepare,
)
from color_tools.kernel.warp6 import apply_state, project
from color_tools.perceptual_grade_reference.appearance import decode
from color_tools.perceptual_grade_reference import model as reference, output as ref_output
from color_tools.perceptual_grade_reference.responses import State, signed_hk


def reference_state(chart):
    ja, a, b = chart.T
    q = np.column_stack((signed_hk(ja, np.hypot(a, b)), a, b))
    return State(q, ja * abs(ja))


def active_grade(width):
    linear = LinearSettings(exposure=.3, source_xy=(.34567, .3585),
                            balance=(.08, -.12), spread=(5., -4.), heading=(3., -2.))
    warp = Warp6Settings(
        exposure_stops=(-.3, .2, -.1, .35, -.2, .1),
        neutral_protection=.4,
        radial_spread=(-15., 10., 5., -8., 12., -4.),
        radial_hue_offset=(4., -3., 2., -4., 3., -2.),
        perpendicular_spread=(8., -12., 6., 10., -5., 4.),
        perpendicular_hue_offset=(-2., 3., -4., 2., -3., 4.),
    )
    tone = ToneSettings(input_nits=(2., 32., 1400.), peak_nits=2000,
                        black_compression_nits=10., fit=1)
    adaptance = AdaptanceSettings(targets=((1., -1.), (2., .5), (-1., 1.), (.7, -2.)))
    appearance = AppearanceSettings(saturation_contrast=1.4, saturation_pivot=.35,
                                    shadow_chroma=.85, highlight_chroma=-.6,
                                    tone_crossover=.55, tone_crossover_width=width)

    blender = Settings(linear=linear, warp=warp, tone=tone, adaptance=adaptance,
                       appearance=appearance)
    ref = reference.Settings(
        linear=reference.LinearSettings(**asdict(linear)), warp=asdict(warp), tone=asdict(tone),
        adaptance=asdict(adaptance), appearance=asdict(appearance),
    )
    return ref, blender


class GradeParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Sweep dark, midtone and bright surfaces with the same chromaticities,
        # then probe mixed-sign XYZ and positive/negative HDR beyond 1024.
        rgb = np.asarray(((.02, .12, .85), (.7, .05, .13), (.14, .8, .03),
                          (.25, .23, .21), (.5, .15, .55), (.9, .8, .12)))
        xyz = rgb @ reference.rgb_matrix("Linear Rec.709").T
        signed = reference_state(np.array([[-10., 30., 0.]]))
        cls.xyz = np.vstack([xyz * gain for gain in (.01, .12, .5, 1., 4., 10.)] + [
            ((0., 0., 0.), (-.1, .2, .05), (-.2, -.1, -.35),
             (.8, -.3, 1.1), (2500., 2000., 1700.), (-2000., -1450., -2400.)),
            # Negative J_A with positive H must remain signed with the limiter off.
            decode(signed.q, signed.energy, reference.xyz_from_xy(reference.WHITES["D65"])),
        ])

    def assert_chain_matches(self, ref, blender):
        with np.errstate(divide="raise", invalid="raise"):
            expected_xyz = reference.Model(ref).forward_xyz(self.xyz)
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            with self.subTest(space=space):
                working = reference.Model(ref, space)
                rgb = self.xyz @ working.xyz_to_rgb.T
                alpha = np.linspace(0., 1., len(rgb))
                result = prepare(replace(blender, space=space)).forward_rgb(np.column_stack((rgb, alpha)))
                np.testing.assert_array_equal(result[:, 3], alpha)
                actual = result[:, :3] @ working.rgb_to_xyz.T
                np.testing.assert_allclose(actual, expected_xyz, rtol=1.e-8, atol=1.e-9)
        return expected_xyz

    def test_default_chain_matches_signed_xyz(self):
        self.assert_chain_matches(reference.Settings(), Settings())

    def test_adaptance_uses_the_tone_peak(self):
        adaptance = AdaptanceSettings(
            targets=((0., 0.), (8., -3.), (-4., 7.), (5., 2.)),
        )
        heights = np.array([-700., -240., -90., -25., 25., 90., 240., 700.])
        chart = np.column_stack((heights, np.full_like(heights, 18.), np.full_like(heights, -11.)))
        source = reference_state(chart)
        for peak in (500, 1000, 2000, 4000):
            with self.subTest(peak=peak):
                tone = ToneSettings(peak_nits=peak)
                grade = reference.Model(reference.Settings(tone=asdict(tone), adaptance=asdict(adaptance)))
                mapped = grade.adaptance_stage.apply_state(source)
                expected = np.column_stack((mapped.ja, mapped.q[:, 1:]))
                actual = prepare(Settings(tone=tone, adaptance=adaptance))._adaptance(chart)
                np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=1.e-10)

    def test_full_grade_at_both_width_limits_and_default(self):
        previous = None
        for width in (.25, 1., 2.):
            with self.subTest(width=width):
                result = self.assert_chain_matches(*active_grade(width))
                if previous is not None:
                    self.assertGreater(np.max(abs(result - previous)), .01)
                previous = result

    def test_rational_chroma_slope_in_complete_grade(self):
        for slope in (-.35, .4):
            ref, blender = active_grade(1.)
            appearance = replace(blender.appearance, chroma_compression_strength=.7,
                                 saturation_knee=.54, compression_slope=slope)
            self.assert_chain_matches(replace(ref, appearance=asdict(appearance)),
                                      replace(blender, appearance=appearance))

    def test_full_hk_tone_on_signed_rays_at_fixed_white_limits(self):
        settings = ToneSettings(input_nits=(12., 202.4, 203.6), fit=1)
        tone = prepare(Settings(tone=settings)).tone
        self.assertEqual(tone.source[3], 1.)
        self.assertTrue(np.all(np.diff(tone.source) >= .001))
        # These rays have the same H–K magnitude, including a purely chromatic ray.
        ja = np.array([0., 100., -80., 0.])
        chroma = np.array([0., 0., (100.**2 - 80.**2) / 66., 100.**2 / 66.])
        chart = np.column_stack((ja, chroma, np.zeros_like(ja)))
        mapped = tone.forward(chart)
        height = np.sqrt(mapped[:, 0]**2 + 66. * np.hypot(mapped[:, 1], mapped[:, 2]))
        np.testing.assert_allclose(height, tone.remap([0., 100., 100., 100.]), rtol=1.e-13)
        np.testing.assert_allclose(tone.inverse_appearance(mapped), chart, atol=1.e-9)

        stage = reference.Model(reference.Settings(tone=asdict(settings))).tone_stage
        graded = stage.apply_state(reference_state(chart))
        np.testing.assert_allclose(mapped, np.column_stack((graded.ja, graded.q[:, 1:])), atol=1.e-9)

    def test_adaptance_finite_tint_and_inverse_on_both_lightness_signs(self):
        target = np.array((30., -40.))
        p = np.array(((0., 0.), -target, -.5 * target, target, (30., 70.)))
        height = np.array((100., -100., 100., -100., 100.))
        mapped = p + target
        source = np.column_stack((height, p))
        expected = np.column_stack((height, mapped))
        grade = prepare(Settings(adaptance=AdaptanceSettings(targets=(tuple(target),) * 4)))
        np.testing.assert_allclose(grade._adaptance(source), expected, atol=1.e-14)
        np.testing.assert_allclose(grade._adaptance(expected, inverse=True), source, atol=1.e-14)

    def test_tonal_stop_limits_at_half_influence(self):
        height = np.array((100., -100.))
        knee = abs(height) * 35. / (75. * 9.)
        zeros = np.zeros_like(knee)
        source = np.column_stack((height, knee, zeros))
        for stops in (-4., 4.):
            with self.subTest(stops=stops):
                settings = AppearanceSettings(highlight_chroma=stops, tone_crossover=.5)
                expected = np.column_stack((height, knee * np.exp2(stops / 2.), zeros))
                actual = prepare(Settings(appearance=settings))._appearance_gain(source, settings)
                np.testing.assert_allclose(actual, expected, rtol=2.e-14)
                stage = reference.Model(reference.Settings(appearance=asdict(settings))).appearance_stage
                restored = stage.inverse_state(reference_state(actual))
                np.testing.assert_allclose(restored.q, reference_state(source).q, rtol=2.e-14)

    def test_appearance_contrast_and_inverse_at_saturation_pivot(self):
        picker_pivot = .5
        height = np.array([45., -45., 45., -45., 0., 0.])
        pivot = 45. * ((34.09902169100728 / 75.) * picker_pivot / np.sqrt(1. - picker_pivot**2))
        radius = np.array([pivot / 2., pivot, 2. * pivot, 3. * pivot, 0., 10.])
        zeros = np.zeros_like(radius)
        input_chart = np.column_stack((height, radius, zeros))
        input_state = State(np.column_stack((signed_hk(height, radius), radius, zeros)), height * abs(height))
        for contrast in (.1, .5, 2., 4.):
            with self.subTest(contrast=contrast), np.errstate(divide="raise", invalid="raise", over="raise"):
                settings = AppearanceSettings(saturation_contrast=contrast,
                                              saturation_pivot=picker_pivot)
                expected = np.array([pivot / (1. + contrast), pivot, pivot * (1. + contrast),
                                            pivot * (1. + 2. * contrast), 0., 10. * contrast])
                expected_chart = np.column_stack((height, expected, zeros))
                expected_state = State(np.column_stack((signed_hk(height, expected), expected, zeros)),
                                       input_state.energy)
                stage = reference.Model(reference.Settings(appearance=asdict(settings))).appearance_stage
                np.testing.assert_allclose(stage.apply_state(input_state).q, expected_state.q, rtol=2.e-14)
                np.testing.assert_allclose(stage.inverse_state(expected_state).q, input_state.q, rtol=2.e-14)
                prepared = prepare(Settings(appearance=settings))
                np.testing.assert_allclose(prepared._appearance_gain(input_chart, settings),
                                           expected_chart, rtol=2.e-14)

    def test_certified_ui_hue_edits_are_accepted_by_reference_warp(self):
        chart = prepare()._encode(self.xyz)
        for field, degrees in (("radial_hue_offset", 70.), ("perpendicular_hue_offset", -90.)):
            with self.subTest(field=field):
                settings = project(Warp6Settings(), active_field=field, active_index=0,
                                   requested=degrees)
                if field == "radial_hue_offset":
                    self.assertGreater(settings.radial_hue_offset[0], 0.)
                    self.assertLess(settings.radial_hue_offset[0], degrees)
                    self.assertEqual(settings.perpendicular_hue_offset, (0.,) * 6)
                else:
                    self.assertLess(settings.perpendicular_hue_offset[0], 0.)
                    self.assertGreater(settings.perpendicular_hue_offset[0], degrees)
                    self.assertEqual(settings.radial_hue_offset, (0.,) * 6)
                    self.assertEqual(settings.radial_spread, (0.,) * 6)
                    self.assertEqual(settings.perpendicular_hue_offset[1:], (0.,) * 5)
                    self.assertEqual(settings.perpendicular_spread[1:], (0.,) * 5)
                self.assert_chain_matches(reference.Settings(warp=asdict(settings)),
                                          Settings(warp=settings))
                mapped = apply_state(chart, settings)
                restored = apply_state(mapped, settings, invert=True)
                np.testing.assert_allclose(restored, chart, atol=2.e-6, rtol=2.e-6)

    def test_rgb_limiter_targets_the_working_space(self):
        rgb = np.array(((.3, .15, .1), (-.1, .35, .15), (.1, -.025, .6), (.8, .5, -.1)))
        alpha = np.linspace(0., 1., len(rgb))
        for space, gamut in (
            ("ACEScg", "ap1"), ("Linear Rec.2020", "rec2020"), ("Linear Rec.709", "rec709"),
        ):
            with self.subTest(space=space):
                model = reference.Model(reference.Settings(), space)
                xyz = rgb @ model.rgb_to_xyz.T
                expected = ref_output.output_xyz(xyz, ref_output.OutputSettings(gamut=gamut))
                limited = output_rgb(np.column_stack((rgb, alpha)))
                np.testing.assert_array_equal(limited[:, 3], alpha)
                self.assertTrue(np.all(limited[:, :3] >= 0.))
                np.testing.assert_allclose(limited[:, :3] @ model.rgb_to_xyz.T, expected, atol=1.e-10)

    def test_output_cmy_shoulders_match_with_independent_controls(self):
        rgb = np.array([[-.1, 1., .5], [1., -.2, .3], [1., 1., -.1], [.5, .1, 1.],
                        [2000., 900., 600.], [-1., -.2, 0.]])
        output = OutputSettings(
            cyan_threshold=.25, magenta_threshold=.5, yellow_threshold=.65,
            cyan_limit=1.75, magenta_limit=1.4, yellow_limit=1.6, roll_off=1.7,
        )
        for space, gamut in (
            ("ACEScg", "ap1"), ("Linear Rec.2020", "rec2020"), ("Linear Rec.709", "rec709"),
        ):
            with self.subTest(space=space):
                grade = prepare(Settings(space=space))
                xyz = rgb @ grade.linear.rgb_to_xyz.T
                ref = ref_output.OutputSettings(gamut=gamut, **asdict(output))
                expected = ref_output.output_xyz(xyz, ref)
                hard = ref_output.output_xyz(xyz, ref_output.OutputSettings(gamut=gamut))
                self.assertGreater(np.max(np.abs(expected - hard)), 1.e-6)
                pixels = np.column_stack((rgb, np.linspace(0., 1., len(rgb))))
                limited = output_rgb(pixels, output)
                np.testing.assert_array_equal(limited[:, 3], pixels[:, 3])
                np.testing.assert_allclose(limited[:, :3] @ grade.linear.rgb_to_xyz.T, expected, atol=1.e-10)
