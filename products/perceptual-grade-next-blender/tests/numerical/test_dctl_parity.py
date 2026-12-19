"""Compare the released XYZ DCTL chain with the reference and Blender Grade kernels."""

from dataclasses import asdict, replace
import unittest

import numpy as np

from color_tools.kernel import (
    AdaptanceSettings, AppearanceSettings, LinearSettings, OutputSettings,
    Settings, ToneSettings, Warp6Settings, prepare,
)
from color_tools.kernel.warp6 import project
from color_tools.perceptual_grade_reference import model as reference
from color_tools.perceptual_grade_reference.responses import State, signed_hk
from tests.support import cone_reference, dctl_reference, oracle
from tests.support.dctl import STAGES


def warp_controls(warp):
    return {
        f"{control}{angle}": value
        for control, values in (
            ("exposureStops", warp.exposure_stops),
            ("radialSpread", warp.radial_spread),
            ("radialHueOffset", warp.radial_hue_offset),
            ("perpendicularSpread", warp.perpendicular_spread),
            ("perpendicularHueOffset", warp.perpendicular_hue_offset),
        )
        for angle, value in zip(range(30, 360, 60), values)
    } | {"halfInfluenceSaturation": warp.half_influence_saturation}


def active_grade(width):
    linear = LinearSettings(exposure=.3, source_xy=(.34567, .3585),
                            balance=(.08, -.12), spread=(5., -4.), heading=(3., -2.))
    warp = Warp6Settings(
        exposure_stops=(-.3, .2, -.1, .35, -.2, .1),
        half_influence_saturation=.4,
        radial_spread=(-15., 10., 5., -8., 12., -4.),
        radial_hue_offset=(4., -3., 2., -4., 3., -2.),
        perpendicular_spread=(8., -12., 6., 10., -5., 4.),
        perpendicular_hue_offset=(-2., 3., -4., 2., -3., 4.),
    )
    tone = ToneSettings(input_nits=(2., 32., 1400.), peak_nits=2000,
                        black_compression_nits=10., fit=1)
    adaptance = AdaptanceSettings(targets=((1., -1.), (2., .5), (-1., 1.), (.7, -2.)),
                                  half_influence_saturation=.37)
    appearance = AppearanceSettings(saturation_contrast=1.4, saturation_pivot=.35,
                                    shadow_chroma=.85, highlight_chroma=-.6,
                                    tone_crossover=.55, tone_crossover_width=width)

    controls = {
        "linear_new": dict(srcWhite=3, globalExposure=.3, le=.08, be=-.12,
                           ls=5., bs=-4., la=3., ba=-2.),
        "warp6": warp_controls(warp),
        "tone_stage": dict(inputShadows=2., inputMidtones=32., inputHighlights=1400.,
                           remapFit=1, blackCompression=10., peakNits=2),
        "adaptation": {
            **{f"tone{row}Adaptance{axis}": value for row, target in zip("SMWH", adaptance.targets)
               for axis, value in zip("AB", target)},
            "peakNits": 2, "halfInfluenceSaturation": .37,
        },
        "appearance": dict(saturationContrast=1.4, saturationPivot=.35,
                           shadowChroma=.85, highlightChroma=-.6, toneCrossover=.55,
                           toneCrossoverWidth=width),
    }
    blender = Settings(linear=linear, warp=warp, tone=tone, adaptance=adaptance,
                       appearance=appearance)
    ref = reference.Settings(
        linear=reference.LinearSettings(**asdict(linear)), warp=asdict(warp), tone=asdict(tone),
        adaptance=asdict(adaptance), appearance=asdict(appearance),
    )
    return controls, ref, blender


class DctlParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Sweep dark, midtone and bright surfaces with the same chromaticities,
        # then probe mixed-sign XYZ and positive/negative HDR beyond 1024.
        rgb = np.asarray(((.02, .12, .85), (.7, .05, .13), (.14, .8, .03),
                          (.25, .23, .21), (.5, .15, .55), (.9, .8, .12)))
        xyz = rgb @ reference.rgb_matrix("Linear Rec.709").T
        cls.xyz = np.vstack([xyz * gain for gain in (.01, .12, .5, 1., 4., 10.)] + [
            ((0., 0., 0.), (-.1, .2, .05), (-.2, -.1, -.35),
             (.8, -.3, 1.1), (2500., 2000., 1700.), (-2000., -1450., -2400.)),
            # Negative J_A with positive H must remain signed with the limiter off.
            cone_reference.to_xyz(cone_reference.response(-10., 30., 0.)),
        ]).astype(np.float32)

    def assert_chain_matches(self, controls, ref, blender):
        ref = replace(ref, output=replace(ref.output, limit_to_gamut=False))
        blender = replace(blender, output=OutputSettings(limit_to_gamut=False))
        wire = self.xyz
        for stage in STAGES:
            if stage != "output":
                wire = oracle.run(stage, wire, controls.get(stage))

        with np.errstate(divide="raise", invalid="raise"):
            expected_xyz = reference.Model(ref).forward_xyz(self.xyz)
        output_controls = dict(controls.get("output", {}), limitToGamut=0)
        output_xyz = oracle.run("output", wire, output_controls)
        self.assert_wire_close("output", output_xyz, expected_xyz)
        for space in ("Linear Rec.709", "Linear Rec.2020", "ACEScg"):
            working = reference.Model(ref, space)
            rgb = self.xyz @ working.xyz_to_rgb.T
            alpha = np.linspace(0., 1., len(rgb))
            result = prepare(replace(blender, space=space)).forward_rgb(np.column_stack((rgb, alpha)))
            np.testing.assert_array_equal(result[:, 3], alpha)
            self.assert_wire_close(space, result[:, :3] @ working.rgb_to_xyz.T, expected_xyz)
        return output_xyz

    def assert_wire_close(self, name, result, expected):
        with self.subTest(model=name):
            tolerance = dctl_reference.tolerance(expected)
            error = np.max(abs(result - expected), axis=1)
            worst = np.argmax(error / tolerance)
            self.assertTrue(np.all(error <= tolerance),
                            (worst, expected[worst], result[worst], tolerance[worst]))

    def test_default_chain_matches_signed_xyz(self):
        self.assert_chain_matches({}, reference.Settings(), Settings())

    def test_adaptance_uses_the_tone_peak(self):
        adaptance = reference.AdaptanceSettings(
            targets=((0., 0.), (8., -3.), (-4., 7.), (5., 2.)),
            half_influence_saturation=.4,
        )
        heights = np.array([-700., -240., -90., -25., 25., 90., 240., 700.])
        wire = cone_reference.pack(
            heights, np.full_like(heights, 18.), np.full_like(heights, -11.),
        ).astype(np.float32)
        controls = {
            "halfInfluenceSaturation": adaptance.half_influence_saturation,
            **{f"tone{row}Adaptance{axis}": value
               for row, target in zip("SMWH", adaptance.targets)
               for axis, value in zip("AB", target)},
        }

        state = cone_reference.enter(wire)
        source = State(state.q, state.ja * abs(state.ja))
        for index, peak in enumerate(dctl_reference.PEAKS):
            with self.subTest(peak=peak):
                tone = reference.ToneStageSettings(peak_nits=peak)
                grade = reference.Model(reference.Settings(tone=tone, adaptance=adaptance))
                mapped = grade.adaptance_stage.apply_state(source)
                expected = cone_reference.pack(mapped.ja, mapped.q[:, 1], mapped.q[:, 2])
                actual = oracle.run("adaptation", wire, dict(controls, peakNits=index))
                self.assert_wire_close("adaptation", actual, expected)

    def test_full_grade_at_both_width_limits_and_default(self):
        previous = None
        for width in (.25, 1., 2.):
            with self.subTest(width=width):
                result = self.assert_chain_matches(*active_grade(width))
                if previous is not None:
                    self.assertGreater(np.max(abs(result - previous)), .01)
                previous = result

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

        controls = dict(inputShadows=12., inputMidtones=202.4, inputHighlights=203.6, remapFit=1)
        wire = cone_reference.pack(*chart.T)
        graded = oracle.run("tone_stage", wire, controls)
        np.testing.assert_allclose(graded, cone_reference.pack(*mapped.T), atol=3.e-4, rtol=3.e-5)
        restored = oracle.run("tone_stage", graded, dict(controls, direction=1))
        np.testing.assert_allclose(restored, wire, atol=3.e-4, rtol=3.e-5)

    def test_adaptance_finite_tint_and_inverse_on_both_lightness_signs(self):
        target = np.array((30., -40.))
        p = np.array(((0., 0.), -target, -.5 * target, target, (30., 70.)))
        height = np.array((100., -100., 100., -100., 100.))
        reach = .05 * abs(height)
        tint_squared = target @ target
        weight = ((reach**2 + 1.25 * tint_squared)
                  / (reach**2 + tint_squared + np.sum((p + .5 * target)**2, axis=1)))
        mapped = p + weight[:, None] * target
        source_wire = cone_reference.pack(height, *p.T)
        mapped_wire = cone_reference.pack(height, *mapped.T)
        controls = {f"tone{row}Adaptance{axis}": value
                    for row in "SMWH" for axis, value in zip("AB", target)}
        controls["halfInfluenceSaturation"] = .05
        np.testing.assert_allclose(oracle.run("adaptation", source_wire, controls),
                                   mapped_wire, atol=2.e-5, rtol=2.e-5)
        np.testing.assert_allclose(oracle.run("adaptation", mapped_wire, dict(controls, direction=1)),
                                   source_wire, atol=2.e-5, rtol=2.e-5)

    def test_tonal_stop_limits_at_half_influence(self):
        height = np.array((100., -100.))
        knee = abs(height) * 35. / (75. * 9.)
        zeros = np.zeros_like(knee)
        source_wire = cone_reference.pack(height, knee, zeros)
        for stops in (-4., 4.):
            with self.subTest(stops=stops):
                controls = dict(highlightChroma=stops, toneCrossover=.5)
                mapped_wire = cone_reference.pack(height, knee * np.exp2(stops / 2.), zeros)
                np.testing.assert_allclose(oracle.run("appearance", source_wire, controls),
                                           mapped_wire, atol=2.e-5, rtol=2.e-5)
                np.testing.assert_allclose(oracle.run("appearance", mapped_wire, dict(controls, direction=1)),
                                           source_wire, atol=2.e-5, rtol=2.e-5)

    def test_appearance_contrast_and_inverse_at_saturation_pivot(self):
        picker_pivot = .5
        height = np.array([45., -45., 45., -45., 0., 0.])
        pivot = 45. * ((34.09902169100728 / 75.) * picker_pivot / np.sqrt(1. - picker_pivot**2))
        radius = np.array([pivot / 2., pivot, 2. * pivot, 3. * pivot, 0., 10.])
        zeros = np.zeros_like(radius)
        input_chart = np.column_stack((height, radius, zeros))
        input_state = State(np.column_stack((signed_hk(height, radius), radius, zeros)), height * abs(height))
        input_wire = cone_reference.pack(height, radius, zeros)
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

                controls = dict(saturationContrast=contrast, saturationPivot=picker_pivot)
                expected_wire = cone_reference.pack(height, expected, zeros)
                np.testing.assert_allclose(oracle.run("appearance", input_wire, controls),
                                           expected_wire, atol=2.e-5, rtol=2.e-5)
                np.testing.assert_allclose(oracle.run("appearance", expected_wire, dict(controls, direction=1)),
                                           input_wire, atol=2.e-5, rtol=2.e-5)

    def test_certified_ui_hue_edits_are_accepted_by_shipping_warp(self):
        wire = oracle.run("input_new", self.xyz)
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
                controls = warp_controls(settings)
                self.assert_chain_matches({"warp6": controls}, reference.Settings(warp=asdict(settings)),
                                          Settings(warp=settings))
                mapped = oracle.run("warp6", wire, controls)
                restored = oracle.run("warp6", mapped, dict(controls, direction=1))
                tolerance = np.maximum(1.e-7, 1.e-3 * np.max(abs(wire), axis=1))
                np.testing.assert_array_less(np.max(abs(restored - wire), axis=1), tolerance)

    def test_horizontal_limiter_targets_the_working_space(self):
        rgb = np.array(((.3, .15, .1), (-.1, .35, .15), (.1, -.025, .6), (.8, .5, -.1)))
        alpha = np.linspace(0., 1., len(rgb))
        for index, (space, gamut) in enumerate((
            ("ACEScg", "ap1"), ("Linear Rec.2020", "rec2020"), ("Linear Rec.709", "rec709"),
        )):
            with self.subTest(space=space):
                model = reference.Model(reference.Settings(output=dict(gamut=gamut)), space)
                xyz = rgb @ model.rgb_to_xyz.T
                wire = oracle.run("input_new", xyz)
                expected = model.forward_xyz(xyz)
                self.assert_wire_close("output", oracle.run("output", wire, dict(outputGamut=index)), expected)
                limited = prepare(Settings(space=space)).forward_rgb(np.column_stack((rgb, alpha)))
                np.testing.assert_array_equal(limited[:, 3], alpha)
                self.assertTrue(np.all(limited[:, :3] >= 0.))
                self.assert_wire_close(space, limited[:, :3] @ model.rgb_to_xyz.T, expected)

    def test_output_cmy_shoulders_match_with_independent_controls(self):
        heights = np.array((35., 45., 55., 65., 75., 85.))
        angles = np.deg2rad(np.array((15., 75., 135., 195., 255., 315.)))
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        ratios = np.array((.8, 1.1, 1.4, 1.65, 1.85, 1.25))
        output = OutputSettings(
            cyan_threshold=.25, magenta_threshold=.5, yellow_threshold=.65,
            cyan_limit=1.75, magenta_limit=1.4, yellow_limit=1.6, roll_off=1.7,
        )
        for index, (space, gamut) in enumerate((
            ("ACEScg", "ap1"), ("Linear Rec.2020", "rec2020"), ("Linear Rec.709", "rec709"),
        )):
            with self.subTest(space=space):
                capacity = heights * np.array([
                    cone_reference.capacity_saturation(height, *direction, index)
                    for height, direction in zip(heights, directions)
                ])
                wire = cone_reference.response(
                    heights, *(directions * (ratios * capacity)[:, None]).T,
                ).astype(np.float32)
                controls = dict(outputGamut=index, cyanThreshold=.25, magentaThreshold=.5,
                                yellowThreshold=.65, cyanLimit=1.75, magentaLimit=1.4,
                                yellowLimit=1.6, rollOff=1.7)
                ref = reference.OutputSettings(gamut=gamut, **asdict(output))
                expected = reference.output_xyz(wire, ref)
                actual = oracle.run("output", wire, controls)
                self.assert_wire_close("output", actual, expected)
                hard = oracle.run("output", wire, dict(outputGamut=index))
                self.assertGreater(np.max(np.abs(actual - hard)), 1.e-6)
                grade = prepare(Settings(space=space, output=output))
                xyz = cone_reference.to_xyz(wire)
                rgb = xyz @ grade.linear.xyz_to_rgb.T
                pixels = np.column_stack((rgb, np.linspace(0., 1., len(rgb))))
                limited = grade.forward_rgb(pixels)
                np.testing.assert_array_equal(limited[:, 3], pixels[:, 3])
                self.assert_wire_close(space, limited[:, :3] @ grade.linear.rgb_to_xyz.T, expected)
                # Interior samples have a unique inverse, even beyond the input boundary.
                restored = oracle.run("output", actual[:2], dict(controls, direction=1))
                self.assert_wire_close("inverse", restored, wire[:2])
                np.testing.assert_allclose(reference.output_xyz(expected[:2], ref, inverse=True),
                                           wire[:2], atol=1.e-10, rtol=1.e-10)
