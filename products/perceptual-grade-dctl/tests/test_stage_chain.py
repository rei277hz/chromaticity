"""Numerical contracts for the production Resolve stages."""
import unittest

import numpy as np
from color_tools.perceptual_grade_reference.grading import Tone, ToneSettings
from color_tools.perceptual_grade_reference.model import rgb_matrix
from tests.support import cone_reference as cone
from tests.support import dctl_reference as reference
from tests.support import oracle


def chart(wire):
    appearance = cone.enter(wire)
    return np.column_stack((appearance.ja, appearance.q[:, 1:]))


def polar(ja, chroma, degrees):
    angle = np.deg2rad(degrees)
    return cone.pack(ja, chroma * np.cos(angle), chroma * np.sin(angle)).astype("f4")


class StageChainTests(unittest.TestCase):
    def assert_wire_close(self, actual, expected):
        error = np.max(np.abs(actual - expected), axis=-1)
        np.testing.assert_array_less(error, reference.tolerance(expected))

    def test_reset_passes_cone_wire_exactly(self):
        wire = np.array([[0., -0., 0.], [390., -390., 150.], [-1., -2., -3.]], dtype="f4")
        for stage in ("warp6", "tone_stage", "adaptation", "appearance"):
            for direction in (0, 1):
                with self.subTest(stage=stage, direction=direction):
                    result = oracle.run(stage, wire, {"direction": direction})
                    np.testing.assert_array_equal(result.view("u4"), wire.view("u4"))

    def test_warp_maps_six_anchor_axes_and_linearly_interpolates(self):
        controls = {
            "exposureStops": (-.3, .2, -.1, .35, -.2, .1),
            "exposureBend": (.35, .5, .6, .85, 1., .42),
            "radialSpread": (-15, 10, 5, -8, 12, -4),
            "radialHueOffset": (4, -3, 2, -4, 3, -2),
            "perpendicularSpread": (8, -12, 6, 10, -5, 4),
            "perpendicularHueOffset": (-2, 3, -4, 2, -3, 4),
        }
        settings = {f"{name}{angle}": value for name, values in controls.items()
                    for angle, value in zip(range(30, 360, 60), values)}
        # Sample each anchor and three interior points in every sector, including the 330 -> 30 seam.
        angles = np.arange(0., 360., 15.)
        wire = polar(np.resize([15., -15., 0.], len(angles)), 24., angles)
        result = oracle.run("warp6", wire, settings)
        self.assert_wire_close(result, reference.warp6(wire, settings))
        self.assert_wire_close(oracle.run("warp6", result, dict(settings, direction=1)), wire)

        # At hue zero, the 30-degree anchor contributes half its matrix between
        # the 330 and 30 degree anchors.
        angles = np.array([359.99, 0., .01, 30., 330.])
        wire = polar(20., 12., angles)
        settings = dict(radialSpread30=100., exposureStops30=.5, exposureStops330=-.5)
        graded = oracle.run("warp6", wire, settings)
        self.assert_wire_close(graded, reference.warp6(wire, settings))
        self.assert_wire_close(oracle.run("warp6", graded, dict(settings, direction=1)), wire)
        result = chart(graded)
        original = chart(wire)
        # The radial direction at 30 degrees projects onto hue zero with cos(30).
        expected_zero = np.array([original[1, 0], 12. * 1.375, 12. * .5 * np.cos(np.deg2rad(30.))
                                  * np.sin(np.deg2rad(30.))])
        np.testing.assert_allclose(result[1], expected_zero, rtol=3.e-4, atol=5.e-4)
        weight = 12. ** 2 / (12. ** 2 + (.25 * 20.) ** 2)
        np.testing.assert_allclose(result[3, 1:], 2. * np.exp2(.5 * weight) * original[3, 1:], rtol=3.e-4, atol=5.e-4)
        np.testing.assert_allclose(result[4], np.exp2(-.5 * weight) * original[4], rtol=3.e-4, atol=5.e-4)

    def test_warp_exposure_preserves_neutral_wire_exactly(self):
        wire = np.array([[0., -0., 0.], [1., 1., 1.], [-3., -3., -3.], [390., 390., 390.]], dtype="f4")
        all_stops = {f"exposureStops{angle}": .5 for angle in range(30, 360, 60)}
        for controls in (dict(exposureStops30=.5, exposureBend30=.35), all_stops):
            for direction in (0, 1):
                with self.subTest(controls=controls, direction=direction):
                    result = oracle.run("warp6", wire, dict(controls, direction=direction))
                    np.testing.assert_array_equal(result.view("u4"), wire.view("u4"))

    def test_warp_exposure_uses_pre_warp_saturation_and_signed_lightness(self):
        heights = np.array([20., -20., 20., 0.])
        # At half, equal and twice the pivot, the quadratic weight is 1/5, 1/2
        # and 4/5. At zero lightness, a chromatic sample gets full exposure.
        weights = np.array([.2, .5, .8, 1.])
        for half in (.05, .25, 1.):
            chroma = np.array([10. * half, 20. * half, 40. * half, 10.])
            wire = polar(heights, chroma, 30.)
            for stops in (-.5, .5):
                with self.subTest(half=half, stops=stops):
                    # Doubling source C at 30 degrees must preserve the weight above.
                    settings = dict(exposureStops30=stops, radialSpread30=100., halfInfluenceSaturation=half)
                    gain = np.exp2(stops * weights)
                    expected = polar(heights * gain, 2. * chroma * gain, 30.)
                    result = oracle.run("warp6", wire, settings)
                    self.assert_wire_close(result, expected)
                    inverse = dict(settings, direction=1)
                    self.assert_wire_close(oracle.run("warp6", result, inverse), wire)
                    self.assert_wire_close(reference.warp6(result, inverse), wire)

    def test_bend_shapes_middle_saturation_without_clamping(self):
        heights = np.array([20., -20., 20., -20., 0.])
        chroma = np.array([10., 10., 20., 20., 10.])
        wire = polar(heights, chroma, 30.)
        for bend, at_half, at_one in ((.35, .8 + 1.2 * 100 * 49 / 149**2, 16/17 + 1.2 * 400 * 49 / 449**2),
                                      (.50, .8, 16/17), (1., .16, -1/17)):
            with self.subTest(bend=bend):
                settings = dict(exposureBend30=bend)
                np.testing.assert_array_equal(oracle.run("warp6", wire, settings).view("u4"), wire.view("u4"))
                settings.update(exposureStops30=.5, radialSpread30=100.)
                gain = np.exp2(.5 * np.array([at_half, at_half, at_one, at_one, 1.]))
                expected = polar(heights * gain, 2. * chroma * gain, 30.)
                result = oracle.run("warp6", wire, settings)
                self.assert_wire_close(result, expected)
                self.assert_wire_close(oracle.run("warp6", result, dict(settings, direction=1)), wire)

    def test_bend_and_stops_interpolate_independently_across_seam(self):
        wire = polar(20., 10., np.array([0.]))
        controls = dict(exposureBend330=.35, exposureBend30=.65, exposureStops330=-.5, exposureStops30=.5)
        self.assert_wire_close(oracle.run("warp6", wire, controls), wire)
        # At hue 0° the interpolated bend resets to .5, even with different stops.
        controls.update(exposureStops330=.25)
        gain = np.exp2(.8 * .375)
        expected = polar(20. * gain, 10. * gain, np.array([0.]))
        self.assert_wire_close(oracle.run("warp6", wire, controls), expected)

    def test_warp_interpolates_exposure_stops_between_hues(self):
        wire = polar(20., 10., np.array([0.]))
        settings = dict(exposureStops330=-.25, exposureStops30=.5)
        # Hue zero is halfway between the 330 and 30 degree anchors. The
        # saturation weight is 0.8, so the stop value is 0.125 before weighting.
        gain = np.exp2(.8 * .125)
        expected = polar(20. * gain, 10. * gain, np.array([0.]))
        result = oracle.run("warp6", wire, settings)
        self.assert_wire_close(result, expected)
        self.assert_wire_close(result, reference.warp6(wire, settings))

    def test_warp_inverse_handles_wide_sectors_and_slider_extremes(self):
        angles = np.r_[0., 5., 30., 55., 60., 130., 245., 330., 359.9]
        wire = polar(np.resize([12., -12., 0.], len(angles)), 8., angles)
        # The first sector spans 182 degrees, so endpoint cross products alone
        # cannot bracket the inverse. The other presets cross the +/-180 cut.
        for offsets, stops, spread in (((-61, 61, 37, 13, -11, -36), 0., 0.),
                                       ((90,) * 6, .5, 150.), ((-90,) * 6, -.5, -95.)):
            settings = {f"{axis}HueOffset{angle}": value for axis in ("radial", "perpendicular")
                        for angle, value in zip(range(30, 360, 60), offsets)}
            settings.update({f"{axis}Spread{angle}": spread for axis in ("radial", "perpendicular")
                             for angle in range(30, 360, 60)})
            settings.update({f"exposureStops{angle}": stops for angle in range(30, 360, 60)})
            with self.subTest(offsets=offsets):
                result = oracle.run("warp6", wire, settings)
                self.assert_wire_close(result, reference.warp6(wire, settings))
                inverse = dict(settings, direction=1)
                self.assert_wire_close(oracle.run("warp6", result, inverse), wire)
                self.assert_wire_close(reference.warp6(result, inverse), wire)

    def test_singular_and_folded_warp_maps_reach_export_diagnostic(self):
        wire = cone.pack([0., 35.], [0., 6.], [0., 4.])
        marker = np.tile([400., 0., 400.], (2, 1))
        # Six advances of 120 degrees wind twice around the opponent plane.
        double_turn = {}
        for angle, offset in zip(range(30, 360, 60), (-30, 30, 90, 150, -150, -90)):
            double_turn[f"radialHueOffset{angle}"] = offset
            double_turn[f"perpendicularHueOffset{angle}"] = np.clip(offset, -90, 90)
            double_turn[f"perpendicularSpread{angle}"] = -80.
        # Two adjacent rotation matrices cancel at their shared midpoint.
        singular_middle = {f"{axis}HueOffset{angle}": offset for axis in ("radial", "perpendicular")
                           for angle, offset in zip(range(30, 360, 60), (90, -90, -54, -18, 18, 54))}
        # 90 -> 150 advances two degrees overall but has a negative derivative at its midpoint.
        folded_middle = {f"{axis}HueOffset{angle}": offset for axis in ("radial", "perpendicular")
                         for angle, offset in zip(range(30, 360, 60), (-12, 0, -58, -46, -34, -22))}
        # A -57 degree rotation leaves adjacent endpoints ordered but folds the
        # angle inside the 330 -> 30 sector.
        for settings in (dict(radialSpread30=-100.), dict(radialHueOffset30=180.), singular_middle,
                         dict(radialHueOffset30=-57, perpendicularHueOffset30=-57), folded_middle, double_turn):
            for direction in (0, 1):
                with self.subTest(settings=settings, direction=direction):
                    result = oracle.run("warp6", wire, dict(settings, direction=direction))
                    np.testing.assert_array_equal(result, marker)
        for stage in ("tone_stage", "adaptation", "appearance"):
            result = oracle.run(stage, result)
            np.testing.assert_array_equal(result, marker)
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        np.testing.assert_allclose(oracle.run("output", result, x=60), np.tile(magenta, (2, 1)), rtol=1e-6)

    def test_warp_rejects_settings_just_outside_slider_limits(self):
        wire = polar(20., np.array([0., 12.]), np.array([30., 75.]))
        marker = np.tile([400., 0., 400.], (len(wire), 1))
        # Uniform gain and rotation are invertible, isolating the slider bounds.
        for fields, bound in ((("exposureStops",), .501),
                              (("perpendicularHueOffset", "radialHueOffset"), 90.1)):
            for value in (bound, -bound):
                settings = {f"{field}{angle}": value for field in fields for angle in range(30, 360, 60)}
                for direction in (0, 1):
                    with self.subTest(fields=fields, value=value, direction=direction):
                        result = oracle.run("warp6", wire, dict(settings, direction=direction))
                        np.testing.assert_array_equal(result, marker)
        for field, values in (("exposureBend", (.349, 1.001, np.nan, np.inf)),
                              ("radialSpread", (-100.1, 150.1)),
                              ("perpendicularSpread", (-95.1, 150.1))):
            for value in values:
                with self.subTest(field=field, value=value):
                    np.testing.assert_array_equal(oracle.run("warp6", wire, {field + "30": value}), marker)
        for half in (.049, 1.001, float("nan")):
            for direction in (0, 1):
                with self.subTest(half=half, direction=direction):
                    result = oracle.run("warp6", wire, dict(halfInfluenceSaturation=half, direction=direction))
                    np.testing.assert_array_equal(result, marker)

    def test_tone_matches_signed_reference_in_both_directions(self):
        wire = cone.pack([0., -25., 50., 180.], [0., 3., 40., -7.], [0., 12., -3., 40.])
        for direction in (0, 1):
            settings = dict(blackCompression=.6, remapFit=2, inputMidtones=25., 
                            peakNits=2, direction=direction)
            self.assert_wire_close(oracle.run("tone_stage", wire, settings),
                                   reference.apply("tone_stage", wire, settings))

    def test_tone_black_compression_upper_limit(self):
        wire = cone.pack([3., -15., 50., 180.], [0., 3., 40., -7.], [0., 12., -3., 40.])
        settings = dict(blackCompression=10.)
        result = oracle.run("tone_stage", wire, settings)
        self.assert_wire_close(result, reference.apply("tone_stage", wire, settings))
        self.assert_wire_close(oracle.run("tone_stage", result, dict(settings, direction=1)), wire)
        marker = np.tile([400., 0., 400.], (len(wire), 1))
        for direction in (0, 1):
            settings = dict(blackCompression=10.001, direction=direction)
            np.testing.assert_array_equal(oracle.run("tone_stage", wire, settings), marker)

    def test_adaptation_linearly_interpolates_tonal_targets_with_signed_height(self):
        targets = np.array([[0., 0.], [4., -1.], [-2., 5.], [1., 3.], [3., -4.]])
        controls = {f"tone{row}Adaptance{axis}": value
                    for row, target in zip("SMWH", targets[1:]) for axis, value in zip("AB", target)}
        for index, peak in enumerate(reference.PEAKS):
            knots = 100. * Tone(ToneSettings(peak_nits=peak)).target
            # A quarter of each interval distinguishes a linear blend from smootherstep.
            heights = np.r_[knots, knots[:-1] + .25 * np.diff(knots), 1.1 * knots[-1]]
            heights = np.r_[heights, -heights]
            wire = cone.pack(heights, 0., 0.).astype("f4")
            settings = dict(controls, peakNits=index)
            expected_ab = [np.interp(abs(heights), knots, axis) for axis in targets.T]
            result = oracle.run("adaptation", wire, settings)
            np.testing.assert_allclose(chart(result), np.column_stack((heights, *expected_ab)), atol=3e-4)
            self.assert_wire_close(oracle.run("adaptation", result, dict(settings, direction=1)), wire)

        # Include chromatic samples at both half-influence limits.
        knots = 100. * Tone(ToneSettings()).target[1:]
        wire = cone.pack(knots, 20., 15.)
        for half in (.05, 1.):
            for direction in (0, 1):
                settings = dict(controls, halfInfluenceSaturation=half, direction=direction)
                self.assert_wire_close(oracle.run("adaptation", wire, settings),
                                       reference.apply("adaptation", wire, settings))

    def test_appearance_contrast_preserves_pivot(self):
        pivot = .5
        chroma_at_pivot = 20.
        height = chroma_at_pivot * np.sqrt(1. - pivot ** 2) / ((34.09902169100728 / 75.) * pivot)
        chroma = np.array([0., 10., 20., 40.])
        wire = polar(height, chroma, 25.)
        for gain in (.1, 1., 4.):
            settings = dict(saturationContrast=gain, saturationPivot=pivot)
            result = oracle.run("appearance", wire, settings)
            below = 10. / (gain * .5 + .5)
            expected_c = np.array([0., below, 20., 20. + 20. * gain])
            actual = chart(result)
            np.testing.assert_allclose(actual[:, 0], height, rtol=3e-5)
            np.testing.assert_allclose(actual[:, 1], expected_c * np.cos(np.deg2rad(25.)), atol=5e-4)
            np.testing.assert_allclose(actual[:, 2], expected_c * np.sin(np.deg2rad(25.)), atol=5e-4)
            self.assert_wire_close(oracle.run("appearance", result, dict(settings, direction=1)), wire)

    def test_appearance_zero_lightness_and_tonal_chroma(self):
        wire = polar(np.array([0., -20., 45., 100.]), np.array([20., 15., 10., 30.]), 50.)
        for pivot in (.01, .99):
            controls = dict(saturationContrast=2., saturationPivot=pivot)
            intermediate = oracle.run("appearance", wire, controls)
            actual = chart(intermediate)
            self.assertAlmostEqual(np.linalg.norm(actual[0, 1:]), 40., places=3)
            tonal = dict(shadowChroma=-1.2, highlightChroma=1.5, toneCrossover=.45)
            result = oracle.run("appearance", wire, controls | tonal)
            self.assert_wire_close(result, reference.apply("appearance", intermediate, tonal))
            self.assert_wire_close(oracle.run("appearance", result,
                                             dict(controls, **tonal, direction=1)), wire)

    def test_tonal_gain_interpolates_in_stops_at_half_weight(self):
        height = 100.
        chroma = height * 35. / (75. * 9.)
        wire = polar(height, chroma, 30.)
        for stops in (-2., 2.):
            controls = dict(highlightChroma=stops)
            result = oracle.run("appearance", wire, controls)
            self.assert_wire_close(result, polar(height, chroma * np.exp2(stops / 2.), 30.))
            self.assert_wire_close(oracle.run("appearance", result, dict(controls, direction=1)), wire)

    def test_appearance_crossover_width(self):
        wire = polar(np.array([-30., 40., 50.]), 18., 35.)
        tonal = dict(shadowChroma=-1., highlightChroma=1., toneCrossover=.4)
        default = oracle.run("appearance", wire, tonal)
        chromas = []
        for width in (.25, 1., 2.):
            settings = dict(tonal, toneCrossoverWidth=width)
            result = oracle.run("appearance", wire, settings)
            self.assert_wire_close(result, reference.apply("appearance", wire, settings))
            self.assert_wire_close(result[1:2], wire[1:2])
            self.assert_wire_close(oracle.run("appearance", result,
                                             dict(settings, direction=1)), wire)
            chromas.append(np.linalg.norm(chart(result)[:, 1:], axis=-1))
            if width == 1.:
                np.testing.assert_array_equal(result, default)
        self.assertTrue(np.all(np.diff(chromas, axis=0)[:, 0] > 0.))
        self.assertTrue(np.all(np.diff(chromas, axis=0)[:, 2] < 0.))

        marker = np.tile([400., 0., 400.], (len(wire), 1))
        for width in (.24, 2.01, float("nan")):
            np.testing.assert_array_equal(oracle.run("appearance", wire,
                                                    {"toneCrossoverWidth": width}), marker)

    def test_active_chain_can_be_undone_before_xyz_output(self):
        xyz = np.array([[.25, .18, .04], [2., 1., .8], [-.09, -.07, -.04], [.14, .3, .7]], dtype="f4")
        linear = oracle.run("linear_new", xyz, {"globalExposure": .5})
        wire = oracle.run("input_new", linear)
        self.assert_wire_close(linear, xyz * np.sqrt(2.))
        self.assert_wire_close(wire, cone.from_xyz(linear))
        stages = (
            ("warp6", dict(radialSpread90=30., radialHueOffset150=8,
                            perpendicularSpread330=-20., perpendicularHueOffset30=4.,
                            exposureStops270=.4, exposureBend270=.85)),
            ("tone_stage", dict(blackCompression=.3, inputMidtones=30., peakNits=2)),
            ("adaptation", dict(toneSAdaptanceA=2., toneMAdaptanceB=-2., toneWAdaptanceA=3., peakNits=2)),
            ("appearance", dict(saturationContrast=1.25, saturationPivot=.4,
                                  highlightChroma=.5)),
        )
        current = wire
        for stage, settings in stages:
            graded = oracle.run(stage, current, settings)
            self.assertGreater(np.max(abs(graded - current)), .001, stage)
            current = graded
        output_settings = dict(limitToGamut=0)
        graded_wire = current.copy()
        output_xyz = oracle.run("output", current, output_settings)
        current = oracle.run("output", output_xyz, dict(output_settings, direction=1))
        for stage, settings in reversed(stages):
            current = oracle.run(stage, current, dict(settings, direction=1))
        self.assert_wire_close(current, wire)
        np.testing.assert_allclose(
            oracle.run("output", graded_wire, output_settings), output_xyz,
            rtol=1.e-6, atol=1.e-6)

    def test_unlimited_output_round_trips_signed_and_saturated_colors(self):
        heights = np.array([2., 23., 25., 28., 90., 290., 300., 315., 1010., 1150.])
        heights = np.concatenate([heights, -heights])
        radius = abs(heights) * .8
        wire = cone.response(heights, radius, 0.).astype("f4")
        saturated = polar(np.array([20., -20., 10., -10.]), np.array([60., 60., 100., 100.]),
                          np.array([40., 80., 220., 280.]))
        stage = "output"
        for samples in (wire, saturated):
            settings = dict(limitToGamut=0)
            xyz = oracle.run(stage, samples, settings)
            self.assert_wire_close(xyz, reference.apply(stage, samples, settings))
            inverse = dict(settings, direction=1)
            restored = oracle.run(stage, xyz, inverse)
            self.assert_wire_close(restored, reference.apply(stage, xyz, inverse))
            self.assert_wire_close(restored, samples)

    def test_output_reverses_interior_colors_in_all_gamuts(self):
        for gamut in range(3):
            with self.subTest(gamut=gamut):
                settings = dict(outputGamut=gamut)
                height = .85 * cone.CUBE_WHITE_J
                radius = .9 * height * cone.capacity_saturation(height, 1., 0., gamut)
                wire = cone.response([height], [radius], [0.])
                xyz = oracle.run("output", wire, settings)
                self.assert_wire_close(xyz, cone.to_xyz(wire))
                rgb = xyz @ cone.output_gamut_matrix(gamut).T
                self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)))
                inverse = dict(settings, direction=1)
                restored = oracle.run("output", xyz, inverse)
                self.assert_wire_close(restored, reference.apply("output", xyz, inverse))
                self.assert_wire_close(restored, wire)
