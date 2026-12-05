"""Numerical contracts for the seven production Resolve stages."""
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
        settings = dict(radialSpread30=100., exposureStops30=2., exposureStops330=-2.)
        graded = oracle.run("warp6", wire, settings)
        self.assert_wire_close(graded, reference.warp6(wire, settings))
        self.assert_wire_close(oracle.run("warp6", graded, dict(settings, direction=1)), wire)
        result = chart(graded)
        original = chart(wire)
        # The radial direction at 30 degrees projects onto hue zero with cos(30).
        expected_zero = np.array([original[1, 0], 12. * 1.375, 12. * .5 * np.cos(np.deg2rad(30.))
                                  * np.sin(np.deg2rad(30.))])
        np.testing.assert_allclose(result[1], expected_zero, rtol=3.e-4, atol=5.e-4)
        np.testing.assert_allclose(result[3, 1:], 8. * original[3, 1:], rtol=3.e-4, atol=5.e-4)
        np.testing.assert_allclose(result[4], .25 * original[4], rtol=3.e-4, atol=5.e-4)

    def test_warp_exposure_uses_pre_warp_saturation_and_signed_lightness(self):
        # At hue 30 the radial axis doubles C. The inverse needs to undo the
        # matrix before computing the saturation used by the forward exposure.
        settings = dict(exposureStops30=3., radialSpread30=100.)
        saturation = np.array([0., 0., .025, .05, .075, .1, .2])
        heights = np.array([20., -20., 20., -20., 20., -20., 20.])
        radius = abs(heights) * saturation / np.sqrt(1. - saturation ** 2)
        wire = polar(heights, radius, 30.)
        result = oracle.run("warp6", wire, settings)
        t = np.minimum(saturation / .1, 1.)
        fade = t * t * (3. - 2. * t)
        gain = np.exp2(.5 + fade * (3. - .5))
        graded_radius = 2. * radius * gain
        expected = np.column_stack((heights * gain, graded_radius * np.cos(np.pi / 6),
                                    graded_radius * np.sin(np.pi / 6)))
        np.testing.assert_allclose(chart(result), expected, atol=8.e-4, rtol=2.e-4)
        inverse = dict(settings, direction=1)
        self.assert_wire_close(oracle.run("warp6", result, inverse), wire)
        self.assert_wire_close(reference.warp6(result, inverse), wire)

    def test_warp_inverse_handles_wide_sectors_and_slider_extremes(self):
        angles = np.r_[0., 5., 30., 55., 60., 130., 245., 330., 359.9]
        wire = polar(np.resize([12., -12., 0.], len(angles)), 8., angles)
        # The first sector spans 182 degrees, so endpoint cross products alone
        # cannot bracket the inverse. The other presets cross the +/-180 cut.
        for offsets, stops in (((0, 122, 98, 74, 50, 25), 0.), ((180,) * 6, 6.), ((-180,) * 6, -6.)):
            settings = {f"{axis}HueOffset{angle}": value for axis in ("radial", "perpendicular")
                        for angle, value in zip(range(30, 360, 60), offsets)}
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
        double_turn = {f"{axis}HueOffset{angle}": offset for axis in ("radial", "perpendicular")
                       for angle, offset in zip(range(30, 360, 60), (0, 60, 120, 180, -120, -60))}
        # 90 -> 150 advances two degrees overall but has a negative derivative at its midpoint.
        folded_middle = {f"{axis}HueOffset{angle}": offset for axis in ("radial", "perpendicular")
                         for angle, offset in zip(range(30, 360, 60), (-12, 0, -58, -46, -34, -22))}
        # A -57 degree rotation leaves adjacent endpoints ordered but folds the
        # angle inside the 330 -> 30 sector. A 180 degree jump collapses its midpoint.
        for settings in (dict(radialSpread30=-100.), dict(perpendicularSpread270=-100.),
                         dict(radialHueOffset30=180.), dict(radialHueOffset330=180, perpendicularHueOffset330=180),
                         dict(radialHueOffset30=-57, perpendicularHueOffset30=-57), folded_middle, double_turn):
            for direction in (0, 1):
                with self.subTest(settings=settings, direction=direction):
                    result = oracle.run("warp6", wire, dict(settings, direction=direction))
                    np.testing.assert_array_equal(result, marker)
        for stage in ("tone_stage", "adaptation", "appearance"):
            result = oracle.run(stage, result)
            np.testing.assert_array_equal(result, marker)
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        np.testing.assert_allclose(oracle.run("output_new", result, x=60), np.tile(magenta, (2, 1)), rtol=1e-6)

    def test_tone_matches_shipping_tone_operation_and_overlay(self):
        wire = cone.pack([0., -25., 50., 180.], [0., 3., 40., -7.], [0., 12., -3., 40.])
        for direction in (0, 1):
            settings = dict(blackCompression=.6, remapFit=2, inputMidtones=25., inputWhite=180.,
                            peakNits=2, direction=direction)
            for show in (0, 1):
                active = dict(settings, showToneCurve=show)
                coords = dict(x=[8, 24, 45, 80], y=[91, 94, 89, 15], height=100, width=160)
                expected = oracle.run("tone_jc", wire, active, **coords)
                np.testing.assert_array_equal(oracle.run("tone_stage", wire, active, **coords), expected)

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

        # On the tonal anchors the chromatic displacement must match the shipping solver.
        knots = 100. * Tone(ToneSettings()).target[1:]
        wire = cone.pack(knots, 20., 15.)
        for half in (.05, 1.):
            for direction in (0, 1):
                settings = dict(controls, adaptanceHalfSaturation=half, direction=direction)
                self.assert_wire_close(oracle.run("adaptation", wire, settings),
                                       oracle.run("warp", wire, settings))

    def test_appearance_contrast_and_muted_gain_pivot(self):
        pivot = .5
        chroma_at_pivot = 20.
        height = chroma_at_pivot * np.sqrt(1. - pivot ** 2) / ((34.09902169100728 / 75.) * pivot)
        chroma = np.array([0., 10., 20., 40.])
        wire = polar(height, chroma, 25.)
        for gain in (.1, 1., 4.):
            for muted in (.1, 1.5, 4.):
                settings = dict(mutedGain=muted, saturationContrast=gain, saturationPivot=pivot)
                result = oracle.run("appearance", wire, settings)
                below = 10. / (gain * .5 + .5)
                expected_c = muted * np.array([0., below, 20., 20. + 20. * gain])
                actual = chart(result)
                np.testing.assert_allclose(actual[:, 0], height, rtol=3e-5)
                np.testing.assert_allclose(actual[:, 1], expected_c * np.cos(np.deg2rad(25.)), atol=5e-4)
                np.testing.assert_allclose(actual[:, 2], expected_c * np.sin(np.deg2rad(25.)), atol=5e-4)
                self.assert_wire_close(oracle.run("appearance", result, dict(settings, direction=1)), wire)

    def test_appearance_zero_lightness_and_tonal_chroma(self):
        wire = polar(np.array([0., -20., 45., 100.]), np.array([20., 15., 10., 30.]), 50.)
        for pivot in (.01, .99):
            controls = dict(mutedGain=1.5, saturationContrast=2., saturationPivot=pivot)
            intermediate = oracle.run("appearance", wire, controls)
            actual = chart(intermediate)
            self.assertAlmostEqual(np.linalg.norm(actual[0, 1:]), 60., places=3)
            tonal = dict(shadowChroma=-1.2, highlightChroma=1.5, cToneCrossover=.45)
            result = oracle.run("appearance", wire, controls | tonal)
            self.assert_wire_close(result, oracle.run("tone_jc", intermediate, tonal))
            self.assert_wire_close(oracle.run("appearance", result, dict(controls, **tonal, direction=1)), wire)

    def test_active_chain_can_be_undone_before_xyz_output(self):
        xyz = np.array([[.25, .18, .04], [2., 1., .8], [-.09, -.07, -.04], [.14, .3, .7]], dtype="f4")
        linear = oracle.run("linear_new", xyz, {"globalExposure": .5})
        wire = oracle.run("input_new", linear)
        self.assert_wire_close(linear, xyz * np.sqrt(2.))
        self.assert_wire_close(wire, cone.from_xyz(linear))
        stages = (
            ("warp6", dict(radialSpread90=30., radialHueOffset150=8,
                            perpendicularSpread330=-20., perpendicularHueOffset30=4.,
                            exposureStops270=.4)),
            ("tone_stage", dict(blackCompression=.3, inputMidtones=30., peakNits=2)),
            ("adaptation", dict(toneSAdaptanceA=2., toneMAdaptanceB=-2., toneWAdaptanceA=3., peakNits=2)),
            ("appearance", dict(mutedGain=.8, saturationContrast=1.25, saturationPivot=.4, highlightChroma=.5)),
        )
        current = wire
        for stage, settings in stages:
            graded = oracle.run(stage, current, settings)
            self.assertGreater(np.max(abs(graded - current)), .001, stage)
            current = graded
        for stage, settings in reversed(stages):
            current = oracle.run(stage, current, dict(settings, direction=1))
        self.assert_wire_close(current, wire)
        self.assert_wire_close(oracle.run("output_new", current), cone.output(wire))
