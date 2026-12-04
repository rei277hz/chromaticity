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
        for stage in ("warp12", "tone_stage", "adaptation", "appearance"):
            for direction in (0, 1):
                with self.subTest(stage=stage, direction=direction):
                    result = oracle.run(stage, wire, {"direction": direction})
                    np.testing.assert_array_equal(result.view("u4"), wire.view("u4"))

    def test_warp_maps_every_anchor_and_interpolates_incoming_hue(self):
        anchors = np.arange(0, 360, 30)
        offsets = np.array([-4, 10, 0, 6, -7, 2, 8, -9, 0, 4, -5, 6])
        chroma_gain = np.resize([.05, 1., 4., 1.5], 12)
        scale = np.resize([2., 1., 4., .05], 12)
        settings = {}
        for i, hue in enumerate(anchors):
            settings.update({f"hueOffset{hue}": offsets[i], f"chromaGain{hue}": chroma_gain[i],
                             f"scaleGain{hue}": scale[i]})
        # Include the 45 -> 50 degree example and both sides of the wraparound.
        incoming = np.arange(0., 360., 7.5)
        knots = np.append(anchors, 360)
        destination = np.interp(incoming, knots, knots + np.append(offsets, offsets[0]))
        gains = np.interp(incoming, knots, np.append(chroma_gain, chroma_gain[0]))
        scales = np.interp(incoming, knots, np.append(scale, scale[0]))
        radii = 12. * gains * scales
        heights = np.resize([20., -20.], len(incoming))
        wire = polar(heights, 12., incoming)
        result = oracle.run("warp12", wire, settings)
        np.testing.assert_allclose(chart(result), np.column_stack((
            heights * scales, radii * np.cos(np.deg2rad(destination)), radii * np.sin(np.deg2rad(destination))
        )), rtol=3e-4, atol=6e-4)
        self.assert_wire_close(oracle.run("warp12", result, dict(settings, direction=1)), wire)

        example = polar([20.], 12., [45.])
        example_settings = dict(hueOffset30=10, chromaGain30=1., chromaGain60=4.)
        example_result = chart(oracle.run("warp12", example, example_settings))
        self.assertAlmostEqual(np.rad2deg(np.arctan2(example_result[0, 2], example_result[0, 1])), 50., places=4)
        self.assertAlmostEqual(np.hypot(example_result[0, 1], example_result[0, 2]), 30., places=4)

    def test_warp_distinguishes_exact_gray_from_near_gray(self):
        # A uniform rotation crosses the wrap at either end of the hue slider.
        for rotation in (-180, 180):
            settings = {f"hueOffset{h}": rotation for h in range(0, 360, 30)}
            settings.update({f"scaleGain{h}": 2. for h in range(0, 360, 30)})
            gray = np.array([[5., 5., 5.], [-5., -5., -5.]], dtype="f4")
            np.testing.assert_array_equal(oracle.run("warp12", gray, settings), gray)
            near = polar(np.array([20., -20.]), .01, [25., 205.])
            expected = chart(near) * [2., -2., -2.]
            np.testing.assert_allclose(chart(oracle.run("warp12", near, settings)), expected,
                                       rtol=3e-4, atol=3e-4)

    def test_crossed_and_collapsed_sectors_reach_export_diagnostic(self):
        wire = cone.pack([0., 35.], [0., 6.], [0., 4.])
        marker = np.tile([400., 0., 400.], (2, 1))
        for settings in (dict(hueOffset30=30), dict(hueOffset30=31),
                         dict(hueOffset330=30), dict(hueOffset330=31)):
            for direction in (0, 1):
                with self.subTest(settings=settings, direction=direction):
                    result = oracle.run("warp12", wire, dict(settings, direction=direction))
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
            ("warp12", dict(chromaGain30=1.4, hueOffset60=8, scaleGain330=.8)),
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
