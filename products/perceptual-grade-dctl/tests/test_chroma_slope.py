"""Chroma-based Rational Output in signed modCAM16 coordinates."""
import unittest

import numpy as np
from color_tools.perceptual_grade_reference.model import rgb_matrix
from tests.support import cone_reference as cone, dctl_reference as reference, oracle


STAGE = "output_slope_chroma_rational"


class ChromaSlopeTests(unittest.TestCase):
    def assert_close(self, actual, expected):
        ratio = np.max(abs(actual - expected), axis=1) / reference.tolerance(expected)
        worst = np.argmax(ratio)
        self.assertLessEqual(ratio[worst], 1., (worst, actual[worst], expected[worst]))

    def round_trip(self, wire, **controls):
        wire = np.asarray(wire, dtype="f4")
        settings = dict(limitToGamut=0, **controls)
        xyz = oracle.run(STAGE, wire, settings)
        self.assert_close(xyz, reference.apply(STAGE, wire, settings))
        inverse = dict(settings, direction=1)
        restored = oracle.run(STAGE, xyz, inverse)
        self.assert_close(restored, reference.apply(STAGE, xyz, inverse))
        self.assert_close(restored, wire)
        return cone.appearance(cone.from_xyz(xyz))

    def test_width_is_fixed_in_chroma_units(self):
        heights = np.array([25., 100., 200.])
        wire = cone.response(heights, heights, 0.).astype("f4")
        result = self.round_trip(wire, chromaCompressionStrength=2.)
        np.testing.assert_allclose(result.ja, heights, atol=.001)
        np.testing.assert_allclose(result.q[:, 1], [21.53846, 67.27273, 115.29412], atol=.001)
        prior = oracle.run("output_slope_rational", wire,
                           dict(saturationCompressionStrength=2., limitToGamut=0))
        prior = cone.appearance(cone.from_xyz(prior))
        np.testing.assert_allclose(prior.q[:, 1], [16.81818, 67.27273, 134.54545], atol=.001)
        wire = cone.response(heights, .4 * heights + 50., 0.)
        result = self.round_trip(wire, chromaCompressionStrength=2.)
        np.testing.assert_allclose(result.q[:, 1] - .4 * heights, 25., atol=.001)

    def test_straight_segment_knee_slope_and_hue(self):
        heights = np.array([80., -80.] * 5)
        chroma = np.repeat([0., 24., 32., 56., 80.], 2)
        wire = cone.response(heights, .8 * chroma, -.6 * chroma)
        for slope in (-.4, .2, .4):
            with self.subTest(slope=slope):
                result = self.round_trip(wire, chromaCompressionStrength=2., compressionSlope=slope,
                                         slopeSofteningKnee=1.5)
                start = .4 * (abs(heights) - slope * chroma) / (1. - slope * .4)
                excess = np.maximum(chroma - start, 0.)
                expected = np.minimum(start, chroma) + excess / (1. + excess / 50.)
                np.testing.assert_allclose(result.q[:, 1:], expected[:, None] * [.8, -.6], atol=.001)
                np.testing.assert_allclose(result.ja, np.sign(heights) * (80. + slope * (expected - chroma)),
                                           atol=.001)

    def test_round_trips_across_axis_and_taper_segments(self):
        heights = np.array([.25, 5., 23., 25., 28., 50., 150., 280., 300., 320., 780.])
        heights = np.tile(heights, 4)
        ratios = np.repeat([.4, .9, 1.4, 2.1], len(heights) // 4)
        heights[::2] *= -1.
        wire = cone.response(heights, abs(heights) * ratios, 0.)
        for slope in (-.4, .4):
            for knee, soft_knee in ((0., 0.), (.2, 1.), (.8, .8), (1., .4), (2., 2.)):
                with self.subTest(slope=slope, knee=knee, soft_knee=soft_knee):
                    result = self.round_trip(wire, compressionSlope=slope, chromaCompressionStrength=.5,
                                             shadowSlopeTransition=25., highlightSlopeTransition=300.,
                                             saturationKnee=knee, slopeSofteningKnee=soft_knee)
                    np.testing.assert_array_equal(np.sign(result.ja), np.sign(heights))
                    self.assertTrue(np.all(abs(result.ja) < cone.CUBE_WHITE_J))

    def test_smooth_transitions_and_extreme_chroma(self):
        centers = np.array([[30.], [320.]])
        step = centers * .002
        heights = (centers + step * [-1., 0., 1.]).ravel()
        wire = cone.response(heights, 1.2 * heights, 0.)
        for slope in (-.4, .4):
            settings = dict(chromaCompressionStrength=1., compressionSlope=slope,
                            shadowSlopeTransition=30., highlightSlopeTransition=320.)
            result = self.round_trip(wire, **settings)
            rates = np.diff(result.ja.reshape(2, 3), axis=1) / step
            np.testing.assert_allclose(rates[:, 0], rates[:, 1], atol=.006)
            chroma = np.array([99.8, 100., 100.2, 300., 900., 1800.])
            result = self.round_trip(cone.response(100., chroma, 0.), **settings)
            rates = np.diff(result.ja[:3]) / .2
            self.assertAlmostEqual(rates[0], rates[1], delta=.004)
            slope_magnitude = abs((result.ja - 100.) / (chroma - result.q[:, 1]))
            self.assertTrue(np.all(np.diff(slope_magnitude[2:]) < 0.))
            self.assertLess(slope_magnitude[-1], .05)

    def test_transition_slider_limits_and_maximum_strength(self):
        white = cone.CUBE_WHITE_J
        heights = np.array([.01, 1., 1.5, 2., 25., 200., 650., 1000., 1093., 1094., white - .05, white + .05])
        wire = cone.response(heights, 40. + .55 * heights, 0.).astype("f4")
        for shadow, highlight in ((1., 2.), (1093., 1094.)):
            for slope in (-.4, .4):
                for soft_knee in (0., 2.):
                    settings = dict(limitToGamut=0, compressionSlope=slope, chromaCompressionStrength=4.,
                                    saturationKnee=.2, slopeSofteningKnee=soft_knee,
                                    shadowSlopeTransition=shadow, highlightSlopeTransition=highlight)
                    with self.subTest(settings=settings):
                        self.assert_close(oracle.run(STAGE, wire, settings), reference.apply(STAGE, wire, settings))

    def test_zero_and_over_white_are_horizontal_when_unlimited(self):
        white = cone.CUBE_WHITE_J
        heights = np.array([white - .5, white, white + 30., -white - 30.])
        zero_lightness = [[1., -2., 0.], [1., -2.25, 5.], [0., 0., 0.]]
        wire = np.vstack([cone.response(heights, 600., 0.), zero_lightness])
        for slope in (-.4, .4):
            result = self.round_trip(wire, compressionSlope=slope, chromaCompressionStrength=2.)
            np.testing.assert_allclose(result.ja[:4], heights, atol=.004)
            np.testing.assert_allclose(result.ja[5:], 0., atol=1.e-5)
            radius = np.linalg.norm(cone.appearance(wire).q[5, 1:])
            self.assertAlmostEqual(np.linalg.norm(result.q[5, 1:]), radius / (1. + radius / 50.), delta=.001)
            np.testing.assert_allclose(result.ja[4], 0., atol=.001)

    def test_reset_and_nonpositive_gamut_limit(self):
        wire = np.vstack([cone.response([50., -50., 1200.], 120., 0.), [1., -2., 0.], [0., 0., 0.]])
        for limit in (0, 1):
            settings = dict(limitToGamut=limit, gamutSoftness=.25, compressionSlope=.4)
            np.testing.assert_array_equal(oracle.run(STAGE, wire, settings),
                                          oracle.run("output_slope_rational", wire, settings))
        for gamut in range(3):
            for softness in (0., .25):
                settings = dict(chromaCompressionStrength=2., compressionSlope=-.3,
                                gamutSoftness=softness, outputGamut=gamut)
                xyz = oracle.run(STAGE, wire, settings)
                np.testing.assert_array_equal(xyz[[1, 3, 4]], np.zeros((3, 3)))
                rgb = xyz @ cone.output_gamut_matrix(gamut).T
                self.assertTrue(np.all((rgb >= -.001) & (rgb <= 1024.001)), rgb)

    def test_diagnostics_for_invalid_controls_and_unreachable_colors(self):
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for direction in (0, 1):
            for invalid in (dict(chromaCompressionStrength=-.01), dict(chromaCompressionStrength=4.01),
                            dict(chromaCompressionStrength=np.nan), dict(compressionSlope=np.inf),
                            dict(saturationKnee=2.01), dict(slopeSofteningKnee=-.01),
                            dict(shadowSlopeTransition=50., highlightSlopeTransition=50.)):
                with self.subTest(invalid=invalid, direction=direction):
                    result = oracle.run(STAGE, [cone.WHITE], dict(invalid, direction=direction), x=60)
                    np.testing.assert_allclose(result[0], magenta, rtol=1.e-6)
        for limit, invalid in ((0, cone.to_xyz(cone.response(40., 80., 0.))),
                               (1, np.zeros(3)), (1, -cone.WHITE), (1, cone.WHITE * 1300.),
                               (1, cone.to_xyz(cone.response(40., 200., 0.)))):
            settings = dict(direction=1, limitToGamut=limit, chromaCompressionStrength=2.)
            result = oracle.run(STAGE, [invalid], settings, x=60)
            np.testing.assert_allclose(result[0], magenta, rtol=1.e-6)
