"""Chroma-based Rational Output in signed modCAM16 coordinates."""
import unittest

import numpy as np
from color_tools.perceptual_grade_reference.model import rgb_matrix
from tests.support import cone_reference as cone, dctl_reference as reference, oracle


STAGE = "output_slope_chroma_rational"
FOCUS = "output_focus_chroma_rational"
DIRECT = "output_direct_focus_chroma_rational"
DENSITY = "output_direct_focus_density_rational"


class ChromaSlopeTests(unittest.TestCase):
    def assert_close(self, actual, expected):
        ratio = np.max(abs(actual - expected), axis=1) / reference.tolerance(expected)
        worst = np.argmax(ratio)
        self.assertLessEqual(ratio[worst], 1., (worst, actual[worst], expected[worst]))

    def round_trip(self, wire, stage=STAGE, **controls):
        wire = np.asarray(wire, dtype="f4")
        settings = dict(limitToGamut=0, **controls)
        xyz = oracle.run(stage, wire, settings)
        self.assert_close(xyz, reference.apply(stage, wire, settings))
        inverse = dict(settings, direction=1)
        restored = oracle.run(stage, xyz, inverse)
        self.assert_close(restored, reference.apply(stage, xyz, inverse))
        self.assert_close(restored, wire)
        return cone.appearance(cone.from_xyz(xyz))

    def test_width_is_fixed_in_chroma_units(self):
        heights = np.array([25., 100., 200.])
        wire = cone.response(heights, heights, 0.).astype("f4")
        result = self.round_trip(wire, chromaCompressionStrength=2.)
        np.testing.assert_allclose(result.ja, heights, atol=.001)
        np.testing.assert_allclose(result.q[:, 1], [21.53846, 67.27273, 115.29412], atol=.001)
        wire = cone.response(heights, .4 * heights + 50., 0.)
        result = self.round_trip(wire, chromaCompressionStrength=2.)
        np.testing.assert_allclose(result.q[:, 1] - .4 * heights, 25., atol=.001)

    def test_straight_segment_knee_slope_and_hue(self):
        heights = np.array([80., -80.] * 5)
        chroma = np.repeat([0., 24., 32., 56., 80.], 2)
        wire = cone.response(heights, .8 * chroma, -.6 * chroma)
        for slope in (-.4, .2, .4):
            with self.subTest(slope=slope):
                result = self.round_trip(wire, chromaCompressionStrength=2., compressionSlope=slope)
                start = .4 * (abs(heights) - slope * chroma) / (1. - slope * .4)
                excess = np.maximum(chroma - start, 0.)
                expected = np.minimum(start, chroma) + excess / (1. + excess / 50.)
                np.testing.assert_allclose(result.q[:, 1:], expected[:, None] * [.8, -.6], atol=.001)
                np.testing.assert_allclose(result.ja, np.sign(heights) * (80. + slope * (expected - chroma)),
                                           atol=.001)

    def test_round_trips_across_lightness_transitions(self):
        heights = np.array([.25, 5., 23., 25., 28., 50., 150., 280., 300., 320., 780.])
        heights = np.tile(heights, 4)
        ratios = np.repeat([.4, .9, 1.4, 2.1], len(heights) // 4)
        heights[::2] *= -1.
        wire = cone.response(heights, abs(heights) * ratios, 0.)
        for slope in (-.4, .4):
            for knee in (0., .2, .8, 1., 2.):
                with self.subTest(slope=slope, knee=knee):
                    result = self.round_trip(wire, compressionSlope=slope, chromaCompressionStrength=.5,
                                             shadowSlopeTransition=25., highlightSlopeTransition=300.,
                                             saturationKnee=knee)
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
            # Even above C/L = 2 the central path stays straight.
            chroma = np.array([240., 320., 420.])
            result = self.round_trip(cone.response(180., chroma, 0.), **settings)
            np.testing.assert_allclose(result.ja, 180. + slope * (result.q[:, 1] - chroma), atol=.003)

    def test_transition_slider_limits_and_maximum_strength(self):
        white = cone.CUBE_WHITE_J
        heights = np.array([.01, 1., 1.5, 2., 25., 200., 650., 1000., 1093., 1094., white - .05, white + .05])
        wire = cone.response(heights, 40. + .55 * heights, 0.).astype("f4")
        for shadow, highlight in ((1., 2.), (1093., 1094.)):
            for slope in (-.4, .4):
                settings = dict(limitToGamut=0, compressionSlope=slope, chromaCompressionStrength=4.,
                                saturationKnee=.2, shadowSlopeTransition=shadow, highlightSlopeTransition=highlight)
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
            settings = dict(limitToGamut=limit)
            fixed = oracle.run(STAGE, wire, settings)
            for stage in (FOCUS, DIRECT):
                np.testing.assert_array_equal(fixed, oracle.run(stage, wire, settings))
        for gamut in range(3):
            settings = dict(chromaCompressionStrength=2., compressionSlope=-.3,
                            outputGamut=gamut)
            xyz = oracle.run(STAGE, wire, settings)
            np.testing.assert_array_equal(xyz[[1, 3, 4]], np.zeros((3, 3)))
            rgb = xyz @ cone.output_gamut_matrix(gamut).T
            self.assertTrue(np.all((rgb >= -.001) & (rgb <= 1024.001)), rgb)

    def test_diagnostics_for_invalid_controls_and_unreachable_colors(self):
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for direction in (0, 1):
            for invalid in (dict(chromaCompressionStrength=-.01), dict(chromaCompressionStrength=4.01),
                            dict(chromaCompressionStrength=np.nan), dict(compressionSlope=np.inf),
                            dict(saturationKnee=2.01), dict(shadowSlopeTransition=0.),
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

    def test_unit_cube_corners_and_hue_wrap(self):
        corners = np.array([[1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                            [0., 1., 1.], [0., 0., 1.], [1., 0., 1.]])
        for gamut in range(3):
            xyz = corners @ np.linalg.inv(cone.output_gamut_matrix(gamut)).T
            chart = cone.appearance(cone.from_xyz(xyz))
            hue = np.degrees(np.arctan2(chart.q[:, 2], chart.q[:, 1])) % 360.
            knots, levels = cone.focus_table(gamut)
            np.testing.assert_allclose(np.interp(hue, knots, levels), chart.ja, atol=1.e-8)
            self.assertAlmostEqual(levels[0], levels[-1])
            anchors = np.arange(30., 360., 60.)
            offsets = np.array([-100., 100., 0., 20., -20., 55.])
            adjusted = cone.focus_j((knots, levels), anchors, offsets, cone.CUBE_WHITE_J)
            np.testing.assert_allclose(adjusted[:3], [0., cone.CUBE_WHITE_J, np.interp(150., knots, levels)])
            centers = np.r_[0., anchors]
            for delta in (-1.e-6, 1.e-6):
                np.testing.assert_allclose(cone.focus_j((knots, levels), centers + delta, offsets, cone.CUBE_WHITE_J),
                                           cone.focus_j((knots, levels), centers, offsets, cone.CUBE_WHITE_J), atol=1.e-4)

    def test_focus_steers_signed_rays_toward_cusp_with_limiter_off(self):
        angles = np.array([0., 30., 75., 90., 150., 210., 270., 330., 359.99])
        direction = np.deg2rad(angles)
        for gamut in range(3):
            f = cone.focus_j(cone.focus_table(gamut), angles, np.zeros(6), cone.CUBE_WHITE_J)
            levels = np.stack((.5 * f, f, .5 * (100. + f), 125. + 0. * f)).ravel()
            a, b = np.tile([np.cos(direction), np.sin(direction)], (1, 4))
            for sign in (-1., 1.):
                wire = cone.response(sign * levels, 65. * a, 65. * b)
                result = self.round_trip(wire, FOCUS, outputGamut=gamut,
                                         chromaCompressionStrength=1., saturationKnee=.1)
                moved = (sign * result.ja - levels).reshape(4, -1)
                self.assertTrue(np.all(moved[0] > 0.))
                self.assertTrue(np.all(moved[2] < 0.))
                self.assertTrue(np.all(moved[3] < 0.))
                np.testing.assert_allclose(moved[1], 0., atol=.002)
                np.testing.assert_allclose(result.q[:, 1] * b, result.q[:, 2] * a, atol=.002)

    def test_focus_adjustments_extremes_and_invalid_inverses(self):
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for invalid in (dict(focusDistance=.24), dict(focusDistance=4.01),
                        dict(maximumSlope=-.01), dict(maximumSlope=1.01), dict(maximumSlope=np.nan),
                        dict(shadowSlopeTransition=20., highlightSlopeTransition=20.),
                        dict(focusJ30=-101.), dict(focusJ270=101.), dict(focusJ90=np.nan)):
            result = oracle.run(FOCUS, [cone.WHITE], invalid, x=60)
            np.testing.assert_allclose(result[0], magenta, rtol=1.e-6)
        for d in (.25, 1., 4.):
            for adj in (-100., 0., 100.):
                wire = cone.response([8., 65., 97., 101., -70.], 0., -80.)
                self.round_trip(wire, FOCUS, focusDistance=d, focusJ270=adj,
                                saturationKnee=.2, chromaCompressionStrength=1.)
        # This color used to cross unit white on inverse. The new rays
        # extend continuously through unit white up to the shoulder's pole.
        settings = dict(direction=1, limitToGamut=0, saturationKnee=0., chromaCompressionStrength=2.,
                        focusDistance=.25, focusJ270=-100.)
        xyz = cone.to_xyz(cone.response(95., 0., -40.))
        self.assert_close(oracle.run(FOCUS, [xyz], settings), reference.apply(FOCUS, [xyz], settings))
        invalid = cone.to_xyz(cone.response(95., 0., -55.))
        np.testing.assert_allclose(oracle.run(FOCUS, [invalid], settings, x=60)[0], magenta, rtol=1.e-6)

    def test_endpoint_focus_reproduces_signed_slope(self):
        levels = np.array([.2, 9., -30., 100., 125., 450., -895., 1090., 1120.])
        radians = np.deg2rad(np.arange(len(levels)) * 53.)
        c = 50. + abs(levels) * .8
        wire = cone.response(levels, c * np.cos(radians), c * np.sin(radians))
        for slope in (-1., -.4, -.17, 0., .23, .4, 1.):
            offsets = {f"focusJ{h}": -100. if slope >= 0. else 100. for h in range(30, 360, 60)}
            for gamut in range(3):
                for k in (0., .3, .9, 2.):
                    if abs(slope) * k > .9:
                        continue
                    common = dict(chromaCompressionStrength=1.8, saturationKnee=k, limitToGamut=0,
                                  shadowSlopeTransition=46., highlightSlopeTransition=935., outputGamut=gamut)
                    fixed = oracle.run(STAGE, wire, dict(common, compressionSlope=slope))
                    adjusted = oracle.run(FOCUS, wire, dict(common, maximumSlope=abs(slope),
                                                            focusDistance=.25, **offsets))
                    np.testing.assert_array_equal(fixed, adjusted)
                    if slope >= 0.:
                        handles = {f"directJ{h}": 0. for h in range(30, 360, 60)}
                        direct = oracle.run(DIRECT, wire, dict(common, maximumSlope=slope, **handles))
                        np.testing.assert_array_equal(fixed, direct)

    def test_direct_focus_is_absolute_periodic_and_independent_of_gamut(self):
        handles = np.array([0., 15., 65., 100., 90., 30.])
        anchors = np.arange(30, 360, 60)
        np.testing.assert_array_equal(cone.direct_focus_j(anchors, handles), handles)
        np.testing.assert_allclose(cone.direct_focus_j(anchors + 30., handles),
                                   .5 * (handles + np.roll(handles, -1)))
        np.testing.assert_allclose(cone.direct_focus_j([-360., 0., 360.], handles), 15.)
        radians = np.deg2rad(np.arange(0, 360, 15))
        heights = np.tile([30., -45., 135., -190.], 6)
        wire = cone.response(heights, 96. * np.cos(radians), 96. * np.sin(radians))
        settings = {f"directJ{a}": v for a, v in zip(anchors, handles)}
        settings.update(maximumSlope=1., chromaCompressionStrength=1., saturationKnee=.25)
        result = self.round_trip(wire, DIRECT, **settings)
        self.assertTrue(np.all(abs(result.ja[2::4]) < 135.))
        expected = oracle.run(DIRECT, wire, dict(settings, limitToGamut=0))
        for gamut in (1, 2):
            actual = oracle.run(DIRECT, wire, dict(settings, outputGamut=gamut, limitToGamut=0))
            np.testing.assert_array_equal(actual, expected)

    def test_density_matches_direct_focus_and_round_trips_across_knees(self):
        angles = np.deg2rad([0., 37., 91., 179., 270., 331.])
        heights = np.array([8., 32., -28., 75., 98., -56.])
        chroma = 2.1 * abs(heights) + 12.
        wire = cone.response(heights, chroma * np.cos(angles), chroma * np.sin(angles)).astype("f4")
        handles = {f"directJ{angle}": value
                   for angle, value in zip(range(30, 360, 60), (5., 35., 65., 90., 70., 20.))}
        for knee, limit in ((0., 1.), (.4, 1.), (.9, 1.), (1.5, .6), (2., .45)):
            for density in (0., .4, 1.):
                controls = dict(handles, saturationKnee=knee, chromaCompressionStrength=.8)
                with self.subTest(knee=knee, density=density):
                    self.round_trip(wire, DENSITY, focusDensity=density, **controls)
                    controls["limitToGamut"] = 0
                    baseline = oracle.run(DIRECT, wire, dict(controls, maximumSlope=density * limit))
                    self.assert_close(oracle.run(DENSITY, wire, dict(controls, focusDensity=density)), baseline)

    def test_density_steers_toward_focus_and_preserves_the_horizontal_shoulder(self):
        heights = np.array([20., -20., 50., 80., -80.])
        wire = cone.response(heights, 80., 0.)
        distances = []
        for density in (0., .4, 1.):
            result = self.round_trip(wire, DENSITY, focusDensity=density, chromaCompressionStrength=2.)
            if density == 0.:
                start = .4 * abs(heights)
                excess = 80. - start
                np.testing.assert_allclose(result.ja, heights, atol=.001)
                np.testing.assert_allclose(result.q[:, 1], start + excess / (1. + excess / 50.), atol=.001)
            self.assertAlmostEqual(result.ja[2], 50., places=3)
            distances.append(abs(abs(result.ja[heights != 50.]) - 50.))
        self.assertTrue(np.all(np.diff(distances, axis=0) < 0.))

    def test_slope_knee_product_is_checked_even_with_compression_off(self):
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        wire = cone.response(np.array([60., -80.]), 80., 10.)
        for stage, key, sign in ((STAGE, "compressionSlope", 1), (STAGE, "compressionSlope", -1),
                                 (FOCUS, "maximumSlope", 1), (DIRECT, "maximumSlope", 1)):
            for magnitude, knee in ((1., .9), (.6, 1.5), (.45, 2.)):
                self.round_trip(wire, stage, chromaCompressionStrength=.3,
                                saturationKnee=knee, **{key: sign * magnitude})
                for direction in (0, 1):
                    invalid = dict(saturationKnee=knee, direction=direction, **{key: sign * (magnitude + .01)})
                    np.testing.assert_allclose(oracle.run(stage, [cone.WHITE], invalid, x=60)[0], magenta, rtol=1.e-6)
        for invalid in (dict(directJ30=-1.), dict(directJ270=101.), dict(directJ90=np.nan)):
            np.testing.assert_allclose(oracle.run(DIRECT, [cone.WHITE], invalid, x=60)[0], magenta, rtol=1.e-6)

    def test_focus_continuity_signed_round_trips_and_transitions(self):
        h = cone.CUBE_WHITE_J
        heights = np.array([.5, 8., 29., 30., 31., 99.99, 100., 100.01, 260., 299., 300., 301., 700.])
        wire = cone.response(heights, .6 * heights + 25., 0.)
        for distance in (.25, 1., 4.):
            result = self.round_trip(wire, FOCUS, focusDistance=distance, maximumSlope=.45, focusJ330=-30.,
                                     shadowSlopeTransition=30., highlightSlopeTransition=300.,
                                     saturationKnee=.1, chromaCompressionStrength=.7)
            self.assertLess(np.ptp(result.ja[5:8]), .04)
            self.assertLess(result.ja[6], 100.)
        # At extreme chroma neither endpoint can be reached at finite C.
        levels = np.array([0., 1.e-6, 1., 39., 40., 41., 100., h - 1., h - 1.e-6, h])
        m = cone.focus_slope(levels, 300., 40., .45, .25, 10., 985., h)
        np.testing.assert_array_equal(m[[0, 4, -1]], 0.)
        self.assertTrue(np.all(m[1:4] < 0.))
        self.assertTrue(np.all(m[5:-1] > 0.))
        self.assertTrue(np.all(np.abs(m) <= .45))
        for level, rate in zip(levels[[1, -2]], m[[1, -2]]):
            start, at = cone._fixed_path(level, 300., rate, 10., 985., 0.)
            self.assertAlmostEqual(at(start), level, delta=1.e-8)

    def test_focus_rays_stay_ordered_and_meet_the_knee_once(self):
        h = cone.CUBE_WHITE_J
        a, b, c = 23., 400., 390.
        levels = np.array([.1, 2., a, 40., 50., 100., 130., b, 950., h - .01])
        for f in (0., 3., 40., 999., h):
            for maximum, knee in ((1., 0.), (1., .4), (1., .9), (.6, 1.5), (.45, 2.)):
                slopes = cone.focus_slope(levels, c, f, maximum, .25, a, b, h)
                paths = [cone._fixed_path(level, c, m, a, b, knee)
                         for level, m in zip(levels, slopes, strict=True)]
                for start, solve in paths:
                    self.assertAlmostEqual(start, knee * solve(start), delta=1.e-8)
                    self.assertLess(start - 1., knee * solve(start - 1.))
                    self.assertGreater(start + 1., knee * solve(start + 1.))
                for radius in (0., 150., 2000., 10000.):
                    heights = np.array([solve(radius) for _, solve in paths])
                    self.assertTrue(np.all(np.diff(heights) > 0.))
                    recovered = cone.focus_slope(heights, radius, f, maximum, .25, a, b, h)
                    np.testing.assert_allclose(recovered, slopes, atol=1.e-9)
