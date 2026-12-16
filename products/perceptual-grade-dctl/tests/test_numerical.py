"""Float32 Resolve entry points against independent float64 reference stages."""
import unittest

import numpy as np
from color_tools.perceptual_grade_reference.dctl_stages import ToneStage
from color_tools.perceptual_grade_reference.model import rgb_matrix
from tests.support import cone_reference as cone, dctl_reference as reference, oracle

SLOPE_STAGES = ("output_slope_rational", "output_slope_exponential")
SAMPLES = np.array([[.25, .18, .04], [.15, .07, .42], [.5, .8, .2], [3., 1., .8],
                    [-.09, -.07, -.04], [1.e-6, 2.e-6, 5.e-6]], dtype=np.float32)


class NumericalTests(unittest.TestCase):
    def assert_stage_close(self, actual, expected):
        ratio = np.max(abs(actual - expected), axis=-1) / reference.tolerance(expected)
        worst = np.argmax(ratio)
        actual_chart = cone.appearance(cone.from_xyz(actual[worst]))
        expected_chart = cone.appearance(cone.from_xyz(expected[worst]))
        details = (actual[worst], expected[worst], ratio[worst], actual_chart, expected_chart)
        self.assertLessEqual(ratio[worst], 1., details)

    def compare(self, stage, inputs, controls):
        inputs = np.asarray(inputs, dtype=np.float32)
        expected = reference.apply(stage, inputs, controls)
        actual = oracle.run(stage, inputs, controls)
        self.assert_stage_close(actual, expected)
        return actual

    def test_reset_preserves_every_float_channel(self):
        pixels = np.asarray([[0., -0., 0.], [-2048, 3, 128], [-1, -2, -3], [2048, 1024, 4096],
                             [1.e-25, -1.e-25, 1.e12], [np.finfo("f4").max, 1., 0.]], dtype="f4")
        actual = oracle.run("linear_new", pixels)
        np.testing.assert_array_equal(actual.view("u4"), pixels.view("u4"))

    def test_adaptance_direct_rational_half_influence(self):
        height = 40.
        target = np.array([12., -9.])
        half = .25
        wire = cone.pack(height, np.array([0., half * height, 4. * half * height]) * .6,
                         np.array([0., half * height, 4. * half * height]) * .8).astype("f4")
        settings = dict(toneSAdaptanceA=target[0], toneSAdaptanceB=target[1],
                        toneMAdaptanceA=target[0], toneMAdaptanceB=target[1],
                        toneWAdaptanceA=target[0], toneWAdaptanceB=target[1],
                        toneHAdaptanceA=target[0], toneHAdaptanceB=target[1],
                        halfInfluenceSaturation=half)
        result = self.compare("adaptation", wire, settings)
        before = cone.enter(wire).q[:, 1:]
        after = cone.enter(result).q[:, 1:]
        np.testing.assert_allclose(after[0], target, atol=3.e-4)
        # W = (R² + 1.25 |T|²) / (R² + |T|² + |p + T/2|²).
        p = before[1]
        reach = half * height
        expected_weight = (reach**2 + 1.25 * np.dot(target, target)) / (
            reach**2 + np.dot(target, target) + np.dot(p + target / 2., p + target / 2.))
        np.testing.assert_allclose(after[1], p + expected_weight * target, atol=5.e-4)

    def test_active_linear_grade_preserves_signed_hdr(self):
        signed_hdr = np.array([-13., 2048.])[:, None] * reference.WHITE * [1.02, 1., .98]
        actual = self.compare("linear_new", signed_hdr, {"globalExposure": 1})
        self.assertLess(np.max(actual[0]), 0.)
        self.assertGreater(np.min(actual[1]), 1024.)
        self.assertGreater(np.max(abs(actual - signed_hdr)), .01)

    def test_linear_and_signed_tone(self):
        self.compare("linear_new", SAMPLES, dict(srcWhite=3, globalExposure=.5,
                                             le=.15, be=-.2, ls=-30, bs=5, la=6, ba=-4))
        wire = np.vstack([cone.from_xyz(SAMPLES), [210., 238., 263.], [-341., -293., -314.]])
        for index in range(4):
            with self.subTest(peak=index):
                self.compare("tone_stage", wire, dict(peakNits=index, inputShadows=4,
                                                 inputMidtones=42, remapFit=2))
        self.compare("tone_stage", wire, dict(blackCompression=1., inputShadows=4.))

    def test_tone_landmark_minima(self):
        settings = dict(inputShadows=.01, inputMidtones=.1, inputHighlights=203.6)
        wire = cone.from_xyz(SAMPLES[:3])
        forward = self.compare("tone_stage", wire, settings)
        self.assert_stage_close(self.compare("tone_stage", forward, dict(settings, direction=1)), wire)
        for name, minimum in settings.items():
            below = np.nextafter(np.float32(minimum), np.float32(0.))
            with self.subTest(slider=name):
                actual = oracle.run("tone_stage", wire[:1], settings | {name: float(below)})
                np.testing.assert_array_equal(actual, [[400., 0., 400.]])

    def test_tone_rejects_unordered_and_out_of_range_landmarks(self):
        wire = cone.from_xyz(SAMPLES[:1])
        settings = dict(inputShadows=2., inputMidtones=20., inputHighlights=1000.)
        for edit in ({"inputMidtones": 2.}, {"inputMidtones": 202.5}, {"inputHighlights": 203.5}, {"inputHighlights": 10001.}):
            with self.subTest(edit=edit):
                np.testing.assert_array_equal(oracle.run("tone_stage", wire, settings | edit),
                                              [[400., 0., 400.]])

    def test_black_compression_orders_dark_ramp_and_keeps_highlight_target(self):
        settings = dict(inputShadows=2., inputMidtones=28.,
                        inputHighlights=1500., peakNits=2, blackCompression=1.8)
        calibration = ToneStage(reference.tone_settings(settings))
        dark = np.geomspace(1.e-5, 12., 80)
        heights = np.r_[-100. * calibration.source[-1], -dark[::-1], 0., dark, 100. * calibration.source[-1]]
        wire = cone.pack(heights, 0., 0.).astype("f4")
        forward = self.compare("tone_stage", wire, settings)
        result = cone.enter(forward).ja
        self.assertTrue(np.all(np.diff(result) > 0.))
        self.assertEqual(result[len(dark) + 1], 0.)
        np.testing.assert_allclose(result[[0, -1]], [-calibration.high, calibration.high], atol=3.e-4, rtol=0.)
        baseline = cone.enter(oracle.run("tone_stage", wire, dict(settings, blackCompression=0.))).ja
        self.assertGreater(np.max(abs(result[1:-1] - baseline[1:-1])), .05)
        self.assert_stage_close(oracle.run("tone_stage", forward, dict(settings, direction=1)), wire)

    def test_tone_hits_highlight_target_and_orders_signed_rays(self):
        stage = "tone_stage"
        calibration = dict(inputShadows=2.4, inputMidtones=42., inputHighlights=1600.)
        for peak in range(4):
            tone = ToneStage(reference.tone_settings(dict(calibration, peakNits=peak)))
            heights = 100. * tone.source[1:]
            neighbor_heights = (heights[:, None] * np.array([.9999, 1., 1.0001])).ravel()
            neutral = cone.pack(neighbor_heights, 0., 0.).astype("f4")
            fixed_ray = np.unique(np.r_[np.geomspace(1.e-4, 450., 80), heights])
            signed_j = np.r_[-fixed_ray[::-1], 0., fixed_ray]
            radius = .25 * abs(signed_j)
            chromatic = cone.pack(signed_j, .8 * radius, -.6 * radius).astype("f4")
            wire = np.vstack([neutral, chromatic])
            for fit in range(-2, 3):
                with self.subTest(peak=peak, fit=fit):
                    settings = dict(calibration, peakNits=peak, remapFit=fit, blackCompression=1.8)
                    forward = self.compare(stage, wire, settings)
                    output = cone.enter(forward)
                    mapped = output.ja[:len(neutral)]
                    self.assertAlmostEqual(mapped[-2], 100. * tone.target[-1], delta=3.e-4)
                    self.assertTrue(np.all(np.diff(mapped) > 0.))
                    ray_j = output.ja[len(neutral):]
                    self.assertTrue(np.all(np.diff(ray_j) > 0.))
                    np.testing.assert_allclose(output.q[len(neutral):, 1], .2 * abs(ray_j), rtol=4.e-5, atol=1.e-5)
                    np.testing.assert_allclose(output.q[len(neutral):, 2], -.15 * abs(ray_j), rtol=4.e-5, atol=1.e-5)
                    self.assert_stage_close(self.compare(stage, forward, dict(settings, direction=1)), wire)

    def test_tone_rejects_out_of_range_fit(self):
        wire = cone.from_xyz(SAMPLES[:1])
        for fit in (-3, 3):
            for direction in (0, 1):
                with self.subTest(fit=fit, direction=direction):
                    settings = dict(remapFit=fit, direction=direction, inputMidtones=42.)
                    actual = oracle.run("tone_stage", wire, settings)
                    np.testing.assert_array_equal(actual, [[400., 0., 400.]])

    def test_output_softly_maps_signed_hdr_into_selected_gamut(self):
        neutral = np.array([[-2048.], [2048.]]) * reference.WHITE
        xyz = np.vstack([SAMPLES, neutral])
        wire = self.compare("input_new", xyz, {})
        output = self.compare("output_rational", wire, {})
        rgb = output @ cone.output_gamut_matrix(0).T
        state = cone.appearance(cone.from_xyz(output))
        capacities, table_capacities = [], []
        table_rgbs = []
        for lightness, a, b in zip(state.ja, state.q[:, 1], state.q[:, 2]):
            chroma = np.hypot(a, b)
            capacities.append(cone.output_cube_boundary(
                lightness, a, b, max(16. * lightness, 1.),
                cone.output_gamut_matrix(0))[0]
                if chroma > 1.e-3 and 0. < lightness < cone.CUBE_WHITE_J - 1.
                else 0.)
            table_capacities.append(
                lightness * cone.capacity_saturation(lightness, a, b, 0)
                if lightness > 0. else 0.)
            table_rgbs.append(
                cone.output_gamut_matrix(0) @ cone.to_xyz(
                    cone.response(lightness, a, b))
                if lightness > 0. and chroma > 0. else np.zeros(3))
        self.assertTrue(np.all((rgb >= -1.e-3) & (rgb <= 1024. + 1.e-3)),
                        (rgb, state.ja, state.q[:, 1:], capacities, table_capacities, table_rgbs))
        np.testing.assert_array_equal(output[-2], np.zeros(3))
        self.assertTrue(np.all(output[-1] > 0.))
        self.compare("output_rational", [[210., 238., 263.], [-341., -293., -314.], [390., 389., 388.]], {})

    def test_output_saturation_compression_preserves_input_appearance(self):
        chromatic = cone.response([30., 30., -65., -5.], [2., 24., 16., 27.], [1., -18., -12., 21.])
        neutral = cone.from_xyz(np.array([-2048., 2048.])[:, None] * cone.WHITE)
        # The weighted achromatic response 2R + G + .05B is exactly zero.
        wire = np.vstack((chromatic, neutral, [1., -2., 0.], [0., 0., 0.])).astype("f4")
        baseline = self.compare("output_rational", wire, {"limitToGamut": 0})
        np.testing.assert_array_equal(
            self.compare("output_rational", wire,
                         dict(saturationCompressionStrength=0., limitToGamut=0)), baseline)
        for stage in ("output_rational", "output_exponential"):
            with self.subTest(stage=stage):
                settings = dict(saturationKnee=.2, saturationCompressionStrength=2.,
                                limitToGamut=0)
                compressed = self.compare(stage, wire, settings)
                unchanged = [4, 5, 7]
                np.testing.assert_array_equal(compressed[unchanged], baseline[unchanged])
                baseline_result = cone.appearance(cone.from_xyz(baseline[:2]))
                result = cone.appearance(cone.from_xyz(compressed[:2]))
                before = np.linalg.norm(baseline_result.q[:, 1:], axis=-1)
                after = np.linalg.norm(result.q[:, 1:], axis=-1)
                np.testing.assert_allclose(result.ja, baseline_result.ja, atol=2.e-3)
                np.testing.assert_allclose(result.q[:, 1:] / after[:, None],
                                           baseline_result.q[:, 1:] / before[:, None], atol=2.e-4)
                np.testing.assert_allclose(after[0], before[0], atol=2.e-4)
                self.assertLess(after[1], before[1])

    def test_slope_matches_signed_lightness_change_and_preserves_hue(self):
        saturation = np.array([.2, .4, .6, .8, 1.])
        heights = np.repeat([40., -40.], len(saturation))
        chroma = np.tile(40. * saturation, 2)
        wire = cone.response(heights, .8 * chroma, -.6 * chroma).astype("f4")
        for stage in SLOPE_STAGES:
            curve = stage.removeprefix("output_slope_")
            expected = [cone.output_shoulder(value, 1., 2., .4, curve) for value in saturation]
            for slope in (-.4, 0., .2, .4):
                with self.subTest(stage=stage, slope=slope):
                    settings = dict(compressionSlope=slope, saturationCompressionStrength=2.,
                                    limitToGamut=0)
                    xyz = self.compare(stage, wire, settings)
                    mapped = cone.appearance(cone.from_xyz(xyz))
                    radius = np.linalg.norm(mapped.q[:, 1:], axis=1)
                    np.testing.assert_allclose(mapped.q[:, 1:], radius[:, None] * [.8, -.6], atol=2.e-4)
                    np.testing.assert_allclose(radius / abs(mapped.ja), np.tile(expected, 2), atol=1.e-5)
                    np.testing.assert_allclose(abs(mapped.ja) - 40., slope * (radius - chroma), atol=2.e-4)
                    np.testing.assert_allclose(mapped.ja[:5], -mapped.ja[5:], atol=2.e-4)
                    np.testing.assert_allclose(mapped.ja[:2], 40., atol=2.e-4)

    def test_slope_softening_knee_only_changes_path(self):
        saturation = np.array([.6, 1., 1.4, 2., 2.5, 4., 20., 100.])
        wire = cone.response(24., 24. * saturation, 0.).astype("f4")
        for stage in SLOPE_STAGES:
            magnitudes = []
            saturations = []
            for soft_knee in (0., 1., 2.):
                with self.subTest(stage=stage, soft_knee=soft_knee):
                    settings = dict(compressionSlope=.4, saturationCompressionStrength=2.,
                                    slopeSofteningKnee=soft_knee, shadowSlopeTransition=1.,
                                    limitToGamut=0)
                    mapped = cone.appearance(cone.from_xyz(self.compare(stage, wire, settings)))
                    self.assertTrue(np.all(mapped.ja > 0.))
                    magnitudes.append(mapped.ja)
                    saturations.append(np.linalg.norm(mapped.q[:, 1:], axis=1) / mapped.ja)
            np.testing.assert_allclose(saturations[0], saturations[2], atol=2.e-5)
            np.testing.assert_allclose(magnitudes[1][:2], magnitudes[2][:2], atol=2.e-4)
            self.assertTrue(np.all(magnitudes[0][:4] > magnitudes[1][:4]))
            self.assertTrue(np.all(magnitudes[1][2:4] > magnitudes[2][2:4]))
            for heights, output_sat in zip(magnitudes, saturations):
                chord_slope = (24. - heights) / (24. * saturation - heights * output_sat)
                self.assertTrue(np.all(np.diff(chord_slope[3:]) < 0.))
                self.assertLess(chord_slope[-1], .01)

    def test_slope_eases_at_black_and_cube_white_and_stays_horizontal_above(self):
        white = cone.CUBE_WHITE_J
        heights = np.array([.1, 5., 10., 100., 985., white - 1., white, white + 60.])
        heights = np.concatenate([heights, -heights])
        wire = cone.response(heights, abs(heights) * .65, 0.).astype("f4")
        for stage in SLOPE_STAGES:
            for slope in (-.4, .4):
                with self.subTest(stage=stage, slope=slope):
                    settings = dict(compressionSlope=slope, saturationCompressionStrength=2.,
                                    saturationKnee=.2, limitToGamut=0)
                    mapped = cone.appearance(cone.from_xyz(self.compare(stage, wire, settings)))
                    np.testing.assert_array_equal(np.sign(mapped.ja), np.sign(heights))
                    change = abs(mapped.ja[:8] / heights[:8] - 1.)
                    self.assertLess(change[0], change[1])
                    self.assertLess(change[1], change[3])
                    self.assertLess(change[5], change[4])
                    np.testing.assert_allclose(mapped.ja[[6, 7, 14, 15]], heights[[6, 7, 14, 15]], atol=.002)
                    self.assertTrue(np.all(abs(mapped.ja[[5, 13]]) < white))

    def test_slope_transitions_join_smoothly(self):
        centers = np.array([[30.], [320.]])
        step = .002 * centers
        heights = (centers + step * [-1., 0., 1.]).ravel()
        wire = cone.response(heights, .9 * heights, 0.).astype("f4")
        for stage in SLOPE_STAGES:
            for slope in (-.4, .4):
                with self.subTest(stage=stage, slope=slope):
                    settings = dict(compressionSlope=slope, saturationCompressionStrength=2.,
                                    shadowSlopeTransition=30., highlightSlopeTransition=320.,
                                    limitToGamut=0)
                    mapped = cone.appearance(cone.from_xyz(self.compare(stage, wire, settings)))
                    rates = np.diff(mapped.ja.reshape(2, 3), axis=1) / step
                    np.testing.assert_allclose(rates[:, 0], rates[:, 1], atol=.005)

    def test_slope_bypasses_match_zero_density_and_keep_the_limiter(self):
        wire = np.vstack([cone.response([60., -60., 1300., 95.], [80., 70., 140., 0.], 0.),
                          [1., -2., 0.], [0., 0., 0.]]).astype("f4")
        for stage in SLOPE_STAGES:
            for limit in (0, 1):
                for amount, slope in ((0., .4), (2., 0.)):
                    with self.subTest(stage=stage, limit=limit, amount=amount, slope=slope):
                        shared = dict(saturationCompressionStrength=amount, limitToGamut=limit,
                                      gamutSoftness=.2)
                        baseline = oracle.run(stage.replace("slope_", ""), wire, shared)
                        actual = self.compare(stage, wire, dict(shared, compressionSlope=slope))
                        np.testing.assert_array_equal(actual, baseline)
                        if limit:
                            np.testing.assert_array_equal(actual[[1, 4, 5]], np.zeros((3, 3)))
                        elif amount:
                            np.testing.assert_array_equal(actual[4], np.zeros(3))

    def test_slope_invalid_controls_and_inverse_endpoints(self):
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        invalid = [dict(compressionSlope=.41), dict(compressionSlope=-.41),
                   dict(slopeSofteningKnee=-.01), dict(slopeSofteningKnee=2.01),
                   dict(shadowSlopeTransition=0.), dict(highlightSlopeTransition=1095.),
                   dict(shadowSlopeTransition=80., highlightSlopeTransition=80.),
                   dict(shadowSlopeTransition=81., highlightSlopeTransition=80.)]
        invalid.extend({key: np.nan} for key in ("compressionSlope", "slopeSofteningKnee",
                                                 "shadowSlopeTransition", "highlightSlopeTransition"))
        for stage in SLOPE_STAGES:
            for controls in invalid:
                for direction in (0, 1):
                    with self.subTest(stage=stage, controls=controls, direction=direction):
                        result = oracle.run(stage, SAMPLES[:1], dict(controls, direction=direction), x=60)
                        np.testing.assert_allclose(result, magenta[None, :], rtol=1.e-6)
            unreachable = cone.to_xyz(cone.response(40., 50., 0.))
            for limit, sample in ((0, unreachable), (0, np.zeros(3)), (1, np.zeros(3)),
                                  (1, cone.WHITE * 1300.), (1, -cone.WHITE)):
                settings = dict(direction=1, limitToGamut=limit, saturationCompressionStrength=2.,
                                compressionSlope=-.4)
                np.testing.assert_allclose(oracle.run(stage, [sample], settings, x=60),
                                           magenta[None, :], rtol=1.e-6)

    def test_output_compression_amount_is_continuous_and_curves_share_their_asymptote(self):
        knee = .4
        saturation = np.array([.1, knee, .4001, .6, .9, 1.5, 3.])
        ja = np.full_like(saturation, 40.)
        wire = cone.pack(ja, saturation * ja, 0.).astype("f4")
        baseline = self.compare("output_rational", wire, {"limitToGamut": 0})
        outputs = {}
        for stage, curve in (("output_rational", "rational"),
                             ("output_exponential", "exponential")):
            results = []
            for amount in (0., .0001, .5, 2., 4.):
                xyz = self.compare(stage, wire, dict(saturationKnee=knee,
                                                     saturationCompressionStrength=amount,
                                                     limitToGamut=0))
                actual = cone.appearance(cone.from_xyz(xyz))
                actual_saturation = np.hypot(actual.q[:, 1], actual.q[:, 2]) / np.abs(actual.ja)
                mapped_ja = cone.soft_gamut_lightness(40., 0., curve)
                expected = np.array([cone.output_shoulder(
                    value * 40., 40., amount, knee, curve) / mapped_ja for value in saturation])
                np.testing.assert_allclose(actual_saturation, expected, atol=2.e-5, rtol=2.e-4)
                np.testing.assert_allclose(actual.ja, mapped_ja, atol=2.e-3)
                results.append(actual_saturation)
            results = np.asarray(results)
            self.assertTrue(np.all(np.diff(np.stack(results), axis=0)[:, saturation > knee] <= 1.e-6))
            np.testing.assert_allclose(results[:, :2], np.tile(results[0, :2], (len(results), 1)),
                                       atol=2.e-5, rtol=2.e-4)
            outputs[curve] = results[3]
        self.assertNotAlmostEqual(outputs["rational"][4], outputs["exponential"][4], places=3)
        for curve in ("rational", "exponential"):
            self.assertAlmostEqual(cone.output_shoulder(40. * 1.e9, 40., 2., knee, curve) / 40.,
                                   knee + .5, places=8)
        np.testing.assert_array_equal(
            baseline, self.compare("output_exponential", wire, {"limitToGamut": 0}))

    def test_output_density_tracks_total_saturation_loss_and_round_trips(self):
        saturation = np.array([.2, .4, .4001, .6, 1., 2.])
        ja = np.full_like(saturation, 40.)
        wire = cone.pack(ja, saturation * ja * .8, saturation * ja * .6).astype("f4")
        input_state = cone.appearance(wire)

        for stage in ("output_rational", "output_exponential"):
            curve = "rational" if stage.endswith("rational") else "exponential"
            for density in (-.3, .3):
                with self.subTest(stage=stage, density=density):
                    settings = dict(saturationKnee=.4,
                                    saturationCompressionStrength=2., subtractiveDensity=density,
                                    limitToGamut=0)
                    xyz = self.compare(stage, wire, settings)
                    output_state = cone.appearance(cone.from_xyz(xyz))
                    input_chroma = np.hypot(input_state.q[:, 1], input_state.q[:, 2])
                    shoulder = np.array([
                        cone.output_shoulder(c, j, 2., .4, curve)
                        for c, j in zip(input_chroma, input_state.ja)
                    ])
                    weight = np.where(input_chroma > 0.,
                                      np.clip(1. - shoulder / np.maximum(input_chroma, 1.e-20), 0., 1.),
                                      0.)
                    expected_gain = 10. ** (-density * weight)
                    np.testing.assert_allclose(output_state.ja / input_state.ja, expected_gain,
                                               rtol=2.e-4, atol=2.e-5)
                    np.testing.assert_allclose(output_state.ja[:2], input_state.ja[:2], atol=2.e-3)
                    if density > 0.:
                        self.assertTrue(np.all(output_state.ja[3:] < input_state.ja[3:]))
                    else:
                        self.assertTrue(np.all(output_state.ja[3:] > input_state.ja[3:]))

                    restored = self.compare(stage, xyz, dict(settings, direction=1))
                    self.assert_stage_close(restored, wire)

        # Gamut roll-off alone does not activate subtractive density.
        ja = .25 * cone.CUBE_WHITE_J
        direction = np.array([-1., 0.])
        capacity, _ = cone.output_cube_boundary(
            ja, *direction, 10. * ja, cone.output_gamut_matrix(0))
        saturation = capacity / ja * np.array([.75, .9, 1.2])
        wire = cone.response(ja, direction[0] * ja * saturation,
                             direction[1] * ja * saturation).astype("f4")
        for stage in ("output_rational", "output_exponential"):
            for density in (-.25, .25):
                with self.subTest(stage=stage, density=density, gamut=True):
                    settings = dict(saturationCompressionStrength=0., subtractiveDensity=density,
                                    gamutSoftness=.2)
                    xyz = self.compare(stage, wire, settings)
                    output_state = cone.appearance(cone.from_xyz(xyz))
                    input_state = cone.appearance(wire)
                    np.testing.assert_allclose(output_state.ja, input_state.ja,
                                               rtol=5.e-4, atol=4.e-5)
                    restored = self.compare(stage, xyz, dict(settings, direction=1))
                    self.assert_stage_close(restored, wire)

    def test_output_inverse_rejects_zero_lightness_compression_endpoint(self):
        wire = cone.pack([0.], [20.], [12.]).astype("f4")
        for stage in ("output_rational", "output_exponential"):
            with self.subTest(stage=stage):
                xyz = self.compare(stage, wire, dict(saturationCompressionStrength=2.))
                inverse_input = xyz
                marker = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
                np.testing.assert_allclose(oracle.run(stage, inverse_input,
                                                      dict(saturationCompressionStrength=2.,
                                                           direction=1), x=60), marker[None, :],
                                           rtol=1.e-6, atol=1.e-6)

    def test_upper_lightness_rolloff_is_soft_and_invertible(self):
        ja = .95 * cone.CUBE_WHITE_J
        wire = cone.pack([ja], [0.], [0.]).astype("f4")
        for stage, curve in (("output_rational", "rational"),
                             ("output_exponential", "exponential")):
            with self.subTest(stage=stage):
                xyz = self.compare(stage, wire, {"gamutSoftness": .2})
                output_state = cone.appearance(cone.from_xyz(xyz))
                expected = cone.soft_gamut_lightness(ja, .2, curve)
                self.assertLess(output_state.ja[0], ja)
                np.testing.assert_allclose(output_state.ja, expected, atol=2.e-3)
                restored = self.compare(stage, xyz, dict(gamutSoftness=.2, direction=1))
                self.assert_stage_close(restored, wire)

    def test_standard_output_saturation_limits(self):
        wire = cone.from_xyz(SAMPLES[:1])
        for stage in ("output_rational", "output_exponential"):
            self.compare(stage, wire, dict(saturationCompressionStrength=4., saturationKnee=1.99))
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for stage in ("output_rational", "output_exponential"):
            for controls in (dict(saturationCompressionStrength=-.01),
                             dict(saturationCompressionStrength=4.01),
                             dict(saturationCompressionStrength=float("nan")),
                             dict(saturationKnee=-.01), dict(saturationKnee=2.01)):
                with self.subTest(stage=stage, controls=controls):
                    np.testing.assert_allclose(oracle.run(stage, wire, controls, x=60),
                                               magenta[None, :], rtol=1.e-6)

    def test_output_gamut_projects_cube_faces_and_handles_endpoints(self):
        angles = np.deg2rad(np.arange(0., 360., 30.))
        neutrals = cone.from_xyz(np.array([-1., 0., 1., 1024., 2048.])[:, None] * cone.WHITE)
        for gamut in range(3):
            with self.subTest(gamut=gamut):
                to_rgb = cone.output_gamut_matrix(gamut)
                rays = []
                for ja in (.02, 40., .98 * cone.CUBE_WHITE_J):
                    for angle in angles:
                        direction = np.array([np.cos(angle), np.sin(angle)])
                        boundary, _ = cone.output_cube_boundary(ja, *direction, 16. * ja, to_rgb)
                        rays.append(cone.response(ja, *(direction * (boundary * 1.1))))
                wire = np.vstack((neutrals, rays)).astype("f4")
                settings = dict(outputGamut=gamut, gamutSoftness=.2)
                xyz = self.compare("output_rational", wire, settings)
                rgb = xyz @ to_rgb.T
                np.testing.assert_array_equal(xyz[:2], np.zeros((2, 3)))
                self.assertTrue(np.all(rgb[2:5] > 0.))
                self.assertTrue(np.all(rgb[2:5] < 1024.))
                self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)),
                                (rgb.min(), rgb.max()))
                faces = np.min(np.minimum(abs(rgb[5:]), abs(1024. - rgb[5:])), axis=1)
                self.assertGreater(np.max(faces), .01)
                if gamut == 0:
                    np.testing.assert_array_equal(
                        xyz, oracle.run("output_rational", wire, settings)
                    )

    def test_output_gamut_mapping_is_mandatory_and_interior_stays_unchanged(self):
        wire = cone.from_xyz(np.vstack((SAMPLES, cone.WHITE * 2048.))).astype("f4")
        for stage in ("output_rational", "output_exponential"):
            for amount in (0., 2.):
                settings = dict(saturationCompressionStrength=amount, gamutSoftness=.2)
                results = [self.compare(stage, wire, dict(settings, outputGamut=gamut))
                           for gamut in range(3)]
                for gamut, result in enumerate(results):
                    rgb = result @ cone.output_gamut_matrix(gamut).T
                    self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)),
                                    (gamut, rgb))
                self.assertGreater(max(np.max(np.abs(results[0] - results[1])),
                                       np.max(np.abs(results[0] - results[2]))), .01)

        interior = cone.from_xyz(np.array([[.18, .14, .12], [.2, .19, .18]])
                                 @ rgb_matrix("Linear Rec.709").T)
        for stage in ("output_rational", "output_exponential"):
            for gamut in range(3):
                controls = dict(outputGamut=gamut, saturationCompressionStrength=2., gamutSoftness=.2)
                actual = self.compare(stage, interior, controls)
                rgb = actual @ cone.output_gamut_matrix(gamut).T
                self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)),
                                (gamut, rgb.min(), rgb.max()))
                np.testing.assert_allclose(actual, cone.to_xyz(interior), atol=3.e-6, rtol=2.e-6)

    def test_soft_gamut_shoulder_uses_the_whole_ray(self):
        ja = 100.
        for gamut in range(3):
            radius, _ = cone.output_cube_boundary(ja, -1., 0., 4. * ja, cone.output_gamut_matrix(gamut))
            boundary = radius / ja
            for knee_ratio in (.4, 1.1):
                knee = knee_ratio * boundary
                saturation = boundary * np.array([.15, knee_ratio, .75, 1., 1.2, 3.])
                wire = cone.response(ja, -ja * saturation, 0.).astype("f4")
                for stage, curve in (("output_rational", "rational"),
                                     ("output_exponential", "exponential")):
                    for amount in (0., .0001, 2.):
                        with self.subTest(gamut=gamut, knee_ratio=knee_ratio, amount=amount,
                                          stage=stage):
                            settings = dict(outputGamut=gamut, saturationCompressionStrength=amount,
                                            saturationKnee=knee, gamutSoftness=.2)
                            xyz = self.compare(stage, wire, settings)
                            result = cone.appearance(cone.from_xyz(xyz))
                            mapped_ja = cone.soft_gamut_lightness(ja, .2, curve)
                            raw = np.array([cone.output_shoulder(value * ja, ja, amount, knee, curve) / ja
                                            for value in saturation])
                            expected = np.array([
                                cone.soft_gamut_chroma(mapped_ja, value * ja, -1., 0., .2,
                                                       curve, gamut) / mapped_ja
                                for value in raw
                            ])
                            np.testing.assert_allclose(result.ja, mapped_ja, atol=1.e-3)
                            np.testing.assert_allclose(result.q[:, 1] / mapped_ja, -expected,
                                                       atol=2.e-5, rtol=2.e-4)
                            np.testing.assert_allclose(result.q[:, 2] / mapped_ja, 0., atol=2.e-5)

    def test_output_saturation_compression_diagnoses_invalid_controls(self):
        wire = cone.from_xyz(SAMPLES[:1])
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for stage in ("output_rational", "output_exponential"):
            for settings in ({"saturationKnee": float("nan")}, {"saturationCompressionStrength": float("inf")},
                             {"saturationKnee": -.01}, {"saturationKnee": 2.01},
                             {"saturationCompressionStrength": -.01}, {"saturationCompressionStrength": 4.01},
                             {"subtractiveDensity": float("nan")},
                             {"subtractiveDensity": -.3001}, {"subtractiveDensity": .3001},
                             {"gamutSoftness": float("nan")}, {"gamutSoftness": -.01},
                             {"gamutSoftness": .501},
                             {"outputGamut": -1}, {"outputGamut": 3}):
                with self.subTest(stage=stage, settings=settings):
                    np.testing.assert_allclose(oracle.run(stage, wire, settings, x=60),
                                               magenta[None, :], rtol=1.e-6)

    def test_output_limit_switch_bypasses_gamut_and_softness(self):
        wire = cone.from_xyz(np.array([[2048., -512., 1536.], [1.2, .2, .1]])).astype("f4")
        for stage in ("output_rational", "output_exponential"):
            with self.subTest(stage=stage):
                open_result = oracle.run(stage, wire, dict(limitToGamut=0,
                                                            gamutSoftness=.5,
                                                            saturationCompressionStrength=0.))
                open_zero = oracle.run(stage, wire, dict(limitToGamut=0,
                                                          gamutSoftness=0.,
                                                          saturationCompressionStrength=0.))
                np.testing.assert_array_equal(open_result.view("u4"), open_zero.view("u4"))
                limited = oracle.run(stage, wire, dict(limitToGamut=1,
                                                        gamutSoftness=.5,
                                                        saturationCompressionStrength=0.))
                self.assertGreater(np.max(np.abs(limited - open_result)), 1.e-4)

    def test_invalid_hues_and_poles_propagate_to_output_diagnostic(self):
        wire = cone.from_xyz(SAMPLES[:3])
        marker = np.tile([400., 0., 400.], (len(wire), 1))
        np.testing.assert_array_equal(oracle.run("warp6", wire, {"radialHueOffset150": 181.}), marker)
        np.testing.assert_array_equal(oracle.run("adaptation", wire, {"toneSAdaptanceA": 1.e6}), marker)
        for stage in ("warp6", "tone_stage", "adaptation", "appearance"):
            with self.subTest(stage=stage):
                invalid = np.array([[400., 0., 0.], [0., -400., 0.], [0., 0., np.inf]])
                invalid = oracle.run(stage, invalid)
                np.testing.assert_array_equal(invalid, marker)
        for x, magnitude in ((0, .06), (60, 1.)):
            magenta = rgb_matrix("Linear Rec.709") @ [magnitude, 0., magnitude]
            np.testing.assert_allclose(oracle.run("output_rational", invalid, x=x),
                                       np.tile(magenta, (len(wire), 1)), rtol=1.e-6)
        np.testing.assert_array_equal(oracle.run("input_new", [[np.inf, 0., 0.]]), marker[:1])

    def test_nearest_representable_pole_and_finite_overflow(self):
        inner = np.nextafter(np.float32(400.), np.float32(0.))
        wire = np.array([[inner] * 3, [-inner] * 3], dtype="f4")
        output = self.compare("output_rational", wire, {})
        rgb = output @ cone.output_gamut_matrix(0).T
        self.assertTrue(np.isfinite(output).all())
        self.assertTrue(np.all((rgb >= -1.e-3) & (rgb <= 1024. + 1.e-3)),
                        (rgb.min(), rgb.max()))
        np.testing.assert_array_equal(oracle.run("input_new", [np.full(3, np.float32(1.e30))]),
                                      [[400., 0., 400.]])
        marker = np.array([[400., 0., 400.]], dtype="f4")
        # Strong positive gain can round a finite chart component onto a pole.
        probe = [[inner, -inner, 0.]]
        np.testing.assert_array_equal(oracle.run("appearance", probe,
                                                {"saturationContrast": 4.}), marker)


class ToneOverlayTests(unittest.TestCase):
    def screen(self, x, y, frame):
        """Convert normalized J to pixels in the lower-left square."""
        width, height = frame
        size = min(width, height) // 3
        padding = max(3, size // 32)
        start = max(1, size // 24) + padding
        maximum = ToneStage().nits_to_j(4000.)
        span = (size - 1 - 2 * padding) / maximum
        return np.rint(start + x * span).astype(int), np.rint(height - 1 - start - y * span).astype(int)

    def render(self, settings, x, y, frame, wire=(0., 0., 0.)):
        x, y = np.broadcast_arrays(x, y)
        return oracle.run("tone_stage", np.broadcast_to(wire, (x.size, 3)), settings,
                          x=x.ravel(), y=y.ravel(), width=frame[0], height=frame[1])

    def orange(self, pixels):
        r, g, b = pixels.T
        return (r > g) & (g > b) & (r - b > 1.)

    def test_curve_tracks_graded_neutrals_in_both_directions(self):
        frame = (2160, 3840)
        calibration = dict(inputShadows=1., inputMidtones=18., inputHighlights=2400.,
                           peakNits=2, blackCompression=1.7)
        tone = ToneStage(reference.tone_settings(calibration))
        measured = tone.nits_to_j([6., 70., 130., 540., 1300.])
        neutrals = cone.pack(100. * measured, 0., 0.)
        for fit in (-2, 1):
            for direction in (0, 1):
                with self.subTest(fit=fit, direction=direction):
                    settings = dict(calibration, remapFit=fit, direction=direction)
                    mapped = cone.enter(oracle.run("tone_stage", neutrals, settings)).ja / 100.
                    x, y = self.screen(measured, mapped, frame)
                    pixels = self.render(dict(settings, showToneCurve=1), x, y, frame)
                    self.assertTrue(self.orange(pixels).all(), (x, y, pixels))

    def test_overlay_bounds_identity_backdrop_and_invalid_pixels(self):
        for frame in ((1920, 1080), (1080, 1920)):
            with self.subTest(frame=frame):
                # A nonzero scene makes the translucent background measurable.
                wire = np.array([14., 14., 14.], dtype="f4")
                size = min(frame) // 3
                margin = size // 24
                top = frame[1] - size - margin
                x = [margin, margin - 1, margin + size, margin, margin]
                y = [top, top, top, top - 1, top + size]
                settings = dict(inputMidtones=50.)
                before = self.render(settings, x, y, frame, wire)
                disabled = self.render(dict(settings, showToneCurve=0), x, y, frame, wire)
                np.testing.assert_array_equal(disabled.view("u4"), before.view("u4"))
                enabled = self.render(dict(settings, showToneCurve=1), x, y, frame, wire)
                np.testing.assert_array_equal(enabled[1:].view("u4"), before[1:].view("u4"))
                self.assertTrue(np.all((0. < enabled[0]) & (enabled[0] < before[0])))
                on = dict(showToneCurve=1)
                black = self.render(on, x[0], y[0], frame)
                self.assertTrue(np.all(enabled[0] > black[0]))
                j = np.array([.3, .7, 1.4, 2.2])
                cx, cy = self.screen(j, j, frame)
                self.assertTrue(self.orange(self.render(on, cx, cy, frame)).all())
                self.assertFalse(self.orange(self.render(on, cx, cy + 12, frame)).any())
                invalid = self.render(on, cx, cy, frame, (400., 0., 0.))
                np.testing.assert_array_equal(invalid, np.tile([400., 0., 400.], (len(j), 1)))

    def test_declared_anchor_rings_and_fitted_dots(self):
        frame = (2160, 2160)
        scale = (min(frame) // 3) / 300.
        settings = dict(inputShadows=.2, inputMidtones=4., inputHighlights=3500.,
                        blackCompression=1., peakNits=2, remapFit=-2)
        tone = ToneStage(reference.tone_settings(settings))
        source, target = tone.source[1:], tone.target[1:]
        neutrals = cone.pack(100. * source, 0., 0.)
        angles = np.linspace(0., 2. * np.pi, 24, endpoint=False)
        mapped = cone.enter(oracle.run("tone_stage", neutrals, settings)).ja / 100.
        for direction in (0, 1):
            with self.subTest(direction=direction):
                active = dict(settings, direction=direction, showToneCurve=1)
                declared = (target, source) if direction else (source, target)
                actual = (mapped, source) if direction else (source, mapped)
                rx, ry = self.screen(*declared, frame)
                dx, dy = self.screen(*actual, frame)
                # The pale target ring is visible even when the dot and target coincide.
                ring_x = rx[:, None] + np.rint(4.25 * scale * np.cos(angles)).astype(int)
                ring_y = ry[:, None] + np.rint(4.25 * scale * np.sin(angles)).astype(int)
                ring = self.render(active, ring_x, ring_y, frame)
                pale = (np.min(ring, axis=1) > 5.) & (np.ptp(ring, axis=1) < 1.)
                self.assertTrue(np.all(pale.reshape(len(source), -1).sum(axis=1) >= 4))
                # The soft fit can miss an interior target by more than the ring radius.
                separation = np.hypot(dx - rx, dy - ry)
                self.assertGreater(np.max(separation), 4.25 * scale)
                dots = self.render(active, dx, dy, frame)
                self.assertTrue(self.orange(dots).all(), dots)

    def test_offscale_highlight_and_clipped_curve(self):
        frame = (1920, 1080)
        for direction in (0, 1):
            with self.subTest(direction=direction):
                settings = dict(showToneCurve=1, direction=direction, inputHighlights=10000., peakNits=2)
                tone = ToneStage(reference.tone_settings(settings))
                limit, peak = tone.nits_to_j([4000., 2000.])
                tip = (peak, limit) if direction else (limit, peak)
                cx, cy = self.screen(*tip, frame)
                self.assertTrue(self.orange(self.render(settings, cx, cy, frame))[0])
                # A 4000-nit output peak reached early must not flatten against the edge.
                short = dict(settings, inputHighlights=500., peakNits=3)
                end = tone.nits_to_j(500.)
                boundary = (limit, end) if direction else (end, limit)
                cx, cy = self.screen(*boundary, frame)
                self.assertTrue(self.orange(self.render(short, cx, cy, frame))[0])
                tail = tone.nits_to_j([2200., 3000.])
                edge = (limit, tail) if direction else (tail, limit)
                cx, cy = self.screen(*edge, frame)
                self.assertFalse(self.orange(self.render(short, cx, cy, frame)).any())
