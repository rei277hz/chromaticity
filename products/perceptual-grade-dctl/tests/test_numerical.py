"""Float32 Resolve entry points against independent float64 reference stages."""
import unittest

import numpy as np
from color_tools.perceptual_grade_reference.dctl_stages import ToneStage
from color_tools.perceptual_grade_reference.model import rgb_matrix
from tests.support import cone_reference as cone, dctl_reference as reference, oracle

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

    def test_input_output_keep_signed_hdr_and_use_the_physical_chart(self):
        neutral = np.array([[-2048.], [2048.]]) * reference.WHITE
        xyz = np.vstack([SAMPLES, neutral])
        wire = self.compare("input_new", xyz, {})
        output = self.compare("output_rational", wire, {"limitToGamut": 0})
        self.assertLess(np.max(output[-2]), -1024.)
        self.assertGreater(np.min(output[-1]), 1024.)
        self.assert_stage_close(output[-2:], neutral)
        self.compare("output_rational", [[210., 238., 263.], [-341., -293., -314.], [390., 389., 388.]], {"limitToGamut": 0})

    def test_output_hk_repair_toggle_preserves_and_repairs_signed_energy(self):
        wire = cone.pack([-30., -30., -5., 30.], [35., 0., 35., 35.], 0.).astype("f4")
        unguarded = cone.to_xyz(wire)
        controls = {"limitToGamut": 0}
        output_off = self.compare("output_rational", wire, controls)
        self.assert_stage_close(output_off, unguarded)
        output_on = self.compare("output_rational", wire, dict(controls, hkRepair=1))
        self.assertTrue(np.all(np.max(abs(output_on[[0, 2]] - unguarded[[0, 2]]), axis=-1) > 1.e-4))
        self.assert_stage_close(output_on[[1, 3]], unguarded[[1, 3]])
        expected = cone.output(wire, limit=False, hk_repair=True)
        self.assert_stage_close(output_on, expected)

        mapped_controls = dict(hkRepair=1, saturationCompressionAmount=1. / .45, saturationKnee=.2,
                               limitToGamut=0)
        for stage in ("output_rational", "output_exponential"):
            with self.subTest(stage=stage):
                mapped = self.compare(stage, wire, mapped_controls)
                curve = "rational" if stage == "output_rational" else "exponential"
                expected_mapped = cone.output(wire, amount=1. / .45, knee=.2,
                                              curve=curve, limit=False, hk_repair=True)
                self.assert_stage_close(mapped, expected_mapped)

        # Export repair would collapse negative energy here. Warp carries it through.
        spreads = {f"{axis}Spread{angle}": 25. for axis in ("radial", "perpendicular")
                   for angle in range(30, 360, 60)}
        warped = oracle.run("warp6", wire[[0, 2]], spreads)
        self.assertTrue(np.all(warped != wire[[0, 2]]))
        np.testing.assert_allclose(cone.enter(warped).ja, [-30., -5.], atol=1.e-4)

    def test_output_saturation_compression_preserves_unguarded_appearance(self):
        chromatic = cone.response([30., 30., -65., -5.], [2., 24., 16., 27.], [1., -18., -12., 21.])
        neutral = cone.from_xyz(np.array([-2048., 2048.])[:, None] * cone.WHITE)
        # The weighted achromatic response 2R + G + .05B is exactly zero.
        wire = np.vstack((chromatic, neutral, [1., -2., 0.], [0., 0., 0.])).astype("f4")
        baseline = self.compare("output_rational", wire, {"limitToGamut": 0})
        np.testing.assert_array_equal(
            self.compare("output_rational", wire,
                         dict(limitToGamut=0, saturationCompressionAmount=0.)), baseline)
        for stage in ("output_rational", "output_exponential"):
            with self.subTest(stage=stage):
                settings = dict(limitToGamut=0, saturationKnee=.2, saturationCompressionAmount=2.)
                compressed = self.compare(stage, wire, settings)
                unchanged = [0, 4, 5, 7]
                np.testing.assert_array_equal(compressed[unchanged], baseline[unchanged])
                np.testing.assert_array_equal(compressed[[6]], np.zeros((1, 3)))
                self.assertGreater(np.max(abs(compressed[3])), 1.e-4)
                self.assertTrue(np.all(np.max(abs(baseline[[3, 6]]), axis=-1) > 1.e-6))

                source = cone.appearance(wire[1:3])
                result = cone.appearance(cone.from_xyz(compressed[1:3]))
                before = np.linalg.norm(source.q[:, 1:], axis=-1)
                after = np.linalg.norm(result.q[:, 1:], axis=-1)
                np.testing.assert_allclose(result.ja, source.ja, atol=2.e-3)
                np.testing.assert_allclose(result.q[:, 1:] / after[:, None],
                                           source.q[:, 1:] / before[:, None], atol=2.e-4)
                self.assertTrue(np.all(after < before))
                self.assertTrue(np.all(after / abs(result.ja) < .2 + .5))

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
                xyz = self.compare(stage, wire, dict(limitToGamut=0, saturationKnee=knee,
                                                     saturationCompressionAmount=amount))
                actual = cone.appearance(cone.from_xyz(xyz))
                actual_saturation = np.hypot(actual.q[:, 1], actual.q[:, 2]) / np.abs(actual.ja)
                expected = np.array([cone.output_shoulder(value * 40., 40., amount, knee, curve) / 40.
                                     for value in saturation])
                np.testing.assert_allclose(actual_saturation, expected, atol=2.e-5, rtol=2.e-4)
                np.testing.assert_allclose(actual.ja, ja, atol=2.e-3)
                results.append(actual_saturation)
            np.testing.assert_allclose(results[0], saturation, atol=2.e-5, rtol=2.e-4)
            self.assertTrue(np.all(np.diff(np.stack(results), axis=0)[:, saturation > knee] <= 1.e-6))
            np.testing.assert_allclose(results[-1][saturation <= knee], saturation[saturation <= knee],
                                       atol=2.e-5, rtol=2.e-4)
            outputs[curve] = results[3]
        self.assertNotAlmostEqual(outputs["rational"][4], outputs["exponential"][4], places=3)
        for curve in ("rational", "exponential"):
            self.assertAlmostEqual(cone.output_shoulder(40. * 1.e9, 40., 2., knee, curve) / 40.,
                                   knee + .5, places=8)
        np.testing.assert_array_equal(baseline, self.compare("output_exponential", wire,
                                                              {"limitToGamut": 0}))

    def test_appearance_density_has_c1_knee_and_is_independent(self):
        knee = .4
        saturation = np.array([0., knee - 1.e-4, knee, knee + 1.e-4, .8, 1.])
        ja = np.full_like(saturation, 40.)
        wire = cone.pack(ja, saturation * ja, 0.).astype("f4")
        settings = dict(subtractiveDensity=.8, densityKnee=knee)

        for stage in ("appearance_density_after", "appearance_density_after_gradual"):
            with self.subTest(stage=stage):
                baseline = cone.enter(self.compare(
                    stage, wire, dict(settings, subtractiveDensity=0.)))
                baseline_chroma = np.hypot(baseline.q[:, 1], baseline.q[:, 2])
                baseline_saturation = np.divide(
                    baseline_chroma, np.abs(baseline.ja), out=np.zeros_like(baseline_chroma),
                    where=np.abs(baseline.ja) > 0.)
                ramp = np.maximum(baseline_saturation - knee, 0.) / .4
                if stage == "appearance_density_after":
                    weight = 1. - np.exp(-(ramp * ramp))
                else:
                    weight = ramp * ramp / (1. + ramp * ramp)
                expected_gain = 10. ** (-settings["subtractiveDensity"] * weight)
                result = self.compare(stage, wire, settings)
                actual = cone.enter(result)
                np.testing.assert_allclose(actual.ja, baseline.ja * expected_gain,
                                           rtol=1.e-3, atol=1.e-4)
                result_chroma = np.hypot(actual.q[:, 1], actual.q[:, 2])
                selected = baseline_chroma > 0.
                np.testing.assert_allclose(result_chroma[selected] / baseline_chroma[selected],
                                           expected_gain[selected], rtol=1.e-3, atol=1.e-4)
                self.assertLess(abs(actual.ja[2] - baseline.ja[2]), 2.e-3)

    def test_appearance_density_after_variants_round_trip_and_differ(self):
        wire = cone.pack(np.array([35., 50., 80.]), np.array([28., -45., 72.]),
                         np.array([12., 20., -24.])).astype("f4")
        controls = dict(densityKnee=.4, saturationContrast=2.4, saturationPivot=.25,
                        shadowChroma=.5, highlightChroma=-.4)
        results = {}
        for stage in ("appearance_density_after", "appearance_density_after_gradual"):
            for amount in (-1., 1.):
                with self.subTest(stage=stage, amount=amount):
                    settings = dict(controls, subtractiveDensity=amount)
                    forward = self.compare(stage, wire, settings)
                    reverse = self.compare(stage, forward, dict(settings, direction=1))
                    self.assert_stage_close(reverse, wire)
                    if amount == 1.:
                        results[stage] = forward
        self.assertGreater(np.max(abs(results["appearance_density_after"] -
                                       results["appearance_density_after_gradual"])), 1.e-3)

        zero_lightness = cone.pack([0., 0.], [20., -15.], [12., 22.]).astype("f4")
        for stage in ("appearance_density_after", "appearance_density_after_gradual"):
            for amount in (-1., 1.):
                settings = dict(controls, subtractiveDensity=amount)
                forward = self.compare(stage, zero_lightness, settings)
                self.assertLess(np.max(abs(cone.enter(forward).ja)), 2.e-3)
                reverse = self.compare(stage, forward, dict(settings, direction=1))
                self.assert_stage_close(reverse, zero_lightness)

    def test_gradual_after_density_curve_and_reverse(self):
        knee = .4
        saturation = np.array([.2, knee, knee + 1.e-4, .8, 1., 2.])
        ja = np.full_like(saturation, 40.)
        wire = cone.pack(ja, saturation * ja, 0.).astype("f4")
        settings = dict(subtractiveDensity=.8, densityKnee=knee,
                        saturationContrast=1.8, saturationPivot=.35,
                        shadowChroma=.3, highlightChroma=-.2)
        baseline_settings = dict(settings, subtractiveDensity=0.)
        baseline = cone.enter(self.compare("appearance_density_after_gradual", wire, baseline_settings))
        baseline_chroma = np.hypot(baseline.q[:, 1], baseline.q[:, 2])
        baseline_saturation = np.divide(
            baseline_chroma, np.abs(baseline.ja), out=np.zeros_like(baseline_chroma),
            where=np.abs(baseline.ja) > 0.)
        result = self.compare("appearance_density_after_gradual", wire, settings)
        actual = cone.enter(result)
        ramp = np.maximum(baseline_saturation - knee, 0.) / .4
        weight = ramp * ramp / (1. + ramp * ramp)
        expected_gain = 10. ** (-settings["subtractiveDensity"] * weight)
        np.testing.assert_allclose(actual.ja, baseline.ja * expected_gain, rtol=1.e-3, atol=1.e-4)
        actual_chroma = np.hypot(actual.q[:, 1], actual.q[:, 2])
        np.testing.assert_allclose(actual_chroma, baseline_chroma * expected_gain,
                                   rtol=1.e-3, atol=1.e-4)
        fast_weight = 1. - np.exp(-(ramp * ramp))
        self.assertTrue(np.all(weight[baseline_saturation >= knee] <=
                                fast_weight[baseline_saturation >= knee]))

        reverse = self.compare("appearance_density_after_gradual", result,
                               dict(settings, direction=1))
        self.assert_stage_close(reverse, wire)

    def test_standard_output_saturation_limits(self):
        wire = cone.from_xyz(SAMPLES[:1])
        for stage in ("output_rational", "output_exponential"):
            self.compare(stage, wire, dict(saturationCompressionAmount=4., saturationKnee=1.99))
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for stage in ("output_rational", "output_exponential"):
            for controls in (dict(saturationCompressionAmount=-.01),
                             dict(saturationCompressionAmount=4.01),
                             dict(saturationCompressionAmount=float("nan")),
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
                settings = dict(outputGamut=gamut)
                xyz = self.compare("output_rational", wire, settings)
                rgb = xyz @ to_rgb.T
                np.testing.assert_array_equal(xyz[:2], np.zeros((2, 3)))
                np.testing.assert_allclose(rgb[2:5], np.tile([[1.], [1024.], [1024.]], (1, 3)),
                                           rtol=2.e-6)
                self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)),
                                (rgb.min(), rgb.max()))
                faces = np.min(np.minimum(abs(rgb[5:]), abs(1024. - rgb[5:])), axis=1)
                self.assertLess(np.max(faces), .002)
                if gamut == 0:
                    np.testing.assert_array_equal(
                        xyz, oracle.run("output_rational", wire, {})
                    )

    def test_output_gamut_bypass_and_interior_identity(self):
        wire = cone.from_xyz(np.vstack((SAMPLES, cone.WHITE * 2048.))).astype("f4")
        for stage in ("output_rational", "output_exponential"):
            for amount in (0., 2.):
                settings = dict(limitToGamut=0, saturationCompressionAmount=amount)
                results = [self.compare(stage, wire, dict(settings, outputGamut=gamut))
                           for gamut in range(3)]
                np.testing.assert_array_equal(results[0], results[1])
                np.testing.assert_array_equal(results[0], results[2])
                self.assertGreater(results[0][-1, 1], 1024.)

        interior = cone.from_xyz(np.array([[.18, .14, .12], [2., 1.9, 1.8]]) @ rgb_matrix("Linear Rec.709").T)
        for stage in ("output_rational", "output_exponential"):
            for gamut in range(3):
                controls = dict(outputGamut=gamut, saturationCompressionAmount=2.)
                open_controls = dict(controls, limitToGamut=0)
                expected = self.compare(stage, interior, open_controls)
                actual = self.compare(stage, interior, controls)
                np.testing.assert_array_equal(actual, expected)

    def test_gamut_limited_shoulder_uses_the_whole_ray(self):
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
                            settings = dict(outputGamut=gamut, saturationCompressionAmount=amount,
                                            saturationKnee=knee)
                            xyz = self.compare(stage, wire, settings)
                            result = cone.appearance(cone.from_xyz(xyz))
                            raw = np.array([cone.output_shoulder(value * ja, ja, amount, knee, curve) / ja
                                            for value in saturation])
                            expected = np.minimum(raw, boundary)
                            np.testing.assert_allclose(result.ja, ja, atol=1.e-3)
                            np.testing.assert_allclose(result.q[:, 1] / ja, -expected,
                                                       atol=2.e-5, rtol=2.e-4)
                            np.testing.assert_allclose(result.q[:, 2] / ja, 0., atol=2.e-5)

    def test_appearance_subtractive_density_validates_controls_even_when_zero(self):
        wire = cone.from_xyz(SAMPLES[:1])
        diagnostic = np.array([[400., 0., 400.]])
        for stage in ("appearance_density_after", "appearance_density_after_gradual"):
            for settings in ({"subtractiveDensity": float("nan")}, {"subtractiveDensity": float("inf")},
                             {"subtractiveDensity": -1.0001}, {"subtractiveDensity": 1.0001},
                             {"densityKnee": float("nan")}, {"densityKnee": 2.01}):
                with self.subTest(stage=stage, settings=settings):
                    np.testing.assert_array_equal(oracle.run(stage, wire, settings, x=60), diagnostic)
        for settings in ({"hkRepair": -1}, {"hkRepair": 2}):
            with self.subTest(settings=settings):
                magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
                np.testing.assert_allclose(oracle.run("output_rational", wire, settings, x=60),
                                           magenta[None, :], rtol=1.e-6)

    def test_output_saturation_compression_diagnoses_invalid_controls(self):
        wire = cone.from_xyz(SAMPLES[:1])
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for stage in ("output_rational", "output_exponential"):
            for settings in ({"saturationKnee": float("nan")}, {"saturationCompressionAmount": float("inf")},
                             {"saturationKnee": -.01}, {"saturationKnee": 2.01},
                             {"saturationCompressionAmount": -.01}, {"saturationCompressionAmount": 4.01},
                             {"limitToGamut": 2}, {"outputGamut": -1},
                             {"outputGamut": 3, "limitToGamut": 0}):
                with self.subTest(stage=stage, settings=settings):
                    np.testing.assert_allclose(oracle.run(stage, wire, settings, x=60),
                                               magenta[None, :], rtol=1.e-6)

    def test_invalid_hues_and_poles_propagate_to_output_diagnostic(self):
        wire = cone.from_xyz(SAMPLES[:3])
        marker = np.tile([400., 0., 400.], (len(wire), 1))
        np.testing.assert_array_equal(oracle.run("warp6", wire, {"radialHueOffset150": 181.}), marker)
        np.testing.assert_array_equal(oracle.run("adaptation", wire, {"toneSAdaptanceA": 1.e6}), marker)
        for stage in ("warp6", "tone_stage", "adaptation", "appearance_density_after",
                      "appearance_density_after_gradual"):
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
        output = self.compare("output_rational", wire, {"limitToGamut": 0})
        np.testing.assert_array_equal(oracle.run("input_new", output), wire)
        self.assertGreater(np.min(output[0]), 1.e18)
        np.testing.assert_array_equal(oracle.run("input_new", [np.full(3, np.float32(1.e30))]),
                                      [[400., 0., 400.]])
        marker = np.array([[400., 0., 400.]], dtype="f4")
        # Strong positive gain can round a finite chart component onto a pole.
        probe = [[inner, -inner, 0.]]
        np.testing.assert_array_equal(oracle.run("appearance_density_after", probe,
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
