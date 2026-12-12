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
        output = self.compare("output_new", wire, {"subtractiveDensity": 0., "limitToGamut": 0})
        self.assertLess(np.max(output[-2]), -1024.)
        self.assertGreater(np.min(output[-1]), 1024.)
        self.assert_stage_close(output[-2:], neutral)
        self.compare("output_new", [[210., 238., 263.], [-341., -293., -314.], [390., 389., 388.]], {"limitToGamut": 0})

    def test_output_repairs_final_signed_energy(self):
        wire = cone.pack([-30., -30., -5., 30.], [35., 0., 35., 35.], 0.).astype("f4")
        unguarded = cone.to_xyz(wire)
        output = self.compare("output_new", wire, {"subtractiveDensity": 0., "limitToGamut": 0})
        self.assertTrue(np.all(np.max(abs(output[[0, 2]] - unguarded[[0, 2]]), axis=-1) > 1.e-4))
        self.assert_stage_close(output[[1, 3]], unguarded[[1, 3]])

        # Export repair would collapse negative energy here. Warp carries it through.
        spreads = {f"{axis}Spread{angle}": 25. for axis in ("radial", "perpendicular")
                   for angle in range(30, 360, 60)}
        warped = oracle.run("warp6", wire[[0, 2]], spreads)
        self.assertTrue(np.all(warped != wire[[0, 2]]))
        np.testing.assert_allclose(cone.enter(warped).ja, [-30., -5.], atol=1.e-4)

    def test_output_saturation_compression_uses_repaired_physical_appearance(self):
        chromatic = cone.response([30., 30., -65., -5.], [2., 24., 16., 27.], [1., -18., -12., 21.])
        neutral = cone.from_xyz(np.array([-2048., 2048.])[:, None] * cone.WHITE)
        # The weighted achromatic response 2R + G + .05B is exactly zero.
        wire = np.vstack((chromatic, neutral, [1., -2., 0.], [0., 0., 0.])).astype("f4")
        baseline = self.compare("output_new", wire, {"subtractiveDensity": 0., "limitToGamut": 0})
        settings = dict(limitToGamut=0, subtractiveDensity=0., saturationKnee=.2, saturationCeiling=.65)
        np.testing.assert_array_equal(self.compare("output_new", wire, settings), baseline)
        compressed = self.compare("output_new", wire, dict(settings, saturationCompression=1))
        unchanged = [0, 4, 5, 7]
        np.testing.assert_array_equal(compressed[unchanged], baseline[unchanged])
        np.testing.assert_array_equal(compressed[[3, 6]], np.zeros((2, 3)))
        self.assertTrue(np.all(np.max(abs(baseline[[3, 6]]), axis=-1) > 1.e-6))

        source = cone.appearance(wire[1:3])
        result = cone.appearance(cone.from_xyz(compressed[1:3]))
        before = np.linalg.norm(source.q[:, 1:], axis=-1)
        after = np.linalg.norm(result.q[:, 1:], axis=-1)
        np.testing.assert_allclose(result.ja, source.ja, atol=2.e-3)
        np.testing.assert_allclose(result.q[:, 1:] / after[:, None],
                                   source.q[:, 1:] / before[:, None], atol=2.e-4)
        self.assertTrue(np.all(after < before))
        self.assertTrue(np.all(after / abs(result.ja) < settings["saturationCeiling"]))

    def test_output_hk_lift_variants_follow_compression_and_gamut_reductions(self):
        compression_wire = cone.response(40., 50., 25.).astype("f4")[None, :]
        compression = dict(subtractiveDensity=0., limitToGamut=0, saturationCompression=1,
                           saturationKnee=.2, saturationCeiling=.65)
        compression_results = {}
        for variant in ("output_source_energy", "output_open"):
            with self.subTest(variant=variant, path="compression"):
                result = self.compare(variant, compression_wire, compression)
                chart = cone.appearance(cone.from_xyz(result))
                baseline = cone.appearance(cone.from_xyz(
                    self.compare("output_new", compression_wire, compression)))
                self.assertGreater(chart.ja[0], baseline.ja[0])
                compression_results[variant] = result
        self.assertGreater(np.max(abs(compression_results["output_open"]
                                      - compression_results["output_source_energy"])), 1.e-4)

        ja = 40.
        direction = np.array([.8, .6])
        for gamut in range(3):
            boundary, _ = cone.output_cube_boundary(ja, *direction, 4. * ja,
                                                    cone.output_gamut_matrix(gamut))
            wire = cone.response(ja, *(direction * boundary * 1.2)).astype("f4")[None, :]
            settings = dict(subtractiveDensity=0., limitToGamut=1, outputGamut=gamut)
            outputs = {}
            for variant in ("output_source_energy", "output_open"):
                with self.subTest(variant=variant, gamut=gamut, path="gamut"):
                    result = self.compare(variant, wire, settings)
                    mapped_rgb = result @ cone.output_gamut_matrix(gamut).T
                    self.assertTrue(np.all((mapped_rgb >= -2.e-5) & (mapped_rgb <= 1024. + 2.e-4)))
                    chart = cone.appearance(cone.from_xyz(result))
                    source = cone.appearance(wire)
                    self.assertGreater(chart.ja[0], source.ja[0])
                    outputs[variant] = result
            self.assertGreater(np.max(abs(outputs["output_open"] - outputs["output_source_energy"])),
                               1.e-4)

    def test_saturated_color_lift_strength_scales_extra_lightness(self):
        wire = cone.response(40., 50., 25.).astype("f4")[None, :]
        settings = dict(subtractiveDensity=0., limitToGamut=0, saturationCompression=1,
                        saturationKnee=.2, saturationCeiling=.65)
        for variant in ("output_source_energy", "output_open"):
            heights = []
            for strength in (0., 1., 2.):
                with self.subTest(variant=variant, strength=strength):
                    result = self.compare(variant, wire,
                                          dict(settings, saturatedColorLiftStrength=strength))
                    heights.append(cone.appearance(cone.from_xyz(result)).ja[0])
            self.assertLess(heights[0], heights[1])
            self.assertLess(heights[1], heights[2])

        dark_wire = cone.response(-5., 35., 21.).astype("f4")[None, :]
        dark_settings = dict(subtractiveDensity=0., limitToGamut=0, saturationCompression=1,
                             saturationKnee=.2, saturationCeiling=.65)
        without_lift = self.compare("output_open", dark_wire,
                                    dict(dark_settings, saturatedColorLiftStrength=0.))
        with_strong_lift = self.compare("output_open", dark_wire,
                                        dict(dark_settings, saturatedColorLiftStrength=2.))
        without_lift_ja = cone.appearance(cone.from_xyz(without_lift)).ja[0]
        with_strong_lift_ja = cone.appearance(cone.from_xyz(with_strong_lift)).ja[0]
        self.assertLess(without_lift_ja, 0.)
        self.assertGreater(with_strong_lift_ja, 0.)

    def test_hk_lift_variants_keep_signed_identity_and_zero_energy_bound(self):
        signed_wire = cone.response([-30., -5.], [35., 27.], [0., 21.]).astype("f4")
        open_controls = dict(subtractiveDensity=0., saturationCompression=0, limitToGamut=0)
        expected_signed = cone.to_xyz(signed_wire.astype(np.float64))
        for variant in ("output_source_energy", "output_open"):
            with self.subTest(variant=variant, path="signed-identity"):
                result = self.compare(variant, signed_wire, open_controls)
                self.assert_stage_close(result, expected_signed)

        zero_energy_wire = np.array([[1., -2., 0.]], dtype="f4")
        compressed = dict(subtractiveDensity=0., saturationCompression=1, saturationKnee=.2,
                          saturationCeiling=.65, limitToGamut=0)
        source_energy = self.compare("output_source_energy", zero_energy_wire, compressed)
        open_lift = self.compare("output_open", zero_energy_wire, compressed)
        source_energy_ja = cone.appearance(cone.from_xyz(source_energy)).ja[0]
        open_ja = cone.appearance(cone.from_xyz(open_lift)).ja[0]
        self.assertAlmostEqual(source_energy_ja, 0., delta=2.e-5)
        self.assertGreater(open_ja, 1.e-3)

        density_lifts = []
        for amount in (-.4, 1.):
            result = self.compare("output_open", zero_energy_wire,
                                  dict(compressed, subtractiveDensity=amount))
            density_lifts.append(cone.appearance(cone.from_xyz(result)).ja[0])
        self.assertGreater(density_lifts[0], open_ja)
        self.assertGreater(open_ja, density_lifts[1])

    def test_hk_lift_source_energy_is_measured_after_density(self):
        density = dict(subtractiveDensity=.7, limitToGamut=0, saturationCompression=1,
                       saturationKnee=.2, saturationCeiling=.65)
        wire = cone.response(40., 52., 24.).astype("f4")[None, :]
        lift_deltas = []
        for amount in (0., density["subtractiveDensity"]):
            settings = dict(density, subtractiveDensity=amount)
            lifted = self.compare("output_source_energy", wire, settings)
            baseline = self.compare("output_new", wire, settings)
            lifted_ja = cone.appearance(cone.from_xyz(lifted)).ja[0]
            baseline_ja = cone.appearance(cone.from_xyz(baseline)).ja[0]
            lift_deltas.append(lifted_ja - baseline_ja)
        self.assertGreater(lift_deltas[0], 0.)
        self.assertGreater(lift_deltas[1], 0.)
        self.assertLess(lift_deltas[1], lift_deltas[0])

        near_zero = cone.response(np.array([0., .001, .01, .1]), 25., 15.).astype("f4")
        near_zero_output = self.compare("output_source_energy", near_zero,
                                        dict(density, subtractiveDensity=0.))
        near_zero_ja = cone.appearance(cone.from_xyz(near_zero_output)).ja
        self.assertEqual(near_zero_ja[0], 0.)
        self.assertTrue(np.all(np.diff(near_zero_ja) > 0.))
        self.assertLess(near_zero_ja[-1], .2)

    def test_output_density_is_gated_by_compression_and_scales_lightness_and_chroma(self):
        ja = np.array([24., 24., 24., 24., 24., -65.])
        chroma = np.array([0., 1.2, 4.8, 12., 48., 20.])
        wire = cone.response(ja, chroma * .8, chroma * .6).astype("f4")
        controls = dict(limitToGamut=0, saturationCompression=1,
                        saturationKnee=.2, saturationCeiling=.65)
        no_density = self.compare("output_new", wire,
                                  dict(controls, subtractiveDensity=0.))
        baseline = cone.appearance(cone.from_xyz(no_density))
        saturation = chroma / abs(ja)
        knee = controls["saturationKnee"]
        width = controls["saturationCeiling"] - knee
        excess = np.maximum(saturation - knee, 0.)
        mapped = np.minimum(saturation, knee) + width * excess / (width + excess)
        weight = np.divide(saturation - mapped, saturation, out=np.zeros_like(chroma),
                           where=saturation > 0.)

        for amount in (-.4, 1.):
            with self.subTest(amount=amount):
                settings = dict(controls, subtractiveDensity=amount)
                result_xyz = self.compare("output_new", wire, settings)
                result = cone.appearance(cone.from_xyz(result_xyz))
                gain = 10. ** (-amount * weight)
                np.testing.assert_allclose(result.ja / baseline.ja, gain,
                                           rtol=8.e-4, atol=8.e-5)
                result_chroma = np.linalg.norm(result.q[:, 1:], axis=-1)
                np.testing.assert_allclose(result_chroma / abs(result.ja), mapped,
                                           rtol=8.e-4, atol=8.e-5)
                np.testing.assert_allclose(result.q[:, 1:], baseline.q[:, 1:] * gain[:, None],
                                           rtol=8.e-4, atol=3.e-4)
                np.testing.assert_array_equal(np.sign(result.ja), np.sign(ja))
                np.testing.assert_array_equal(result_xyz[:3], no_density[:3])

        for stage in ("output_new", "output_source_energy", "output_open"):
            reset = self.compare(stage, wire, dict(limitToGamut=0))
            for amount in (-.4, 0., 1.):
                disabled = self.compare(stage, wire, dict(limitToGamut=0, subtractiveDensity=amount))
                np.testing.assert_array_equal(disabled, reset)

    def test_output_density_and_shoulder_are_continuous_at_knee_and_safe_at_zero(self):
        knee = .2
        saturation = np.array([knee - 1.e-5, knee, knee + 1.e-5])
        wire = cone.response(40., saturation * 40., 0.).astype("f4")
        controls = dict(subtractiveDensity=.8, saturationCompression=1,
                        saturationKnee=knee, saturationCeiling=.65, limitToGamut=0)
        for stage in ("output_new", "output_source_energy", "output_open"):
            result = self.compare(stage, wire, controls)
            chart = cone.appearance(cone.from_xyz(result))
            self.assertLess(np.ptp(chart.ja), 2.e-3)
            self.assertLess(np.max(abs(np.diff(result, axis=0))), 1.e-4)

        zero_lightness = cone.response(np.array([0., .001, .01, .1]), 25., 15.).astype("f4")
        black = self.compare("output_new", zero_lightness, controls)
        black_chart = cone.appearance(cone.from_xyz(black))
        self.assertEqual(black_chart.ja[0], 0.)
        self.assertTrue(np.all(np.isfinite(black)))
        self.assertTrue(np.all(np.diff(black_chart.ja) > 0.))
        self.assertLess(abs(black_chart.ja[-1]), .2)

    def test_negative_density_orders_fixed_chroma_lightness_ramps(self):
        wire = cone.response(np.geomspace(.1, 300., 512), 24., -18.)
        for knee, ceiling in ((0., 2.), (.7, .9), (1.99, 2.)):
            with self.subTest(knee=knee, ceiling=ceiling):
                controls = dict(saturationCompression=1, subtractiveDensity=-.4,
                                saturationKnee=knee, saturationCeiling=ceiling, limitToGamut=0)
                xyz = self.compare("output_new", wire, controls)
                self.assertTrue(np.all(np.diff(cone.appearance(cone.from_xyz(xyz)).ja) > 0.))

    def test_density_uses_nominal_shoulder_before_gamut_limiting(self):
        wire = cone.response(60., -120., 0.)[None, :]
        settings = dict(saturationCompression=1, subtractiveDensity=-.4,
                        saturationKnee=.2, saturationCeiling=1.8)
        unlimited = self.compare("output_new", wire, dict(settings, limitToGamut=0))
        nominal = cone.appearance(cone.from_xyz(unlimited))
        for gamut in range(3):
            with self.subTest(gamut=gamut):
                xyz = self.compare("output_new", wire, dict(settings, outputGamut=gamut))
                rgb = xyz @ cone.output_gamut_matrix(gamut).T
                self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)))
                result = cone.appearance(cone.from_xyz(xyz))
                np.testing.assert_allclose(result.ja, nominal.ja, atol=1.e-3)
                self.assertLess(abs(result.q[0, 1]), abs(nominal.q[0, 1]))

    def test_standard_output_saturation_limits(self):
        wire = cone.from_xyz(SAMPLES[:1])
        self.compare("output_new", wire, dict(saturationCompression=1, subtractiveDensity=0.,
                                              saturationKnee=1.99, saturationCeiling=2.))
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for controls in (dict(saturationCeiling=2.01),
                         dict(saturationKnee=2., saturationCeiling=2.)):
            with self.subTest(controls=controls):
                np.testing.assert_allclose(oracle.run("output_new", wire, controls, x=60),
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
                settings = dict(outputGamut=gamut, subtractiveDensity=0.)
                for stage in ("output_new", "output_source_energy", "output_open"):
                    with self.subTest(stage=stage):
                        xyz = self.compare(stage, wire, settings)
                        rgb = xyz @ to_rgb.T
                        np.testing.assert_array_equal(xyz[:2], np.zeros((2, 3)))
                        np.testing.assert_allclose(rgb[2:5], np.tile([[1.], [1024.], [1024.]], (1, 3)),
                                                   rtol=2.e-6)
                        self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)),
                                        (stage, rgb.min(), rgb.max()))
                        faces = np.min(np.minimum(abs(rgb[5:]), abs(1024. - rgb[5:])), axis=1)
                        face_tolerance = .002 if stage == "output_new" else .003
                        self.assertLess(np.max(faces), face_tolerance)
                        if gamut == 0 and stage == "output_new":
                            np.testing.assert_array_equal(
                                xyz, oracle.run("output_new", wire, {"subtractiveDensity": 0.})
                            )

    def test_output_gamut_bypass_and_interior_identity(self):
        wire = cone.from_xyz(np.vstack((SAMPLES, cone.WHITE * 2048.))).astype("f4")
        for compression in (0, 1):
            settings = dict(limitToGamut=0, subtractiveDensity=.25, saturationCompression=compression)
            results = [self.compare("output_new", wire, dict(settings, outputGamut=gamut))
                       for gamut in range(3)]
            np.testing.assert_array_equal(results[0], results[1])
            np.testing.assert_array_equal(results[0], results[2])
            self.assertGreater(results[0][-1, 1], 1024.)

        interior = cone.from_xyz(np.array([[.18, .14, .12], [2., 1.9, 1.8]]) @ rgb_matrix("Linear Rec.709").T)
        base = {"subtractiveDensity": .2}
        for gamut in range(3):
            for compression in (0, 1):
                controls = dict(base, outputGamut=gamut, saturationCompression=compression)
                open_controls = dict(controls, limitToGamut=0)
                expected = self.compare("output_new", interior, open_controls)
                actual = self.compare("output_new", interior, controls)
                np.testing.assert_array_equal(actual, expected)

    def test_gamut_limited_shoulder_uses_the_whole_ray(self):
        ja = 100.
        for gamut in range(3):
            radius, _ = cone.output_cube_boundary(ja, -1., 0., 4. * ja, cone.output_gamut_matrix(gamut))
            boundary = radius / ja
            for knee_ratio, ceiling_ratio in ((.4, .8), (.4, 1.), (.4, 1.3), (1., 1.3), (1.1, 1.3)):
                with self.subTest(gamut=gamut, knee=knee_ratio, ceiling=ceiling_ratio):
                    knee, ceiling = knee_ratio * boundary, ceiling_ratio * boundary
                    saturation = boundary * np.array([.15, knee_ratio, .75, 1., 1.2, 3.])
                    wire = cone.response(ja, -ja * saturation, 0.).astype("f4")
                    settings = dict(outputGamut=gamut, subtractiveDensity=0., saturationCompression=1,
                                    saturationKnee=knee, saturationCeiling=ceiling)
                    xyz = self.compare("output_new", wire, settings)
                    result = cone.appearance(cone.from_xyz(xyz))
                    expected = np.minimum(saturation, boundary)
                    width = min(ceiling, boundary) - knee
                    if width > 0.:
                        excess = np.maximum(0., saturation - knee)
                        expected = np.minimum(saturation, knee) + width * excess / (width + excess)
                    np.testing.assert_allclose(result.ja, ja, atol=1.e-3)
                    np.testing.assert_allclose(result.q[:, 1] / ja, -expected, atol=2.e-5, rtol=2.e-4)
                    np.testing.assert_allclose(result.q[:, 2] / ja, 0., atol=2.e-5)

    def test_output_subtractive_density_validates_controls_even_when_off(self):
        wire = cone.from_xyz(SAMPLES[:1])
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for settings in ({"subtractiveDensity": float("nan")}, {"subtractiveDensity": float("inf")},
                         {"subtractiveDensity": -.4001}, {"subtractiveDensity": 1.0001}):
            with self.subTest(settings=settings):
                np.testing.assert_allclose(oracle.run("output_new", wire, settings, x=60),
                                           magenta[None, :], rtol=1.e-6)
        for variant in ("output_source_energy", "output_open"):
            for settings in ({"subtractiveDensity": -.401}, {"subtractiveDensity": 1.001},
                             {"saturatedColorLiftStrength": float("nan")},
                             {"saturatedColorLiftStrength": float("inf")},
                             {"saturatedColorLiftStrength": -.01},
                             {"saturatedColorLiftStrength": 2.01}):
                with self.subTest(variant=variant, settings=settings):
                    np.testing.assert_allclose(oracle.run(variant, wire, settings, x=60),
                                               magenta[None, :], rtol=1.e-6)

    def test_negative_density_checks_cone_interval_after_the_shoulder(self):
        wire = [[350., 300., -300.]]
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        controls = dict(subtractiveDensity=-.4, saturationCompression=1, saturationKnee=0.,
                        saturationCeiling=.05, limitToGamut=0)
        self.compare("output_new", wire, dict(controls, subtractiveDensity=0.))
        np.testing.assert_allclose(oracle.run("output_new", wire, controls, x=60),
                                   magenta[None, :], rtol=1.e-6)
        recovered = self.compare("output_new", wire, dict(controls, limitToGamut=1))
        np.testing.assert_allclose(recovered[0], 1024. * cone.WHITE, rtol=2.e-6)

    def test_output_saturation_compression_diagnoses_invalid_controls(self):
        wire = cone.from_xyz(SAMPLES[:1])
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for settings in ({"saturationKnee": float("nan")}, {"saturationCeiling": float("inf")},
                         {"saturationKnee": -.01}, {"saturationCeiling": 2.01},
                         {"saturationKnee": 1.}, {"saturationKnee": 2.},
                         {"saturationCompression": 2}, {"limitToGamut": 2}, {"outputGamut": -1},
                         {"outputGamut": 3, "limitToGamut": 0}):
            with self.subTest(settings=settings):
                np.testing.assert_allclose(oracle.run("output_new", wire, settings, x=60),
                                           magenta[None, :], rtol=1.e-6)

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
            np.testing.assert_allclose(oracle.run("output_new", invalid, x=x),
                                       np.tile(magenta, (len(wire), 1)), rtol=1.e-6)
        np.testing.assert_array_equal(oracle.run("input_new", [[np.inf, 0., 0.]]), marker[:1])

    def test_nearest_representable_pole_and_finite_overflow(self):
        inner = np.nextafter(np.float32(400.), np.float32(0.))
        wire = np.array([[inner] * 3, [-inner] * 3], dtype="f4")
        output = self.compare("output_new", wire, {"limitToGamut": 0})
        np.testing.assert_array_equal(oracle.run("input_new", output), wire)
        self.assertGreater(np.min(output[0]), 1.e18)
        np.testing.assert_array_equal(oracle.run("input_new", [np.full(3, np.float32(1.e30))]),
                                      [[400., 0., 400.]])
        marker = np.array([[400., 0., 400.]], dtype="f4")
        # Strong positive gain can round a finite chart component onto a pole.
        probe = [[inner, -inner, 0.]]
        np.testing.assert_array_equal(oracle.run("appearance", probe, {"saturationContrast": 4.}), marker)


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
