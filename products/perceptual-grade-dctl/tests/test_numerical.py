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

    def test_output_limits_signed_hdr_to_selected_gamut(self):
        neutral = np.array([[-2048.], [2048.]]) * reference.WHITE
        xyz = np.vstack([SAMPLES, neutral])
        wire = self.compare("input_new", xyz, {})
        output = self.compare("output", wire, {})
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
        self.compare("output", [[210., 238., 263.], [-341., -293., -314.], [390., 389., 388.]], {})

    def test_upper_lightness_is_unchanged_below_cube_white(self):
        ja = .95 * cone.CUBE_WHITE_J
        wire = cone.pack([ja], [0.], [0.]).astype("f4")
        xyz = self.compare("output", wire, {})
        output_state = cone.appearance(cone.from_xyz(xyz))
        np.testing.assert_allclose(output_state.ja, ja, atol=2.e-3)
        restored = self.compare("output", xyz, dict(direction=1))
        self.assert_stage_close(restored, wire)

    def test_clipped_endpoints_have_no_unique_inverse(self):
        wire = cone.from_xyz(np.array([-2., -1., 2048., 4096.])[:, None] * cone.WHITE)
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for gamut in range(3):
            with self.subTest(gamut=gamut):
                settings = dict(outputGamut=gamut)
                xyz = self.compare("output", wire, settings)
                np.testing.assert_array_equal(xyz[::2], xyz[1::2])
                np.testing.assert_array_equal(xyz[2], cone.CUBE_WHITE_XYZ)
                inverse = dict(settings, direction=1)
                restored = oracle.run("output", xyz, inverse, x=60)
                np.testing.assert_allclose(restored, np.tile(magenta, (len(xyz), 1)), rtol=1.e-6)
                for endpoint in (xyz[:1], xyz[-1:]):
                    with self.assertRaises(ValueError):
                        reference.apply("output", endpoint, inverse)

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
                xyz = self.compare("output", wire, settings)
                rgb = xyz @ to_rgb.T
                np.testing.assert_array_equal(xyz[:2], np.zeros((2, 3)))
                self.assertTrue(np.all(rgb[2:5] > 0.))
                np.testing.assert_allclose(rgb[3:5], 1024., atol=.001)
                self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)),
                                (rgb.min(), rgb.max()))
                faces = np.min(np.minimum(abs(rgb[5:]), abs(1024. - rgb[5:])), axis=1)
                self.assertGreater(np.max(faces), .01)
                if gamut == 0:
                    np.testing.assert_array_equal(
                        xyz, oracle.run("output", wire, settings)
                    )

    def test_output_gamut_mapping_is_on_by_default_and_interior_stays_unchanged(self):
        # Near white, the ray crosses different RGB faces for each gamut.
        ray = cone.response(.99 * cone.CUBE_WHITE_J, 100., 0.)
        wire = np.vstack((cone.from_xyz(SAMPLES), cone.from_xyz(cone.WHITE * 2048.), ray)).astype("f4")
        results = [self.compare("output", wire, dict(outputGamut=gamut)) for gamut in range(3)]
        np.testing.assert_array_equal(results[0], oracle.run("output", wire))
        for settings in (dict(cyanThreshold=.1, magentaThreshold=1., yellowThreshold=0., rollOff=4.),
                         dict(cyanThreshold=1., magentaThreshold=1., yellowThreshold=1., cyanLimit=2.)):
            np.testing.assert_array_equal(results[0], oracle.run("output", wire, settings))
        for gamut, result in enumerate(results):
            rgb = result @ cone.output_gamut_matrix(gamut).T
            self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)), (gamut, rgb))
        self.assertGreater(max(np.max(np.abs(results[0] - results[1])),
                               np.max(np.abs(results[0] - results[2]))), .01)

        interior = cone.from_xyz(np.array([[.18, .14, .12], [.2, .19, .18]])
                                 @ rgb_matrix("Linear Rec.709").T)
        for gamut in range(3):
            actual = self.compare("output", interior, dict(outputGamut=gamut))
            rgb = actual @ cone.output_gamut_matrix(gamut).T
            self.assertTrue(np.all((rgb >= 0.) & (rgb <= 1024.)), (gamut, rgb.min(), rgb.max()))
            np.testing.assert_allclose(actual, cone.to_xyz(interior), atol=3.e-6, rtol=2.e-6)

    def test_horizontal_cap_preserves_lightness_and_hue(self):
        ja = 100.
        for gamut in range(3):
            radius, _ = cone.output_cube_boundary(ja, -1., 0., 4. * ja, cone.output_gamut_matrix(gamut))
            saturation = radius / ja * np.array([.15, .4, .75, 1., 1.2, 3.])
            wire = cone.response(ja, -ja * saturation, 0.).astype("f4")
            xyz = self.compare("output", wire, dict(outputGamut=gamut))
            result = cone.appearance(cone.from_xyz(xyz))
            expected = np.minimum(saturation, cone.capacity_saturation(ja, -1., 0., gamut))
            np.testing.assert_allclose(result.ja, ja, atol=1.e-3)
            np.testing.assert_allclose(result.q[:, 1] / ja, -expected, atol=2.e-5, rtol=2.e-4)
            np.testing.assert_allclose(result.q[:, 2] / ja, 0., atol=2.e-5)

    def test_output_uses_aces_shoulder_up_to_limit(self):
        ja = 100.
        capacity = ja * cone.capacity_saturation(ja, -1., 0., 0)
        x = np.unique(np.r_[np.linspace(0., 2., 81), .799, .8, .801, 1.25])
        wire = cone.response(ja, -x * capacity, 0.).astype("f4")
        for threshold, limit, power in ((.8, 1.25, 1.2), (.8, 1.25, 1.), (0., 2., .5),
                                        (.8, 1.25, 4.), (.999, 2., 4.), (.8, 1.001, 1.2)):
            with self.subTest(threshold=threshold, limit=limit, power=power):
                settings = dict(cyanThreshold=threshold, magentaThreshold=threshold,
                                yellowThreshold=threshold, cyanLimit=limit, magentaLimit=limit,
                                yellowLimit=limit, rollOff=power)
                xyz = self.compare("output", wire, settings)
                result = cone.appearance(cone.from_xyz(xyz))
                # ACES 1.3 Reference Gamut Compression, Eq. 4, capped at finite reach.
                span = limit - threshold
                scale = span / ((span / (1. - threshold)) ** power - 1.) ** (1. / power)
                excess = np.maximum(x - threshold, 0.)
                expected = np.minimum(x, threshold) + excess / (1. + (excess / scale) ** power) ** (1. / power)
                measured = -result.q[:, 1] / capacity
                np.testing.assert_allclose(result.ja, ja, atol=1.e-3)
                np.testing.assert_allclose(result.q[:, 2] / capacity, 0., atol=2.e-5)
                np.testing.assert_allclose(measured, np.minimum(expected, 1.), atol=2.e-4)
                self.assertTrue(np.all(np.diff(measured) >= -2.e-5))
                self.assertTrue(np.all(measured <= np.minimum(x, 1.) + 2.e-5))

    def test_output_blends_boundary_deficits_before_compression(self):
        np.testing.assert_allclose(cone.output_weights([1., .5, 0.]), [0., 1. / 17., 16. / 17.])
        np.testing.assert_allclose(cone.output_weights([1., 0., 0.]), [0., .5, .5])
        rgb = np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.], [1., .5, 0.], [1., 0., 0.]])
        for gamut in range(3):
            with self.subTest(gamut=gamut):
                to_rgb = cone.output_gamut_matrix(gamut)
                state = cone.appearance(cone.from_xyz(rgb @ np.linalg.inv(to_rgb).T))
                units = state.q[:, 1:] / np.linalg.norm(state.q[:, 1:], axis=1)[:, None]
                radii = np.array([j * cone.capacity_saturation(j, *unit, gamut)
                                  for j, unit in zip(state.ja, units)])
                wire = cone.response(state.ja, *(units * radii[:, None] * 1.06).T).astype("f4")
                settings = dict(outputGamut=gamut, cyanThreshold=.45, magentaThreshold=.65,
                                yellowThreshold=.8, cyanLimit=1.8, magentaLimit=1.4, yellowLimit=1.2)
                xyz = self.compare("output", wire, settings)
                result = cone.appearance(cone.from_xyz(xyz))
                np.testing.assert_allclose(result.ja, state.ja, atol=2.e-3)
                np.testing.assert_allclose(result.q[:, 1:] / np.linalg.norm(result.q[:, 1:], axis=1)[:, None],
                                           units, atol=5.e-5)
                mapped_rgb = xyz @ to_rgb.T
                self.assertTrue(np.all((mapped_rgb > 0.) & (mapped_rgb < 1024.)))
                restored = self.compare("output", xyz, dict(settings, direction=1))
                self.assert_stage_close(restored, wire)

                # Both M and Y clip individually. Around red the blended T < 1 and L > 1.
                crossed = dict(outputGamut=gamut, magentaThreshold=1., magentaLimit=1.5,
                               yellowThreshold=.5, yellowLimit=1.)
                red = self.compare("output", wire[-1:], crossed)
                self.assertLess(np.linalg.norm(cone.appearance(cone.from_xyz(red)).q[0, 1:]),
                                .98 * radii[-1])

    def test_inverse_rejects_horizontally_clipped_colors(self):
        angles = np.deg2rad(np.arange(0., 360., 15.))
        heights = [40., 100., .8 * cone.CUBE_WHITE_J, .98 * cone.CUBE_WHITE_J]
        ja = np.tile(heights, len(angles))
        hue = np.repeat(angles, len(heights))
        directions = np.column_stack([np.cos(hue), np.sin(hue)])
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for gamut in range(3):
            with self.subTest(gamut=gamut):
                radius = np.array([j * cone.capacity_saturation(j, *unit, gamut)
                                   for j, unit in zip(ja, directions)])
                wire = cone.response(ja, *(1.5 * radius[:, None] * directions).T).astype("f4")
                default = oracle.run("output", wire, dict(outputGamut=gamut))
                for reach in (1., 1.25):
                    controls = dict(outputGamut=gamut, cyanLimit=reach, magentaLimit=reach, yellowLimit=reach)
                    xyz = oracle.run("output", wire, controls)
                    np.testing.assert_array_equal(xyz, default)
                    restored = oracle.run("output", xyz, dict(controls, direction=1), x=60)
                    np.testing.assert_allclose(restored, np.tile(magenta, (len(xyz), 1)), rtol=1.e-6)

    def test_output_diagnoses_invalid_controls(self):
        wire = cone.from_xyz(SAMPLES[:1])
        magenta = rgb_matrix("Linear Rec.709") @ [1., 0., 1.]
        for settings in ({"outputGamut": -1}, {"outputGamut": 3}, {"limitToGamut": 2}, {"direction": 2},
                         {"cyanThreshold": -.001}, {"magentaThreshold": 1.001}, {"yellowThreshold": np.nan},
                         {"magentaLimit": .999}, {"cyanLimit": 2.001}, {"yellowLimit": np.inf},
                         {"rollOff": .49}, {"rollOff": 4.01}):
            with self.subTest(settings=settings):
                np.testing.assert_allclose(oracle.run("output", wire, settings, x=60),
                                           magenta[None, :], rtol=1.e-6)

    def test_output_limit_switch_bypasses_gamut(self):
        wire = cone.from_xyz(np.array([[2048., -512., 1536.], [1.2, .2, .1]])).astype("f4")
        settings = dict(limitToGamut=0)
        open_result = self.compare("output", wire, settings)
        rec709 = oracle.run("output", wire, dict(settings, outputGamut=2))
        np.testing.assert_array_equal(open_result.view("u4"), rec709.view("u4"))
        for edit in (dict(cyanLimit=2., magentaLimit=1.8, yellowLimit=1.4), dict(rollOff=np.nan)):
            bypass = self.compare("output", wire, settings | edit)
            np.testing.assert_array_equal(open_result, bypass)
            inverse = self.compare("output", bypass, dict(settings | edit, direction=1))
            self.assert_stage_close(inverse, wire)
        limited = oracle.run("output", wire, dict(settings, limitToGamut=1))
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
            np.testing.assert_allclose(oracle.run("output", invalid, x=x),
                                       np.tile(magenta, (len(wire), 1)), rtol=1.e-6)
        np.testing.assert_array_equal(oracle.run("input_new", [[np.inf, 0., 0.]]), marker[:1])

    def test_nearest_representable_pole_and_finite_overflow(self):
        inner = np.nextafter(np.float32(400.), np.float32(0.))
        wire = np.array([[inner] * 3, [-inner] * 3], dtype="f4")
        output = self.compare("output", wire, {})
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
