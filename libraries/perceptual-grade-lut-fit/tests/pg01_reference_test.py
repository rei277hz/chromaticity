"""Public PG 0.1 controls, raw saturation and the historical Layout 28 landmarks."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ap1_guard, b02_color, b22_fit, b22_spec, b26_frozen, b26_white_model, chart, linear, pg01_fixtures as probes,
    pg01_linear, pg01_model as model, pg01_reference as ref, pg01_spec as spec,
)


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path(os.environ["PG01_FIXTURES"]).read_text())
        cls.cases = {case["name"]: case for case in cls.data["cases"]}
        cls.xyz = np.asarray(cls.cases["mixed"]["xyz"])

    def test_matches_accepted_design_with_no_study_dependency(self):
        base = b26_frozen.design()
        locations = list(base.locations)
        locations[7] = locations[8] = spec.neutral(1000.)
        study = b26_white_model.Design.read(dict(base.fields(), locations=locations, white_contrast=True))
        d = ref.DESIGN
        self.assertEqual(d.key, "PG 0.1")
        # The archived optimizer has a compressed coordinate in slot 10.
        # The new raw pivot lives outside its unit-box layout.
        fields = d.fields()
        self.assertEqual(fields.pop("saturation_pivot"), spec.SATURATION_PIVOT)
        self.assertEqual(fields.pop("linear_law"), "linear-rec709-cbcr")
        fields["locations"][10] = study.locations[10]
        self.assertEqual(fields, study.fields())
        self.assertEqual(d.order, "XTFBNSE")
        self.assertEqual(spec.KNEE_MAX, b22_spec.KNEE_MAX)
        self.assertEqual((spec.DENSITY_MIN, spec.DENSITY_MAX), (-.6, 1.))
        self.assertAlmostEqual(d.origin[model.DENSITY], .375)
        for mode, count in (("xyz", 61), ("aces", 64)):
            mask = d.mask(mode)
            self.assertEqual(mask.sum(), count)
            np.testing.assert_array_equal(mask, study.mask(mode))
            np.testing.assert_allclose(model.decode(d.origin, mask, d), d.reset, atol=1.e-10)
        np.testing.assert_allclose(d.ev_limits, np.transpose(
            [spec.LIMITS[f"input_{name}_ev"] for name in spec.DESTINATIONS]), atol=1.e-10)
        self.assertEqual(spec.TONING_NITS[1], 203. * 2.**-4.25)
        self.assertEqual(spec.TONE_NITS[2], 1000.)
        self.assertEqual(spec.TONING_NITS[-1], 1000.)

    def test_physical_controls(self):
        self.assertEqual(set(probes.mixed()), set(spec.GRADE_NAMES))
        self.assertEqual(set(probes.OUTPUT), set(spec.OUTPUT_NAMES))
        self.assertEqual(spec.CONTROL_NAMES, (*spec.GRADE_NAMES, *spec.OUTPUT_NAMES))
        np.testing.assert_array_equal(ref.parameters(), ref.DESIGN.reset)
        for edited in (spec.DEFAULTS, probes.mixed() | probes.OUTPUT):
            theta = ref.parameters(edited)
            actual = ref.slider_values(theta)
            self.assertEqual(set(actual), set(edited))
            np.testing.assert_allclose([actual[k] for k in edited], list(edited.values()), rtol=0., atol=1.e-10)

    def test_raw_saturation_contrast_and_global_stops(self):
        ja = np.array([40., -40., 40., -40.])
        pivot = spec.SATURATION_PIVOT * np.abs(ja)
        chroma = np.array([0., .5, 1., 2.]) * pivot
        points = np.column_stack((ja, chroma, np.zeros_like(ja)))
        edits = dict(saturation_contrast=2., saturation_stops=1.)
        moved = ref.evaluate_stage("saturation", points, edits)
        np.testing.assert_array_equal(moved[:, 0], ja)
        np.testing.assert_allclose(moved[:, 1] / pivot, [0., 2. / 3., 2., 6.], atol=1.e-12)
        np.testing.assert_allclose(ref.evaluate_stage("saturation", moved, edits, inverse=True),
                                   points, atol=1.e-12)

    def test_regional_stops_have_full_travel_on_both_controls(self):
        d = ref.DESIGN
        indices = list(d.regional_indices)
        for stops in (-2., 0., 2.):
            unit = d.origin.copy()
            unit[indices] = .5 + stops / 4.
            for mode in ("xyz", "aces"):
                theta = model.decode(unit, d.mask(mode), d)
                np.testing.assert_allclose(np.asarray(theta)[indices], stops, atol=1.e-12)
        for key in ("shadow_saturation", "highlight_saturation"):
            self.assertEqual(spec.LIMITS[key], (-2., 2.))
            for value in (-2.001, 2.001):
                with self.assertRaises(ValueError):
                    ref.parameters({key: value})

    def test_regional_stops_preserve_hue_brightness_and_signed_rays(self):
        low, left, center, right, high = spec.SATURATION
        h = np.asarray(b02_color.height(jnp.asarray(spec.SATURATION), spec.REGIONAL_PEAK))
        j = np.sqrt(h**2 - spec.HK * .1)
        positive = np.column_stack((j, np.full_like(j, .06), np.full_like(j, -.08)))
        points = np.concatenate((positive, -positive))
        edits = dict(shadow_saturation=2., highlight_saturation=-2.)
        moved = ref.evaluate_stage("regional_saturation", points, edits)
        # Global Contrast and Saturation only act in the later global stage.
        together = edits | dict(saturation_contrast=3., saturation_stops=-1.25)
        np.testing.assert_array_equal(moved, ref.evaluate_stage("regional_saturation", points, together))
        expected = np.array([2., 2. * (center - left) / (center - low), 0.,
                             -2. * (right - center) / (high - center), -2.])
        raw = moved[:, 1:] / np.abs(moved[:, :1])
        before = points[:, 1:] / np.abs(points[:, :1])
        np.testing.assert_allclose(raw, before * np.exp2(np.tile(expected, 2))[:, None], rtol=1.e-11)
        np.testing.assert_array_equal(np.sign(moved[:, 0]), np.sign(points[:, 0]))
        energy = moved[:, 0]**2 + spec.HK * np.hypot(moved[:, 1], moved[:, 2])
        np.testing.assert_allclose(energy, np.tile(h**2, 2), rtol=1.e-12)
        recovered = ref.evaluate_stage("regional_saturation", moved, edits, inverse=True)
        np.testing.assert_allclose(recovered, points, atol=1.e-11)
        special = np.array([[0., 0., 0.], [0., 1., 3.], [2., 0., 0.], [-350., 0., 0.]])
        for inverse in (False, True):
            np.testing.assert_array_equal(ref.evaluate_stage("regional_saturation", special, edits,
                                                             inverse=inverse), special)

    def test_dynamic_raw_pivot_and_inactive_legacy_coordinate(self):
        d = ref.DESIGN
        theta = ref.parameters(dict(saturation_contrast=1.7, shadow_saturation=.3, highlight_saturation=-.6))
        scene = self.xyz[:3] @ linear.XYZ_D65_TO_AP1.T
        other = replace(d, locations=(*d.locations[:10], .8))
        for mode in ("xyz", "aces"):
            def prediction(pivot):
                return model.predict_at_pivot(theta, scene, mode=mode, design=d, pivot=pivot)[0]

            result, slope = jax.jvp(prediction, (spec.SATURATION_PIVOT,), (1.,))
            np.testing.assert_allclose(result, model.predict(theta, scene, mode=mode, design=other)[0],
                                       rtol=1.e-11, atol=1.e-12)
            self.assertTrue(np.isfinite(slope).all())
            self.assertGreater(np.linalg.norm(slope), 0.)
            np.testing.assert_allclose(prediction(1.25), model.predict(
                theta, scene, mode=mode, design=model.design(pivot=1.25))[0], atol=1.e-12)
        for pivot in (0., -1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                model.design(pivot=pivot)

    def test_rec709_bar_balance_and_archived_linear_bases(self):
        np.testing.assert_allclose(pg01_linear.references(), [[.64, .33], [.15, .06]], rtol=0., atol=1.e-14)
        np.testing.assert_allclose(linear.DEFAULT_AXES[0], [[.41089, .3293], [.26389, .2483]], atol=1.e-12)
        study = model.pivot_study_design(pivot=.36)
        np.testing.assert_allclose(study.linear_axes[0], [[.394525, .32925], [.272025, .26175]], atol=1.e-12)
        level = ((.75 + .099) / 1.099)**(1. / .45)
        xyz = level * np.array([[1., 1., 1.], [1., 0., 0.], [0., 0., 1.]]) @ linear.REC709_TO_XYZ_D65.T
        edits = dict(cr_balance=1., yb_balance=-1.)
        expected = xyz * np.array([1., .5, 2.])[:, None]
        np.testing.assert_allclose(ref.evaluate_stage("linear", xyz, edits), expected, atol=1.e-12)
        np.testing.assert_allclose(ref.evaluate_xyz(xyz, edits), expected, atol=1.e-10)
        np.testing.assert_allclose(ref.evaluate_xyz(expected, edits, inverse=True), xyz, atol=1.e-10)

    def test_linear_controls_scale_and_rotate_at_fixed_luminance(self):
        rgb = np.array([[1., 0., 0.], [0., 0., 1.], [1., 1., 1.], [-.3, 1.8, -.2]])
        xyz = rgb @ linear.REC709_TO_XYZ_D65.T
        # Project independently using the Rec.709 signal coefficients on linear RGB.
        def chroma(values):
            luma = values @ [.2126, .7152, .0722]
            return (values[:, 2] - luma) / 1.8556 + 1j * (values[:, 0] - luma) / 1.5748

        for spread in (-100., -25., 0., 18.6, 50., 150.):
            controls = dict(cr_spread=-35., cr_heading=-30., yb_spread=spread, yb_heading=90.)
            result = ref.evaluate_stage("linear", xyz, controls)
            np.testing.assert_allclose(result[:, 1], xyz[:, 1], atol=1.e-12)
            np.testing.assert_allclose(result[2], xyz[2], atol=1.e-12)
            actual = chroma(result[:2] @ np.linalg.inv(linear.REC709_TO_XYZ_D65).T)
            expected = chroma(rgb[:2]) * [.65 * np.exp(-1j * np.pi / 6.), 1j * (1. + spread / 100.)]
            np.testing.assert_allclose(actual, expected, atol=1.e-12)
            if spread == -100.:
                with self.assertRaisesRegex(ValueError, "Singular"):
                    ref.evaluate_stage("linear", result, controls, inverse=True)
            else:
                restored = ref.evaluate_stage("linear", result, controls, inverse=True)
                np.testing.assert_allclose(restored, xyz, atol=1.e-12)

    def test_linear_solver_has_nine_independent_directions_at_reset(self):
        jac = jax.jacfwd(linear.linear_matrix)(jnp.asarray(linear.DEFAULTS), ref.DESIGN.linear_axes)
        self.assertEqual(np.linalg.matrix_rank(np.asarray(jac).reshape(9, 9)), 9)

    def test_provenance_and_replay(self):
        d = ref.DESIGN
        stamp = b22_fit.provenance(d, dict(mode="aces"), slider=True)
        self.assertEqual(stamp["format_version"], 5)
        self.assertEqual(stamp["saturation_pivot"], spec.SATURATION_PIVOT)
        self.assertEqual(stamp["regional_law"], "raw-saturation-stops")
        self.assertEqual(stamp["regional_stops"], [-2., 2.])
        self.assertNotIn("axis_reference_displacement", stamp)
        self.assertEqual(stamp["linear_references"], "rec709-red-blue")
        self.assertEqual(stamp["chroma_luma"], [.2126, .7152, .0722])
        prior = b22_fit.provenance(model.pivot_study_design(pivot=.36), dict(mode="aces"))
        self.assertEqual(prior["format_version"], 4)
        self.assertEqual(prior["axis_reference_displacement"], .25)
        self.assertNotIn("linear_law", prior["design"])
        self.assertEqual(stamp["output_law"], "relative-chroma")
        self.assertEqual(stamp["density_range"], [-.6, 1.])
        self.assertEqual(stamp["cone_sha256"],
                         "e209e737e972821935acf49e16262495e88ddd0f5e8c74f61b55d7799bdaa496")
        self.assertNotIn("ray_steps", stamp)
        fit = dict(provenance=stamp, fit=dict(unit=d.origin.tolist()))
        np.testing.assert_allclose(b22_fit.winner(d, "aces", fit, stamp), d.reset, atol=1.e-10)
        old = dict(stamp, density_range=[-1., 1.])
        with self.assertRaisesRegex(ValueError, "changed"):
            b22_fit.winner(d, "aces", dict(fit, provenance=old), stamp)
        with self.assertRaisesRegex(ValueError, "changed"):
            b22_fit.winner(d, "aces", dict(fit, provenance=prior), stamp)
        for field in ("linear_references", "chroma_luma", "output_law", "cone_sha256", "density_range",
                      "saturation_pivot", "regional_law", "regional_stops"):
            with self.assertRaisesRegex(ValueError, "changed"):
                b22_fit.winner(d, "aces", dict(fit, provenance=dict(stamp, **{field: None})), stamp)

    def test_replay_nine_recorded_control_vectors(self):
        record = json.loads(Path(os.environ["LAYOUT28"]).read_text())
        self.assertEqual(record["index"], 28)
        self.assertEqual(record["view"], model.VIEW)
        for name, value in record["design"].items():
            if name == "locations":
                np.testing.assert_allclose(value[:10], ref.DESIGN.locations[:10], atol=1.e-11, rtol=0.)
            elif name in ("saturation", "regional_peak"):
                np.testing.assert_allclose(value, ref.DESIGN.fields()[name], atol=1.e-11, rtol=0.)
            else:
                self.assertEqual(value, ref.DESIGN.fields()[name])
        self.assertEqual(len(record["grades"]), 9)
        # Decode archived values using their original Density and regional ranges.
        # The regional numbers are historical displacements, not PG stop equivalents.
        original = b26_white_model.Design.read(record["design"])
        for row in record["grades"]:
            with self.subTest(grade=row["grade"]):
                mask = ref.DESIGN.mask(row["mode"])
                theta = model.decode(np.asarray(row["unit"]), mask, original)
                physical = row["controls"]["grade"] | (row["controls"]["output"] or {})
                actual = ref.slider_values(theta)
                np.testing.assert_allclose([actual[k] for k in physical], list(physical.values()),
                                           rtol=0., atol=1.e-10)
                np.testing.assert_allclose(ref.parameters(physical)[mask], np.asarray(theta)[mask],
                                           rtol=0., atol=1.e-10)

    def test_fixture_encoding_and_round_trip(self):
        self.assertEqual(self.data["model"], "PG 0.1")
        self.assertEqual(len(self.cases), len(self.data["cases"]))
        np.testing.assert_allclose(self.cases["inverse"]["expected_xyz"], self.xyz, atol=1.e-9)
        np.testing.assert_allclose(self.cases["reset"]["expected_xyz"], self.xyz, atol=1.e-9)
        for case in self.cases.values():
            self.assertEqual(set(case["controls"]), set(spec.CONTROL_NAMES))
            request = ref.request(case["xyz"], controls=case["controls"], gamut=case["gamut"],
                                  inverse=case["inverse"])
            self.assertEqual(request["model"], self.data["model"])
            np.testing.assert_allclose(request["values"], case["expected_xyz"], atol=1.e-12)

    def test_all_stages_compose_to_the_fit_model(self):
        edits = probes.mixed() | probes.OUTPUT
        scene = self.xyz @ linear.XYZ_D65_TO_AP1.T
        theta = ref.parameters(edits)
        opened = ref.evaluate_ap1(scene, edits)
        for inverse in (False, True):
            before = opened if inverse else scene
            expected = scene if inverse else opened
            xyz = before @ linear.AP1_TO_XYZ_D65.T
            if not inverse:
                xyz = ref.evaluate_stage("linear", xyz, edits)
            points = chart.enter(xyz @ linear.XYZ_D65_TO_AP1.T)
            for stage in reversed(spec.ORDER[1:]) if inverse else spec.ORDER[1:]:
                points = ref.evaluate_stage(stage, points, edits, inverse=inverse)
            result = np.asarray(ap1_guard.decode(chart.close(points)))
            if inverse:
                xyz = ref.evaluate_stage("linear", result @ linear.AP1_TO_XYZ_D65.T, edits, inverse=True)
                result = xyz @ linear.XYZ_D65_TO_AP1.T
            np.testing.assert_allclose(result, expected, atol=1.e-9)
        expected = model.render_ap1(theta, scene, design=ref.DESIGN)
        np.testing.assert_allclose(ref.evaluate_ap1(scene, edits, gamut="ap1"), expected, atol=1.e-10)

    def test_stack_output_is_explicit_and_applied_once(self):
        edits = probes.mixed() | probes.OUTPUT
        grades = [dict(exposure=.3), edits]
        directions = ["inverse", "forward"]
        opened = ref.evaluate_stack(self.xyz, grades, directions)
        expected = ref.evaluate_xyz(ref.evaluate_xyz(self.xyz, grades[0], inverse=True), probes.mixed())
        np.testing.assert_allclose(opened, expected, atol=1.e-10)
        np.testing.assert_allclose(ref.evaluate_stack(opened, grades, directions, inverse=True), self.xyz, atol=1.e-9)
        for gamut in ap1_guard.GAMUTS:
            options = dict(gamut=gamut, clip_negative=True)
            actual = ref.evaluate_stack(self.xyz, grades, directions, output=probes.OUTPUT, **options)
            once = ref.evaluate_stage("output", opened, probes.OUTPUT, **options)
            np.testing.assert_allclose(actual, once, atol=1.e-10)
            self.assertGreaterEqual((actual @ ap1_guard.gamut_matrix(gamut).T).min(), -1.e-10)
            np.testing.assert_allclose(ref.evaluate_stack(self.xyz, grades, directions, gamut=gamut),
                                       opened, atol=1.e-10)

    def test_empty_stack_is_identity_or_output_only(self):
        for inverse in (False, True):
            result = ref.request(self.xyz, grades=[], inverse=inverse)
            np.testing.assert_array_equal(result["values"], self.xyz)
        for gamut, space in ap1_guard.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            options = dict(gamut=gamut, clip_negative=True)
            expected = ref.evaluate_stage("output", self.xyz, probes.OUTPUT, **options)
            self.assertFalse(np.allclose(expected, self.xyz))
            actual = ref.evaluate_stack(self.xyz, [], output=probes.OUTPUT, **options)
            np.testing.assert_allclose(actual, expected, atol=1.e-10)
            rgb = ref.evaluate_stack(self.xyz @ matrix.T, [], space=space, output=probes.OUTPUT, **options)
            np.testing.assert_allclose(rgb, expected @ matrix.T, atol=1.e-10)
        for options in (dict(inverse=True, gamut="ap1"), dict(directions=["forward"]), dict(output=probes.OUTPUT)):
            with self.assertRaises(ValueError):
                ref.evaluate_stack(self.xyz, [], **options)

    def test_invalid_requests_fail_closed(self):
        for bad in (dict(input_low_midtones_ev=5., input_midtones_ev=-3.), dict(white_contrast=3.1),
                    dict(compression_knee=1.), dict(exposure=True), dict(compression_density=np.nan),
                    dict(warp_radial_hue_offset_red=60.), dict(tone_tangent_stops=0.)):
            with self.assertRaises(ValueError):
                ref.parameters(bad)
        for options in (dict(gamut="ap1", inverse=True), dict(gamut="bogus"), dict(clip_negative=True),
                        dict(controls={"cr_spread": -100.}, inverse=True), dict(stage="compression"),
                        dict(grades=[{}], output={"exposure": .3}, gamut="ap1"),
                        dict(grades=[{}], output=probes.OUTPUT, inverse=True)):
            with self.assertRaises(ValueError):
                ref.request(self.xyz, **options)
