"""Public PG 0.1 contract and its agreement with the accepted Layout 28."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ap1_guard, b22_spec, b26_frozen, b26_white_model, chart, linear, pg01_fixtures as probes,
    pg01_model as model, pg01_reference as ref, pg01_spec as spec,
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
        self.assertEqual(d.fields(), study.fields())
        self.assertEqual(d.order, "XTFBNSE")
        for name in ("DENSITY_MIN", "DENSITY_MAX", "KNEE_MAX", "RAY_STEPS"):
            self.assertEqual(getattr(spec, name), getattr(b22_spec, name))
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

    def test_replay_nine_recorded_control_vectors(self):
        record = json.loads(Path(os.environ["LAYOUT28"]).read_text())
        self.assertEqual(record["index"], 28)
        self.assertEqual(record["view"], model.VIEW)
        for name, value in ref.DESIGN.fields().items():
            if name in ("locations", "saturation", "regional_peak"):
                np.testing.assert_allclose(value, record["design"][name], atol=1.e-11, rtol=0.)
            else:
                self.assertEqual(value, record["design"][name])
        self.assertEqual(len(record["grades"]), 9)
        for row in record["grades"]:
            with self.subTest(grade=row["grade"]):
                mask = ref.DESIGN.mask(row["mode"])
                theta = model.decode(np.asarray(row["unit"]), mask, ref.DESIGN)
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
