"""The public PG 0.1.2 chart, solver, slider contract and accepted Toning layout."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ap1_guard, b22_fit, jmh_shadow as shadow, jmh_six_model as study, linear, ok_train,
    pg01_matrix, pg01_model, pg01_reference, pg01_spec,
    pg012_fit as fit, pg012_fixtures as probes, pg012_model as model, pg012_reference as ref,
    pg012_spec as spec, pg01_solver,
)


def promoted_oracle():
    original = study.design("continuous")
    layout = list(original.layout)
    layout[3] = spec.neutral(203. * 2.**-8.5)
    return replace(original, base=replace(original.base, layout=tuple(layout)))


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path(os.environ["FIXTURES"]).read_text())
        cls.cases = {c["name"]: c for c in cls.data["cases"]}
        cls.xyz = np.asarray(cls.cases["mixed"]["xyz"])

    def test_physical_controls_and_layout(self):
        d = ref.DESIGN
        self.assertEqual(d.key, "PG 0.1.2")
        self.assertEqual(d.order, "XTFBNSE")
        self.assertEqual(set(probes.mixed()), set(spec.GRADE_NAMES))
        self.assertEqual(set(probes.OUTPUT), set(spec.OUTPUT_NAMES))
        self.assertEqual(set(spec.CONTROL_NAMES), set(ref._INDEX))
        for mode, count in (("xyz", 60), ("aces", 63)):
            self.assertEqual(d.mask(mode).sum(), count)
            np.testing.assert_allclose(model.decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-10)
        np.testing.assert_allclose(d.reset[9:12], spec.TONE_NITS, atol=1.e-12)
        np.testing.assert_allclose(d.layout, promoted_oracle().layout, atol=1.e-12)
        for controls in (spec.DEFAULTS, probes.mixed() | probes.OUTPUT):
            actual = ref.slider_values(ref.parameters(controls))
            self.assertEqual(set(actual), set(controls))
            np.testing.assert_allclose([actual[k] for k in controls], list(controls.values()), atol=1.e-10)

    def test_nine_frozen_grades_match_promoted_layout(self):
        rows = json.loads(Path(os.environ["ORIGINAL"]).read_text())["models"]["toe-lift-36"]["fits"]
        self.assertEqual(len(rows), 9)
        oracle = promoted_oracle()
        expected = jax.jit(lambda t, p, display: shadow.grade(t, p, design=oracle, display=display),
                           static_argnums=(2,))
        # Include saturated, signed and neutral samples, plus both tails of the open response.
        xyz = np.concatenate((self.xyz, self.cases["hue_seams"]["xyz"], self.cases["tone"]["xyz"]))
        scene = xyz @ linear.XYZ_D65_TO_AP1.T
        for row in rows:
            original = row["controls"]
            settings = dict(original)
            settings["toe_lift_ev"] = -settings.pop("input_low_midtones_ev")
            theta = shadow.parameters(oracle, original)
            with self.subTest(grade=row["grade"]):
                np.testing.assert_allclose(ref.parameters(settings), theta, atol=1.e-10, rtol=1.e-12)
                opened = ref.evaluate_ap1(scene, settings)
                np.testing.assert_allclose(opened, expected(theta, scene, False), atol=1.e-9, rtol=1.e-10)
                recovered = ref.evaluate_ap1(opened, settings, inverse=True)
                self.assertLess(np.max(abs(recovered - scene) / (1. + abs(scene))), ref.ROUNDTRIP_TOLERANCE)
                if row["mode"] == "aces":
                    out = ref.evaluate_ap1(scene, settings, gamut="ap1")
                    np.testing.assert_allclose(out, expected(theta, scene, True), atol=1.e-9, rtol=1.e-10)

    def test_toning_shadows_fade_and_falling_segment(self):
        s, low = spec.neutral(203. * 2.**-8.5), spec.neutral(203. * 2.**-5)
        self.assertEqual(spec.TONING_J[:2], (s, low))
        heights = np.array([0., s / 4., s / 2., s, (s + low) / 2., low])
        expected = np.array([0., .15625, .5, 1., .5, 0.])
        controls = dict(toning_shadows_a=2., toning_shadows_b=-3.)
        for sign in (1., -1.):
            points = np.column_stack((sign * heights, np.zeros((len(heights), 2))))
            moved = ref.evaluate_stage("toning", points, controls)
            np.testing.assert_allclose(moved[:, 0], points[:, 0], atol=1.e-12)
            np.testing.assert_allclose(moved[:, 1:], expected[:, None] * [2., -3.], atol=1.e-12)
            np.testing.assert_allclose(ref.evaluate_stage("toning", moved, controls, inverse=True), points, atol=1.e-12)

    def test_solver_records_keep_their_own_grade_and_output_contracts(self):
        # Both solvers use the same internal vector length. Its length must
        # never determine how to interpret the low input or the control mask.
        current, previous = ref.DESIGN, pg01_reference.DESIGN
        self.assertEqual(current.origin.shape, previous.origin.shape)
        for mode in ("xyz", "aces"):
            info = dict(mode=mode)
            new = fit.provenance(current, info, (1., 2., 3.))
            old = b22_fit.provenance(previous, info)
            self.assertEqual((new["format_version"], old["format_version"]), (7, 6))
            for d, stamp in ((current, new), (previous, old)):
                unit = d.origin.copy()
                unit[:9] = pg01_matrix.to_unit(d.reset[:9])
                unit[9] += .02
                selected = dict(matrix=np.eye(3).tolist(), nonlinear=unit[9:].tolist())
                record = dict(provenance=stamp, fit=dict(unit=unit.tolist()), linear=dict(selected=selected))
                if d is current:
                    controls, _ = fit.winner(d, mode, record, stamp)
                    self.assertEqual(set(controls["grade"]), set(spec.GRADE_NAMES))
                    self.assertLess(controls["grade"]["toe_lift_ev"], 0.)
                    record["controls"] = controls
                    saved = json.loads(json.dumps(record, allow_nan=False))
                    self.assertEqual(fit.winner(d, mode, saved, stamp)[0], controls)
                    with self.assertRaises(ValueError):
                        b22_fit.winner(previous, mode, saved, old)
                else:
                    theta = b22_fit.winner(d, mode, record, stamp)
                    controls = pg01_model.controls(d, theta, mode)
                    self.assertEqual(set(controls["grade"]), set(pg01_spec.GRADE_NAMES))
                    self.assertGreater(controls["grade"]["input_low_midtones_ev"], 0.)
                    self.assertEqual(controls["grade"]["shadow_contrast"], 0.)
                    with self.assertRaises(ValueError):
                        fit.winner(current, mode, record, new)
                if mode == "xyz":
                    self.assertIsNone(controls["output"])
                else:
                    self.assertEqual(set(controls["output"]), set(spec.OUTPUT_NAMES))

    def test_signed_toe_and_black(self):
        low, mid, _ = spec.TONE_J
        light = np.array([-.25, 0., .25, low, 12., mid, 75., 100., 175.])
        points = np.column_stack((light, np.full(len(light), 2.), np.full(len(light), -3.)))
        before = ref.evaluate_stage("tone", points)
        for toe in (-3., 2.):
            moved = ref.evaluate_stage("tone", points, dict(toe_lift_ev=toe))
            self.assertTrue(np.all((moved[2:5, 0] - before[2:5, 0]) * toe > 0.))
            np.testing.assert_allclose(moved[5:], before[5:], atol=1.e-12)
            gain = low / spec.neutral(spec.TONE_NITS[0] * 2.**-toe)
            np.testing.assert_allclose(moved[1], points[1] * gain, atol=1.e-12)
            np.testing.assert_allclose(ref.evaluate_stage("tone", moved, dict(toe_lift_ev=toe), inverse=True),
                                       points, atol=1.e-11)
        for level in (0., 5., spec.MAX_BLACK):
            self.assertAlmostEqual(spec.black_endpoint(level), 36. + level * 9. / spec.MAX_BLACK)
            controls = dict(merged_black_level=level)
            raised = ref.evaluate_stage("black", points, controls)
            self.assertAlmostEqual(raised[1, 0], level)
            np.testing.assert_allclose(ref.evaluate_stage("black", raised, controls, inverse=True),
                                       points, atol=1.e-10)

    def test_zero_lightness_continuity_and_density_midpoints(self):
        points = np.array([[j, 5., -3.] for j in (-1.e-10, -0., 0., 1.e-10)])
        edits = dict(shadow_saturation=.75)
        moved = ref.evaluate_stage("regional_saturation", points, edits)
        np.testing.assert_allclose(moved[:, 1:], points[:, 1:] * 2.**.75, atol=1.e-12)
        np.testing.assert_allclose(ref.evaluate_stage("regional_saturation", moved, edits, inverse=True),
                                   points, atol=1.e-12)
        anchors = np.zeros((6, 5), np.float32)
        anchors[:, 1] = np.arange(6) * 20.
        anchors[:, 3] = .3
        i = np.arange(6)
        g = 1. + anchors[:, 1] * .01
        for t in (.5 - 6.e-6, .5, .5 + 6.e-6):
            gain = model.density(("linear", "knots", "fixed"), jnp.asarray(anchors), i, np.float32(t))
            np.testing.assert_allclose(gain, np.sqrt(g * np.roll(g, -1)) * 2.**.3, atol=2.e-5)

    def test_stamped_solver_and_replay(self):
        d = ref.DESIGN
        mse = (1., 2., 3.)
        stamp = fit.provenance(d, dict(mode="aces"), mse)
        self.assertEqual(stamp["code"], "PG 0.1.2")
        self.assertEqual(stamp["solver"], pg01_solver.SOLVER)
        self.assertEqual(stamp["metrics"], list(ok_train.METRICS))
        for previous in ("PG 0.1", "PG 0.1.1"):
            with self.assertRaises(ValueError):
                fit.winner(d, "aces", dict(provenance=dict(stamp, code=previous)), stamp)
        scene = self.xyz @ linear.XYZ_D65_TO_AP1.T
        for mode in ("xyz", "aces"):
            theta = ref.parameters(probes.mixed() | probes.OUTPUT)
            xyz, values = fit.Objective(mse).predict(theta, scene, mode=mode, design=d)
            features, opened, recovered = fit.render(theta, scene, mode=mode, design=d)
            np.testing.assert_allclose(ok_train.normalized(features, mse), values, atol=1.e-9)
            np.testing.assert_allclose(ok_train.features(xyz), features, atol=1.e-9)
            np.testing.assert_allclose(opened, ref.evaluate_ap1(scene, probes.mixed()), atol=1.e-10)
            np.testing.assert_allclose(recovered, scene, atol=1.e-9)

    def test_fixture_encoding_and_round_trip(self):
        self.assertEqual(self.data["model"], "PG 0.1.2")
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
            points = model.enter(xyz @ linear.XYZ_D65_TO_AP1.T)
            for stage in reversed(spec.ORDER[1:]) if inverse else spec.ORDER[1:]:
                points = ref.evaluate_stage(stage, points, edits, inverse=inverse)
            result = np.asarray(model.leave(points))
            if inverse:
                xyz = ref.evaluate_stage("linear", result @ linear.AP1_TO_XYZ_D65.T, edits, inverse=True)
                result = xyz @ linear.XYZ_D65_TO_AP1.T
            np.testing.assert_allclose(result, expected, atol=1.e-9)
        expected = model.grade(theta, scene, design=ref.DESIGN, display=True)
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
        for bad in (dict(input_low_midtones_ev=0.), dict(shadow_contrast=0.),
                    dict(toe_lift_ev=-10., input_midtones_ev=-3.), dict(white_contrast=3.1),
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
