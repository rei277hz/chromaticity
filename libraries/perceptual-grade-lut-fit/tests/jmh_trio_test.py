"""Contract between the physical Grade, the study coordinates and elimination gates."""
from itertools import product
import unittest

import numpy as np
from color_tools.perceptual_grade_lut_fit import jmh_controls as mc, jmh_joint as joint
from color_tools.perceptual_grade_lut_fit import jmh_trio as tri, jmh_trio_study as study
from color_tools.perceptual_grade_lut_fit import jmh_trio_decision as decision


PIVOT = dict(kind="pivot", design="current", g=[.2, -.06], h=[-1., .7])
SHEAR = dict(PIVOT, kind="shear", s=[-.2, .05])
ADAPTIVE = dict(PIVOT, kind="adaptive", design="knot-250-harmonic-compact")


class Coordinates(unittest.TestCase):
    def test_replay_and_reset(self):
        for info in (tri.BASELINE, SHEAR, PIVOT, ADAPTIVE):
            key = info["design"]
            for level, M in product((0., 5., 26., tri.model.MAX_LEVEL), (-3., -2., 0., 2.5, 3.)):
                v = {tri.LEVEL: level, tri.MID: M, study.MID: -.6}
                for value in (-2., 0., 2.):
                    v.update({k: value for k in study.physical(key)[1:3]})
                    p = tri.encode(info, v)
                    dest = tri.decode(info, v, p)
                    np.testing.assert_allclose(list(dest.values()), list(v.values()), atol=2.e-10)
                    zero = tri.decode(info, v, (0., 0., 0.), check_path=False)
                    np.testing.assert_allclose(tri.encode(info, zero), 0., atol=1.e-12)
                    self.assertEqual(zero[study.MID], v[study.MID])
                    self.assertAlmostEqual(tri.black(info, v, 0.), level)

    def test_accepted_brightness_curve(self):
        for row in mc.sh.frozen()["model"]["fits"]:
            v = row["controls"]
            for info in (PIVOT, SHEAR):
                for sign in (-1., 1.):
                    expected = joint.matched(tri.BASE, v, "brightness", .25 * sign)
                    before = tri.encode(info, v)
                    p = tri.encode(info, expected)
                    self.assertAlmostEqual(p[2], before[2])
                    self.assertGreater((p[1] - before[1]) * sign, 0.)
                    actual = tri.decode(info, v, p)
                    for k in study.physical("current"):
                        self.assertAlmostEqual(actual[k], expected[k], places=9)

    def test_one_crossing_and_pin(self):
        for info in (PIVOT, ADAPTIVE):
            v = {tri.LEVEL: 9., tri.MID: .5, study.MID: -.5, tri.CONTRAST: .3}
            p = tri.pivot(info, v)
            mid = tri.curve(info, v)[0][-3]
            original = tri.encode(info, v)
            updated = tri.decode(info, v, (*original[:2], original[2] + .03))
            j = np.array([0., p / 2., p, (mid + p) / 2., mid, mid + 1., 100.])
            delta = study._probe(info, updated, j) - study._probe(info, v, j)
            np.testing.assert_allclose(delta[[0, 2, 4, 5, 6]], 0., atol=1.e-10)
            self.assertLess(delta[1], 0.)
            self.assertGreater(delta[3], 0.)

    def test_illegal_intermediate_and_dead_axis(self):
        # The quadratic returns to zero at L=22.5. Its interior maximum
        # would push the physical contrast outside the legal interval.
        info = dict(ADAPTIVE, h=[40., -160.], g=[0., 0.])
        point = (22.5, 0., 0.)
        self.assertEqual(tri.decode(info, {}, point, check_path=False)[tri.CONTRAST], 0.)
        with self.assertRaises(ValueError):
            tri.decode(info, {}, point)
        for bad in (-1., tri.model.MAX_LEVEL + .001, np.nan):
            with self.assertRaises(ValueError):
                tri.decode(PIVOT, {}, (bad, .1, .1))
        dead = study.response(np.diag([0., 1., 1., 1., 1.]))
        self.assertEqual(dead["unique"][0], 0.)
        self.assertIn("minimum independence", study.gates(study.aggregate([dead])))

    def test_recovered_jacobian(self):
        for info in (PIVOT, SHEAR, ADAPTIVE):
            v = {tri.LEVEL: 5., tri.MID: .3, tri.CONTRAST: -.3, study.MID: .2}
            base = {k: info[k] for k in ("kind", "design")}
            J = study.compensation(info, v) @ study.jacobian(base, v)
            for i in range(3):
                offset = np.eye(3)[i] * 1.e-5
                sides = [tri.decode(info, v, tri.encode(info, v) + sign * offset) for sign in (-1, 1)]
                delta = [(sides[1][k] - sides[0][k]) / 2.e-5 for k in study.physical(info["design"])]
                np.testing.assert_allclose(J[i], delta, atol=1.e-7)

    def test_gate_each_look_and_control(self):
        eye = np.eye(5)
        stats = study.response(eye)
        self.assertEqual(study.gates(study.aggregate([stats] * 11)), [])
        for i in range(3):
            changed = eye.copy()
            changed[i] = eye[(i + 1) % 3]
            duplicate = study.response(changed @ changed.T)
            failures = study.gates(study.aggregate([stats] * 10 + [duplicate]))
            self.assertEqual(failures, ["peak overlap", "minimum independence"])
            changed[i] = eye[3]
            hidden = study.response(changed @ changed.T)
            self.assertEqual(study.gates(study.aggregate([hidden])), ["mean independence", "minimum independence"])
        self.assertEqual(decision.choose({"baseline": dict(design="current")}), ([], ["baseline"]))

    def test_local_ceilings_and_adaptive_limit(self):
        rng = np.random.default_rng(13)
        for _ in range(50):
            data = rng.normal(size=(5, 7))
            gram = data @ data.T
            ideal = study.ideal(gram)
            shear = np.eye(5)
            # L can add B and C, C can add B. B is the fixed approved path.
            shear[[0, 0, 2], [1, 2, 1]] = rng.normal(size=3)
            actual = study.response(shear @ gram @ shear.T)
            for row in (actual, ideal):
                self.assertTrue(np.all(np.array(row["unique"]) <= np.array(ideal["ceiling"]) + 1.e-9))

        for sign in (-1, 1):
            v = {tri.LEVEL: 4., tri.CONTRAST: 2.6 * sign}
            edits = study._matched(ADAPTIVE, v, 2, sign, tri.pivot(ADAPTIVE, v), None, None)
            np.testing.assert_allclose(edits, [[1, .2, .2], [2, .4, .4]], atol=1.e-7)
            v[tri.CONTRAST] = sign * 3.
            self.assertEqual(study._matched(ADAPTIVE, v, 2, sign, tri.pivot(ADAPTIVE, v), None, None), [])
