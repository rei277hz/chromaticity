"""Controls, signed continuity, algebraic inverse and conditional qualification for Study 006."""
import json
import os
from pathlib import Path
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b02_color, jmh_shadow as sh, jmh_six_decision as decision
from color_tools.perceptual_grade_lut_fit import jmh_six_model as model, ok_model, warp_kernels


class StudyTests(unittest.TestCase):
    def test_preserves_control_layout_and_curve(self):
        base = model.design(model.BASE)
        v = {sh.LOW: 5., "input_midtones_ev": .5, "midtone_contrast": .25, "merged_black_level": 17.}
        for key in ("stable", model.CONTINUOUS, *model.TAILS):
            d = model.design(key)
            self.assertEqual(d.limits, base.limits)
            self.assertEqual(d.layout, base.layout)
            self.assertEqual(d.names_for("xyz"), base.names_for("xyz"))
            self.assertEqual(len(d.names_for("xyz")), 60)
            self.assertEqual(len(d.names_for("aces")), 63)
            for x, y in zip(model.toe.curve(d, v), model.toe.curve(base, v), strict=True):
                np.testing.assert_array_equal(x, y)
            for level in (0., 17., model.toe.MAX_LEVEL):
                self.assertEqual(d.black_endpoint(level), base.black_endpoint(level))

    def test_signed_zero_plane_and_colorless_origin(self):
        d = model.design(model.CONTINUOUS)
        j = jnp.array([-1.e-12, -0., 0., 1.e-12])
        x = jnp.stack((j, 5. + 0. * j, -3. + 0. * j), axis=-1)
        regional = b02_color._Smooth(jnp.array([0., 1., 45., 100., 207.]),
                                     jnp.array([.1, .175, .375, .525, 1.]), jnp.array([.75, 0., -.5]))
        baseline = ok_model._native_regional(x, regional, False)
        self.assertGreater(abs(float(baseline[1, 1] - baseline[0, 1])), 1.)
        moved = d.regional_saturation(x, regional, False)
        np.testing.assert_allclose(moved[:, 1:], x[:, 1:] * 2.**.75, rtol=1.e-12)
        np.testing.assert_allclose(d.regional_saturation(moved, regional, True), x, atol=1.e-12)
        np.testing.assert_array_equal(d.regional_saturation(jnp.zeros_like(x), regional, False), 0.)

    def test_saturation_continuity_and_signed_inverse(self):
        for key in model.TAILS:
            d = model.design(key)
            for stops, contrast in ((0., 1.), (1.5, 1.25), (-1., .75)):
                theta = sh.parameters(d, dict(saturation_stops=stops, saturation_contrast=contrast))
                for j in (0., 10., -100.):
                    p = abs(j) * d.layout[8]
                    join = p + (0. if key == "tail-pivot" else 59.)
                    r = np.unique(np.r_[0., np.geomspace(1.e-10, 1.e7, 501), p, join, join + 1.e-6])
                    points = jnp.asarray(np.stack((j + np.zeros_like(r), .6 * r, -.8 * r), axis=-1))
                    out = d.global_saturation(theta, points, d.layout[8], False)
                    norm = np.linalg.norm(out[:, 1:], axis=-1)
                    self.assertTrue(np.all(np.diff(norm) > 0.))
                    self.assertAlmostEqual(float((norm[-1] - norm[-2]) / (r[-1] - r[-2])), 1., places=7)
                    idx = np.searchsorted(r, join)
                    self.assertAlmostEqual(float((norm[idx + 1] - norm[idx]) / (r[idx + 1] - r[idx])),
                                           2.**stops * contrast, places=5)
                    np.testing.assert_allclose(d.global_saturation(theta, out, d.layout[8], True),
                                               points, atol=1.e-11, rtol=1.e-10)
                    if stops == 0.:
                        np.testing.assert_allclose(out, points, atol=1.e-11, rtol=1.e-12)

    def test_warp_midpoints_and_wrap(self):
        d = model.design(model.CONTINUOUS)
        anchors = jnp.arange(30.).reshape(6, 5) * .02
        law = ("linear", "knots", "fixed")
        t = jnp.array([0., .5 - 1.e-8, .5, .5 + 1.e-8, 1.])
        for k in range(6):
            i = jnp.repeat(k, len(t))
            known = warp_kernels.density(law, anchors, i, t)
            np.testing.assert_allclose(d.density(law, anchors, i, t), known, atol=1.e-14, rtol=1.e-14)

    def test_assess_keeps_real_failures_and_separates_chart_derivatives(self):
        row = dict(id="test", fit=dict(reasons=[]), probe=dict(failures=["validation minimum independence"],
                                                              checks={"validation": {}}))
        scene = dict(failures=[], safety=dict(float64=dict(maximum=1.e-9)))
        replay = dict(inverse64=dict(test=dict(maximum=1.e-9)))
        self.assertEqual(decision.assess(row, scene, replay), [])
        row["probe"]["failures"].append("black spill")
        scene["failures"].append("mean overlap")
        replay["inverse64"]["test"]["maximum"] = 2.e-8
        self.assertCountEqual(decision.assess(row, scene, replay), ["mean overlap", "black spill",
                                                                   "chart float64 inverse"])


@unittest.skipUnless("PRECISION" in os.environ, "requires fitted chart results")
class FittedTests(unittest.TestCase):
    def test_corrected_midpoint_on_full_f32_batch(self):
        evidence = json.loads(Path(os.environ["PRECISION"]).read_bytes())
        record = evidence["midpoint"]
        self.assertEqual(record["index"], 34620)
        self.assertEqual(evidence["totals"]["full32"]["thresholds"]["0.01"]["count"], 23)
        for key in ("stable", model.CONTINUOUS):
            self.assertLess(record["designs"][key]["inverse_error"], 1.e-5)
            self.assertLess(record["designs"][key]["forward_error"], 1.e-5)
