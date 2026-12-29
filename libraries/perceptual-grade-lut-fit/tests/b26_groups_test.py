"""Tests for the B26 restricted continuations and paired stage replay."""
from types import SimpleNamespace
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_a02, b25_model, b26_groups as study, f9_model


class GroupsTest(unittest.TestCase):
    def test_partition(self):
        d = b25_model.design()
        masks = study.groups(d)
        self.assertEqual([int(mask.sum()) for mask in masks.values()], [9, 31, 5, 2, 1, 10, 2, 40, 14, 60])
        np.testing.assert_array_equal(masks["full"], d.mask("xyz"))
        self.assertFalse(masks["full"][b25_model.OUTPUT].any())

    def test_frozen_optimizer_and_physical_settings(self):
        start = np.array([.25, .75])
        reserve = SimpleNamespace(per_grade_curvature=None, compiled=lambda z, rows: (3., np.array([1., 2.])))
        objective = study.Restricted(reserve, np.array([True, False]), start)
        loss, grad = objective.compiled(start, None)
        self.assertEqual(loss, 3.)
        np.testing.assert_array_equal(grad, [1., 0.])
        with self.assertRaisesRegex(ValueError, "frozen"):
            objective.compiled(start[::-1], None)
        d = b25_model.design()
        controls = study.controls(d, d.origin, d.reset)
        changed = dict(controls)
        knob = next(iter(changed))
        changed[knob] = dict(controls[knob], value=123.)
        with self.assertRaisesRegex(ValueError, "escaped"):
            study.physical_changes(d, study.groups(d)["global"], controls, changed)

    def test_paired_metric(self):
        a = np.array([[0., 0., 0.], [-1., 0., 0.]])
        b = np.array([[0., 1., 0.], [1., 0., 0.]])
        r = study.stage_metrics(a, b, np.array([1., 3.]))
        self.assertAlmostEqual(r["rms_q"], .5)
        self.assertAlmostEqual(r["rms_ab"], .5)
        self.assertAlmostEqual(r["rms_ja"], np.sqrt(3.))
        self.assertAlmostEqual(r["a02"]["negative_ja"], .75)
        self.assertAlmostEqual(r["b25"]["negative_ja"], 0.)

    def test_trace_matches_both_native_evaluators(self):
        scene = np.array([[.15, .20, .09], [-.10, .15, .1], [.2, -.3, .7], [.01, .01, .01]])
        for d, engine in ((b25_a02.DESIGN, f9_model), (b25_model.design(), b25_model)):
            unit = .9 * d.origin + .1 * .65
            theta = engine.decode(unit, d.mask("xyz"), d)
            points, traced = study.trace(d, theta, scene)
            expected = engine.render(theta, scene, design=d, mode="xyz")[1]
            np.testing.assert_allclose(traced, expected, rtol=1.e-9, atol=1.e-8)
            self.assertEqual(len(points), len(study.STAGES))
            self.assertFalse(np.allclose(points[2], points[3]))
            if engine == b25_model:
                np.testing.assert_array_equal(points[6], points[7])
            else:
                self.assertFalse(np.allclose(points[6], points[7]))
