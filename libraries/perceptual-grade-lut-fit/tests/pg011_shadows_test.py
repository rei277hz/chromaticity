"""Model, transfer and selection checks for the PG 0.1.1 Toning experiment."""
import json
import os
from pathlib import Path
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    linear, pg012_model as model, pg012_reference as ref, pg011_shadows_fit as fit,
    pg011_shadows_report as report, pg012_spec as spec,
)


class ShadowsTest(unittest.TestCase):
    def test_exact_baseline_and_single_changed_landmark(self):
        base = model.design()
        self.assertEqual(fit.design(0).key, "PG 0.1.1")
        self.assertEqual(fit.design(0).layout[3], spec.neutral(203. * 2.**-16.5))
        self.assertEqual(fit.design(16).layout, base.layout)
        self.assertEqual(base.key, "PG 0.1.2")
        self.assertEqual(len(report.GRID), 23)
        for i, ev in enumerate(report.GRID):
            d = fit.design(i)
            self.assertEqual(d.layout[:3] + d.layout[4:], base.layout[:3] + base.layout[4:])
            self.assertEqual(d.layout[3], spec.neutral(203. * 2.**ev))
            self.assertEqual(d.layout[4], spec.neutral(203. * 2.**-5))
        with self.assertRaises(ValueError):
            fit.design(23)

    def test_all_frozen_grades_export_and_replay(self):
        seeds = json.loads(Path(os.environ["SEEDS"]).read_text())
        rows = seeds["models"]["toe-lift-36"]["fits"]
        self.assertEqual(len(rows), 9)
        d = fit.design(0)
        for row in rows:
            with self.subTest(grade=row["grade"]):
                values = fit.frozen(seeds, row["grade"], row["mode"])
                self.assertEqual(fit.compensate(values, d, d), (values, {}))
                start = fit.encode(values, d, row["mode"])
                theta = ref.parameters(values)
                np.testing.assert_allclose(start[:9].reshape(3, 3) + np.eye(3),
                                           linear.ap1_matrix(theta, d.linear_axes), atol=1.e-12)
                changed, clips = fit.compensate(values, d, fit.design(22))
                self.assertFalse(clips)
                fit.encode(changed, fit.design(22), row["mode"])

    def test_shared_interval_is_exact_on_both_sides(self):
        a, b = fit.design(0), fit.design(15)
        original = dict(toning_shadows_a=7., toning_shadows_b=-3., toning_low_midtones_a=-1.,
                        toning_low_midtones_b=2., toning_highlights_b=5.)
        shifted, clips = fit.compensate(original, a, b)
        self.assertFalse(clips)
        heights = np.linspace(b.layout[3], 240., 129)
        points = jnp.array(np.column_stack((np.r_[heights, -heights], np.ones((258, 2)))))
        before = model.prepare_stage(ref.parameters(original), a)("N", points, inverse=False)
        after = model.prepare_stage(ref.parameters(shifted), b)("N", points, inverse=False)
        np.testing.assert_allclose(before, after, atol=1.e-12)
        extreme = dict(original, toning_shadows_a=100.)
        clipped, clips = fit.compensate(extreme, b, a)
        self.assertGreater(clips["toning_shadows_a"], 100.)
        self.assertEqual(clipped["toning_shadows_a"], 100.)

    def test_pre_toning_lightness_includes_black(self):
        d = fit.design(18)
        theta = ref.parameters(dict(merged_black_level=7., toning_shadows_a=5.))
        self.assertAlmostEqual(float(fit.before_toning(theta, jnp.zeros((1, 3)), design=d)[0]), 7.)

    def test_mean_of_ratios_and_strict_gates(self):
        base = {i: float(2**i) for i in range(9)}
        losses = dict(base)
        losses[0] *= 1.1
        h = report.compare(losses, base)
        self.assertAlmostEqual(h["mean"], 10. / 9.)
        self.assertTrue(report.passes(h))
        losses[0] += 1.e-5
        self.assertFalse(report.passes(report.compare(losses, base)))
        self.assertTrue(report.passes(report.compare({i: v * 1.02 for i, v in base.items()}, base)))
        self.assertFalse(report.passes(report.compare({i: v * 1.021 for i, v in base.items()}, base)))
        losses.pop(1)
        with self.assertRaises(ValueError):
            report.compare(losses, base)

    def test_retract_once_and_resolve_isolated_failures(self):
        screen = {i: i < 14 for i in range(23)}
        confirmed = {0: True, 13: True, 14: False, 15: False}
        self.assertEqual(report.select(screen, confirmed, {}), dict(recommended=13, first_failure=14))
        del confirmed[13]
        with self.assertRaises(ValueError):
            report.select(screen, confirmed, {})
        confirmed.update({13: True, 15: True, 16: False, 17: False})
        with self.assertRaises(ValueError):
            report.select(screen, confirmed, {})
        self.assertEqual(report.select(screen, confirmed, {14: True})["recommended"], 15)
        self.assertEqual(report.select(screen, confirmed, {14: False})["recommended"], 13)
        del confirmed[14]
        with self.assertRaises(ValueError):
            report.select(screen, confirmed, {})

    def test_upper_limit_is_censored(self):
        screen = dict.fromkeys(range(23), True)
        with self.assertRaises(ValueError):
            report.select(screen, {0: True}, {})
        self.assertEqual(report.select(screen, {0: True, 22: True}, {}), dict(recommended=22, first_failure=None))

    def test_confirmation_can_move_the_crossing(self):
        screen = {i: i < 16 for i in range(23)}
        full = {0: True, 15: True, 16: True, 17: False}
        with self.assertRaises(ValueError):
            report.select(screen, full, {})
        full[18] = False
        self.assertEqual(report.select(screen, full, {}), dict(recommended=16, first_failure=17))
        full.update({14: True, 15: False, 16: False})
        self.assertEqual(report.select(screen, full, {}), dict(recommended=14, first_failure=15))
