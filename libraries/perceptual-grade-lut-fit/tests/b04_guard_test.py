"""The B04 hue-sector floor must constrain optimizer steps and preserve the matched starts."""
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b04_model, b04_search, control_curvature as solver, full_search,
)


class HueGuardTests(TestCase):
    def test_both_matched_starts_pass_both_guards(self):
        for mode in ("aces", "xyz"):
            original = b04_search.starts_for([b04_model.Design(9)], mode, starts=2)
            self.assertEqual([i for _, i, _ in original], [0, 1])
            for gap in (.001, .01):
                design = b04_model.Design(9, hue_gap=gap)
                jobs = b04_search.starts_for([design], mode, starts=2)
                for (_, _, before), (_, _, after) in zip(original, jobs, strict=True):
                    np.testing.assert_array_equal(before, after)
                    self.assertTrue(design.certified(design.warp_values(after)))

    def test_guard_is_a_step_constraint_at_the_last_to_first_seam(self):
        training = np.zeros((1, 3)), np.zeros((1, 3)), np.ones(1)

        def curvature(x, *, diagonal, **kwargs):
            return 2. * (np.ones_like(x) if diagonal else np.eye(len(x)))

        def quadratic(z, _, target):
            delta = z - target
            return delta @ delta, 2. * delta

        for name in ("scaled", "gauss-newton"):
            for gap in (b04_model.HUE_GAP, .001, .01):
                with self.subTest(solver=name, gap=gap):
                    design = b04_model.Design(9, hue_gap=gap)
                    x = design.origin
                    target = x.copy()
                    target[solver.ANGLES[[5, 0]]] = [.9, .1]
                    target[0] = .05
                    make_stepper = solver.prepare(name, training, design, "xyz", x, measure_fn=curvature)
                    result = full_search.solve(
                        quadratic, x, None, target, max_iterations=1, stepper=make_stepper(),
                        decode=np.array, decode_warp=design.warp_values, certify=design.certified, include_unit=True)
                    self.assertEqual(result["iterations"], 1)
                    self.assertEqual(result["certificate_rejections"], 0)
                    end = np.asarray(result["best_unit"])
                    self.assertLess(end[0], x[0])
                    warp = design.warp_values(end)
                    self.assertTrue(design.certified(warp))
                    angles = warp[2:-1:5]
                    self.assertAlmostEqual(60. + angles[0] - angles[-1], gap + 1.e-7, places=8)
