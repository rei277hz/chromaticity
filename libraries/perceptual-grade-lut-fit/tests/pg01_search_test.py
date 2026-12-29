"""Check direct matrix trials independently of the chart and the pixel model."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_convergence as search, control_curvature as curvature, control_protection as study, full_search,
)


class Quadratic:
    PARENT = study.PARENT

    def __init__(self, target):
        self.target = target

    @staticmethod
    def decode(point, *, active, design):
        return point

    def compiled(self, point, rows, **kwargs):
        delta = point - self.target
        return delta @ delta, 2. * delta

    @staticmethod
    def per_grade_curvature(point, **kwargs):
        return np.ones_like(point)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.origin = study.BASELINE.origin.copy()
        self.origin[:9] = np.eye(3).ravel()
        self.origin[0], self.origin[8] = 1.5, -.5

    def solve(self, solver, target, **options):
        def evaluate(point, rows, unused):
            delta = point - target
            return delta @ delta, 2. * delta

        stepper = curvature.Stepper("scaled", lambda p: 2. * np.ones_like(p)) if solver == "scaled" else None
        return full_search.solve(
            evaluate, self.origin, None, None, include_unit=True, max_iterations=10,
            decode=np.array, decode_warp=study.PARENT.warp_values, certify=study.PARENT.certified,
            stepper=stepper, **options,
        )

    def test_matrix_is_free_and_remaining_sliders_stay_bounded(self):
        target = self.origin.copy()
        target[[0, 8, 9, 10]] = [2.5, -1.5, -1., 2.]
        for solver in ("reference", "scaled"):
            with self.subTest(solver=solver):
                result = self.solve(solver, target, unbounded=9)
                np.testing.assert_allclose(result["best_unit"][:9], target[:9], atol=1.e-6)
                np.testing.assert_allclose(result["best_unit"][9:11], [0., 1.], atol=1.e-6)
                self.assertNotIn("feasibility_rejections", result)
        with self.assertRaisesRegex(ValueError, "unit box"):
            self.solve("reference", target)
        with self.assertRaisesRegex(ValueError, "Infeasible"):
            self.solve("scaled", target, unbounded=9, feasible=lambda p: False)
        self.origin[9] = -1.
        with self.assertRaisesRegex(ValueError, "unit box"):
            self.solve("scaled", target, unbounded=9)

    def test_matrix_constraints_reject_trials_before_evaluation(self):
        target = self.origin.copy()
        target[0] = 2.5
        for solver in ("reference", "scaled"):
            with self.subTest(solver=solver):
                seen = []
                result = self.solve(solver, target, unbounded=9, feasible=lambda p: p[0] <= 1.5625,
                                    observer=lambda p, loss: seen.append(p[0]))
                self.assertEqual(len(seen), result["evaluations"])
                self.assertEqual(max(seen), 1.5625)
                self.assertEqual(result["certificate_rejections"], 0)
                self.assertGreater(result["feasibility_rejections"], 0)

    def test_worker_observes_finite_backtracks_per_job(self):
        target = self.origin.copy()
        target[0] = 2.5
        kernel = Quadratic(target)
        scene = np.ones((1, 3))
        seen = [[], []]
        jobs = [(study.BASELINE, i + 10, self.origin.copy()) for i in range(2)]

        def observer(i):
            def observe(point, loss):
                seen[i].append((point[0], loss))
                point[0] = 0.  # An observer cannot alter the solver's candidate.
            return observe

        run, _ = search.worker(
            (scene, scene, np.ones(1)), jobs, "xyz", "scaled", 1, trace=False, model=kernel,
            kernels=kernel, unbounded=9, observer_factory=observer, feasible=lambda p: p[0] < 4.,
        )
        for i in (1, 0):
            result = run(i)
            self.assertEqual(result["start"], i + 10)
            self.assertEqual(result["feasibility_rejections"], 0)
            self.assertEqual(seen[i], [(1.5, 1.), (3.5, 1.), (2.5, 0.)])
            self.assertEqual(result["best_unit"][0], 2.5)
