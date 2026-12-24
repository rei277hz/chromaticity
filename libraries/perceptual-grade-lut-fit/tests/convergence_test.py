"""The curvature benchmark must preserve the certified full-data objective."""
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_convergence as benchmark, control_curvature as solver, control_protection as study,
    control_toning_search as search, full, full_search,
)


class ConvergenceTest(unittest.TestCase):
    def test_reference_checkpoints_reproduce_uninstrumented_solves(self):
        initial = study.BASELINE.origin.copy()
        weights = np.geomspace(.1, 100., len(initial))

        def cost(point, _, target):
            delta = point - target
            return (weights * delta) @ delta, 2. * weights * delta

        def solve(steps, observe=None):
            return full_search.solve(cost, initial, None, np.full_like(initial, .6),
                                     decode=np.array, decode_warp=study.PARENT.warp_values,
                                     certify=study.PARENT.certified, include_unit=True,
                                     max_iterations=steps, observe=observe)

        trace = benchmark.Trace(None)
        self.assertEqual(solve(20, trace), solve(20))
        for point in trace.rows:
            capped = solve(point["iterations"])
            for k in ("evaluations", "iterations", "best_unit", "jax_loss", "certificate_rejections"):
                self.assertEqual(capped[k], point[k])

    def test_deterministic_distinct_photo_sample(self):
        weights = np.geomspace(.0001, 1., 26000)
        weights[123] = 8000.
        rows, mass = solver.sample(weights)
        self.assertEqual(len(np.unique(rows)), 1024)
        self.assertAlmostEqual(mass.sum(), 1.)
        self.assertAlmostEqual(mass[0], weights[123] / weights.sum())
        self.assertEqual(rows[0], 123)
        again = solver.sample(weights.copy())
        np.testing.assert_array_equal(rows, again[0])
        np.testing.assert_array_equal(mass, again[1])
        np.testing.assert_allclose(solver.sample([2., 1.])[1], [2. / 3., 1. / 3.])

    def test_wrap_and_active_faces(self):
        x = study.BASELINE.origin.copy()
        # Offsets straddle the +/-180 slider seam while the six angles stay ordered.
        x[solver.ANGLES] = (np.array([160., 175., -178., -160., -172., 168.]) + 180.) / 360.
        self.assertTrue(study.PARENT.certified(study.PARENT.warp_values(x)))
        direction = np.zeros_like(x)
        direction[solver.ANGLES] = [0., 1., -1., 0., 1., -1.]
        direction[0] = -3.
        end = solver._endpoint(x, direction)
        self.assertTrue(study.PARENT.certified(study.PARENT.warp_values(end)))
        self.assertEqual(end[0], 0.)
        self.assertTrue((solver.GAP_ROWS @ (end - x)[solver.ANGLES] <= solver._gap_room(x) + 1.e-11).all())
        hessian = np.array([[3., 1.], [1., 2.]])
        step = solver._bounded_step(hessian, np.array([2., -1.]), np.array([.1, .1]),
                                    np.zeros((0, 2)), np.array([]))
        np.testing.assert_allclose(step, [-.1, .55])

    def test_full_loss_descent_certification_and_refresh(self):
        initial = study.BASELINE.origin.copy()
        target = initial.copy()
        target[0] = -1.
        target[solver.ANGLES[:2]] = [.8, .2]
        for name in benchmark.LIMITS:
            evaluated = []

            def quadratic(z, rows, unused):
                self.assertTrue(study.PARENT.certified(study.PARENT.warp_values(z)))
                np.testing.assert_array_equal(rows, np.arange(2050))
                evaluated.append(z.copy())
                delta = z - target
                return np.dot(delta, delta), 2. * delta

            def curvature(z):
                return 2. * (np.ones_like(z) if name == "scaled" else np.eye(len(z)))

            stepper = None if name == benchmark.REFERENCE else solver.Stepper(name, curvature)
            trace = benchmark.Trace(stepper)
            result = full_search.solve(quadratic, initial, np.arange(2050), None, max_iterations=12,
                                       decode=np.array, decode_warp=study.PARENT.warp_values,
                                       certify=study.PARENT.certified, include_unit=True, observe=trace, stepper=stepper)
            self.assertEqual(result["evaluations"], len(evaluated))
            self.assertLess(result["jax_loss"], trace.rows[0]["jax_loss"])
            if name != benchmark.REFERENCE:
                self.assertAlmostEqual(result["best_unit"][0], 0., places=8)
                self.assertEqual(result["certificate_rejections"], 0)
                self.assertEqual(stepper.calls, 1 if name == "scaled" else len(evaluated) - 1
                                 + int(result["termination"].startswith("no certified")))
            for row in trace.rows:
                self.assertAlmostEqual(row["jax_loss"], min(np.sum((y - target)**2)
                                                            for y in evaluated[:row["evaluations"]]))
        stepper = solver.Stepper("scaled", lambda z: 2. * np.ones_like(z))
        for i in range(101):
            stepper(initial, 1., np.ones_like(initial), np.ones_like(initial), [], i,
                    lambda z: True, lambda z: (0., z))
        self.assertEqual(stepper.calls, 3)

    def test_weighted_gram_matches_full_residual_derivatives(self):
        scene = np.array([[0., 0., 0.], [.18, .18, .18], [.21, .031, .072], [.05, .63, .24]])
        mass = np.array([.03, .21, .19, .57])
        for mode, design in zip(("xyz", "aces"), benchmark.DESIGNS, strict=True):
            z = search.tasks([design], mode, starts=32)[3][2]
            kwargs = dict(design=design, mode=mode)
            gram = np.asarray(solver.curvature(z, scene, mass, **kwargs, diagonal=False))
            diagonal = np.asarray(solver.curvature(z, scene, mass, **kwargs, diagonal=True))
            np.testing.assert_allclose(gram.diagonal(), diagonal, atol=1.e-8)
            np.testing.assert_array_equal(diagonal[~design.mask(mode)], 0.)
            direction = np.linspace(-1., 1., len(z))

            def forward(p):
                return study.render(study.decode(p, design.mask(mode), design), scene, **kwargs)[1]

            tangent = jax.jvp(forward, (z,), (direction,))[1]
            expected = 2. * np.sum(mass[:, None] * np.square(tangent))
            np.testing.assert_allclose(direction @ gram @ direction, expected, rtol=1.e-7)
            self.assertTrue(np.isfinite(gram).all())

    def test_compiled_worker_checkpoints(self):
        scene = np.random.default_rng(2383).uniform(.001, .5, size=(1071, 3))
        mass = np.arange(1., len(scene) + 1.)
        jobs = search.tasks([benchmark.DESIGNS[1]], "aces", starts=32)
        data = scene, scene * 80., mass
        losses = []
        for name in benchmark.LIMITS:
            run, compilation = benchmark.worker(data, jobs, "aces", name, 2)
            record = run(2)
            self.assertGreater(compilation, 0.)
            self.assertGreater(record["iterations"], 0)
            self.assertEqual(record["jax_loss"], record["trace"][-1]["jax_loss"])
            self.assertLess(record["jax_loss"], record["trace"][0]["jax_loss"])
            self.assertTrue(study.PARENT.certified(np.asarray(record["settings"])[full.WARP]))
            losses.append(record["trace"][0]["jax_loss"])
        np.testing.assert_array_equal(losses, np.full(3, losses[0]))
