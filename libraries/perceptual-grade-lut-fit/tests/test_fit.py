import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from color_tools.perceptual_grade_lut_fit import cube, linear, metric, objective, optimizer, oracle


class FitTests(unittest.TestCase):
    def test_asymmetric_lattice(self):
        grid = cube.coordinates(3)
        np.testing.assert_equal(grid[[0, 1, 3, 9, -1]], [
            [0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [1, 1, 1]])
        codes = grid[:, [2, 0, 1]] * [0.3, 0.6, 0.7]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "synthetic.cube"
            np.savetxt(path, codes, header="LUT_3D_SIZE 3\nLUT_3D_INPUT_RANGE 0 1", comments="")
            read_grid, read_codes = cube.load_cube(path, expected_size=3)
            np.testing.assert_array_equal(read_grid, grid)
            np.testing.assert_allclose(read_codes, codes)
            with self.assertRaises(ValueError):
                cube.load_cube(path)

    def test_setting_recovery(self):
        ap1 = np.asarray(linear.cineon_to_ap1(cube.coordinates(7)))
        settings = np.asarray(linear.DEFAULTS) + np.array([.35, .012, -.009, .08, -.06, 5, -3, 4, -2])
        _, target = oracle.replay(settings, ap1)
        z0 = np.array(linear.to_unit(linear.DEFAULTS))
        compiled = objective.unit_value_gradient.lower(z0, ap1, target).compile()
        fit = minimize(compiled, z0, args=(ap1, target), method="L-BFGS-B", jac=True,
                       bounds=[(0., 1.)] * len(z0),
                       options={"maxiter": 350, "maxls": 35, "ftol": 1e-12, "gtol": 1e-6})
        _, restored = oracle.replay(linear.from_unit(fit.x), ap1)
        self.assertLess(optimizer.statistics(restored - target)["loss"], 1e-5)

    def test_nine_gradient_directions(self):
        ap1 = jnp.array([[0.32, 0.25, 0.21], [0.65, 0.51, 0.55], [.23, .29, .4]])
        theta = np.asarray(linear.DEFAULTS) + [.22, .003, -.005, .02, -.03, 6., -3., 2., -1.]
        target = metric.ucs(objective.shape(linear.DEFAULTS, ap1))
        _, gradient = objective.value_and_gradient(theta, ap1, target)
        forward = jax.jit(objective.loss)
        steps = (np.asarray(linear.UPPER) - linear.LOWER) * 1e-6
        offsets = np.diag(steps)
        central = np.array([float(forward(theta + d, ap1, target) - forward(theta - d, ap1, target))
                            for d in offsets]) / (2 * steps)
        np.testing.assert_allclose(gradient, central, atol=1e-5, rtol=2e-4)

    def test_weighted_compiled_gradient_uses_lattice_mass(self):
        ap1 = jnp.array([[.32, .25, .21], [.65, .51, .55], [.23, .29, .4]])
        theta = np.asarray(linear.DEFAULTS) + [.22, .003, -.005, .02, -.03, 6., -3., 2., -1.]
        target = metric.ucs(objective.shape(linear.DEFAULTS, ap1))
        weights = np.array([0., 2., 1.])
        residual = np.asarray(metric.ucs(objective.shape(theta, ap1)) - target)
        expected = np.average(np.sum(residual * residual, axis=-1), weights=weights)

        z = np.asarray(linear.to_unit(theta))
        compiled = objective.compile_unit_gradient(z, ap1, target, weights)
        value, gradient = compiled(z, ap1, target)
        self.assertAlmostEqual(float(value), expected, places=10)

        central = []
        for axis in range(len(z)):
            step = 1e-5
            offset = np.zeros_like(z)
            offset[axis] = step
            central.append(float(objective.unit_loss(z + offset, ap1, target, weights)
                                - objective.unit_loss(z - offset, ap1, target, weights)) / (2 * step))
        np.testing.assert_allclose(gradient, central, atol=2e-5, rtol=2e-4)

    def test_weighted_statistics_ignore_zero_support(self):
        residual = np.array([[1., 0., 0.], [2., 0., 0.], [1000., 0., 0.]])
        stats = optimizer.statistics(residual, np.array([.96, .04, 0.]))
        self.assertAlmostEqual(stats["loss"], 1.12)
        self.assertAlmostEqual(stats["mean_delta_e"], 1.04)
        self.assertEqual(stats["p95_delta_e"], 1.)
        self.assertEqual(stats["max_delta_e"], 2.)
        self.assertEqual(stats["worst_vertex"], 1)
