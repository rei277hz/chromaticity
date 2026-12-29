"""Independent Linear matrix recovery and range diagnostics, with no private charts."""
import json
import unittest

import jax
import numpy as np

from color_tools.color_core import linear as color
from color_tools.perceptual_grade_lut_fit import linear, pg01_linear, pg01_matrix as matrix


class MatrixTests(unittest.TestCase):
    def test_recovers_all_nine_independent_native_controls(self):
        axes = linear.opponent_axes(pg01_linear.AXES)
        for values in (linear.DEFAULTS,
                       (.75, .28, .31, -1.4, .7, 140., -65., -75., 105.),
                       (-6., .45, .35, 2., -2., -10., 150., 142., -12.)):
            values = np.asarray(values)
            with self.subTest(values=values):
                expected = np.asarray(linear.linear_matrix(values, axes))
                np.testing.assert_allclose(matrix.matrix_from_values(values), expected, atol=1.e-13)
                row = matrix.decompose(expected)
                self.assertTrue(row["safe"])
                self.assertTrue(row["reachable"], row)
                self.assertEqual(row["violations"], [])
                self.assertEqual(row["reasons"], [])
                np.testing.assert_allclose(row["values"], values, rtol=1.e-10, atol=1.e-10)
                np.testing.assert_allclose(row["gains"], np.exp2(-values[3:5]), rtol=1.e-11)
                self.assertLess(row["residual"], 1.e-11)
                json.dumps(row, allow_nan=False)

    def test_negative_determinant_and_heading_seam(self):
        values = linear.DEFAULTS.copy()
        values[7] = 180.
        matrix_xyz = matrix.matrix_from_values(values)
        row = matrix.decompose(matrix_xyz)
        self.assertLess(row["det_xyz"], 0.)
        self.assertTrue(row["reachable"], row)
        self.assertAlmostEqual(abs(row["values"][7]), 180.)
        np.testing.assert_allclose(matrix.matrix_from_values(row["values"]), matrix_xyz, atol=1.e-13)

    def test_differentiable_box_matches_host(self):
        z = np.array([.51, .4, .35, .3, .4, .15, .6, .6, .25])
        delta = np.linspace(-.3, .5, 9)
        for domain in (matrix.PRODUCT, matrix.EXPANDED):
            def evaluate(point):
                return matrix.jax_matrix(matrix.from_unit(point, domain))

            def host(point):
                return matrix.matrix_from_values(matrix.from_unit(point, domain, xp=np))

            value, tangent = jax.jvp(jax.jit(evaluate), (z,), (delta,))
            np.testing.assert_allclose(value, host(z), atol=1.e-11)
            finite = (host(z + 1.e-6 * delta) - host(z - 1.e-6 * delta)) / 2.e-6
            np.testing.assert_allclose(tangent, finite, rtol=1.e-6, atol=1.e-8)
        np.testing.assert_allclose(matrix.from_unit(z), linear.from_unit(z), atol=1.e-13)

    def test_polygon_limits_and_projection(self):
        for domain in (matrix.PRODUCT, matrix.EXPANDED):
            for x in (0., .2, .7, 1.):
                for y in (0., .5, 1.):
                    z = np.full(9, .5)
                    z[1:3] = x, y
                    values = matrix.from_unit(z, domain, xp=np)
                    self.assertTrue(matrix.contains(values, domain))
                    unit = matrix.to_unit(values, domain)
                    np.testing.assert_allclose(matrix.from_unit(unit, domain, xp=np), values, atol=1.e-12)
            invalid = linear.DEFAULTS.copy()
            invalid[1:3] = .75, .1
            with self.assertRaises(ValueError):
                matrix.to_unit(invalid, domain)
            projected = matrix.project(invalid, domain)
            self.assertTrue(matrix.contains(projected, domain))
            self.assertGreater(np.linalg.norm(projected - invalid), .01)
            np.testing.assert_allclose(matrix.project(projected, domain), projected, atol=1.e-12)

    def test_reports_range_shortfalls_without_projecting(self):
        values = np.array([7., .04, .92, -3., 0., 225., -10., 13., 16.])
        self.assertFalse(matrix.contains(values))
        self.assertTrue(matrix.contains(values, matrix.EXPANDED))
        row = matrix.decompose(matrix.matrix_from_values(values))
        self.assertFalse(row["reachable"])
        self.assertEqual(row["reasons"], [])
        self.assertEqual(row["violations"], ["exposure", "source_y", "cr_balance", "cr_spread"])
        np.testing.assert_allclose(row["values"], values, atol=1.e-10)
        np.testing.assert_allclose(matrix.jax_matrix(values), matrix.matrix_from_values(values), atol=1.e-11)
        with self.assertRaises(ValueError):
            matrix.to_unit(row["values"])
        unit = matrix.to_unit(row["values"], matrix.EXPANDED)
        np.testing.assert_allclose(matrix.from_unit(unit, matrix.EXPANDED), values, atol=1.e-10)

    def test_unsafe_source_keeps_cat16_margin(self):
        # Source cones can be positive and still fail the specified xy safety margin.
        a, b, c = pg01_linear.WHITE_PLANES[4]
        values = linear.DEFAULTS.copy()
        values[1:3] = 0., -c / b - .0005
        self.assertFalse(matrix.contains(values, matrix.EXPANDED))
        row = matrix.decompose(matrix.matrix_from_values(values))
        self.assertIn("source_cone_margin", row["reasons"])
        self.assertFalse(row["reachable"])
        self.assertLess(row["cone_margin"], 0.)

    def test_independent_range_widening_never_changes_safety_limits(self):
        lo, hi = matrix.EXPANDED
        values = np.array([-12., .04, .91, 4. - 1.e-7, 0., -100., 400., -180., 180.])
        wider = matrix.expand(matrix.EXPANDED, values)
        self.assertEqual(wider.lower, (-24., *lo[1:]))
        self.assertEqual(wider.upper, (*hi[:3], 8., *hi[4:6], 900., *hi[7:]))
        self.assertEqual(matrix.expand(wider, values), wider)
        mixed = matrix.Domain(matrix.PRODUCT.lower, (*hi[:1], *matrix.PRODUCT.upper[1:]))
        self.assertTrue(matrix.contains([8., *linear.DEFAULTS[1:]], mixed))
        self.assertFalse(matrix.contains([-8., *linear.DEFAULTS[1:]], mixed))

    def test_no_positive_exposure_or_reference_gain(self):
        self.assertIn("nonpositive_exposure", matrix.decompose(-np.eye(3))["reasons"])
        basis = linear.opponent_axes(pg01_linear.AXES).basis
        for i, axis in enumerate(("red", "blue"), 1):
            target = basis.copy()
            target[:, i] *= -1.
            row = matrix.decompose(target @ np.linalg.inv(basis))
            self.assertIn(f"nonpositive_{axis}_gain", row["reasons"])
            self.assertIsNone(row["values"])
            self.assertFalse(row["reachable"])

    def test_both_relative_inverse_guards_and_invalid_inputs(self):
        # Make two rows of the AP1-to-cone matrix nearly coincident.
        bad = np.array([[1., 0., 0.], [1., 1.e-8, 0.], [0., 0., 1.]])
        cone_case = np.asarray(color.ICAT16) @ bad @ linear.XYZ_D65_TO_AP1
        self.assertIn("xyz_inverse_guard", matrix.decompose(bad)["reasons"])
        self.assertIn("cone_inverse_guard", matrix.decompose(cone_case)["reasons"])
        for value in (np.zeros((3, 3)), bad, cone_case, np.full((3, 3), np.nan), np.zeros(9)):
            self.assertFalse(matrix.safe(value))
            row = matrix.decompose(value)
            self.assertFalse(row["reachable"])
            self.assertTrue(row["reasons"])
            json.dumps(row, allow_nan=False)
