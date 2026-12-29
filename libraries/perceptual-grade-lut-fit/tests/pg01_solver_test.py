"""PG 0.1 matrix fitting contracts independent of the private corpus."""
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b22_fit as fit, linear, pg01_matrix as matrix, pg01_model as model, pg01_solver as solver,
)


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.d = model.design()
        self.unit = self.d.origin.copy()
        self.values = np.array([.25, .34, .31, -.2, .6, -97., 32., 140., -80.])
        self.unit[:9] = matrix.to_unit(self.values)
        self.xyz = matrix.matrix_from_values(self.values)

    def test_replay_uses_independent_units_and_checks_selected_matrix(self):
        stamp = fit.provenance(self.d, dict(mode="xyz"))
        self.assertEqual(stamp["format_version"], 6)
        self.assertFalse(stamp["linear_travel_penalty"])
        snapshot = dict(fit=dict(unit=self.unit.tolist()), provenance=stamp,
                        linear=dict(selected=dict(matrix=self.xyz.tolist(), nonlinear=self.unit[9:].tolist())))
        theta = fit.winner(self.d, "xyz", snapshot, stamp)
        np.testing.assert_allclose(theta[:9], self.values, atol=1.e-11)
        with self.assertRaisesRegex(ValueError, "changed"):
            fit.winner(self.d, "xyz", snapshot, fit.provenance(self.d, dict(mode="xyz"), slider=True))
        snapshot["linear"]["selected"]["matrix"][1][2] += .01
        with self.assertRaisesRegex(ValueError, "replay"):
            fit.winner(self.d, "xyz", snapshot, stamp)
        snapshot["fit"]["unit"][5] = 0.
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            fit.winner(self.d, "xyz", snapshot, stamp)

    def test_free_prediction_is_reference_independent(self):
        pixels = jnp.array([[.18, .18, .18], [.17, -.03, .81], [.2, .8, .03]])
        ap1 = linear.XYZ_D65_TO_AP1 @ self.xyz @ linear.AP1_TO_XYZ_D65
        point = np.r_[(ap1 - np.eye(3)).ravel(), self.unit[9:]]
        for mode in ("xyz", "aces"):
            theta = solver.physical(self.unit, self.d.mask(mode), self.d)
            expected = model.predict(theta, pixels, mode=mode, design=self.d)
            for design in (self.d, model.pivot_study_design(pivot=.36)):
                backend = solver.Backend(design)
                encoded = backend.decode(point, design.mask(mode), design)
                got = backend.predict(encoded, pixels, mode=mode, design=design)
                np.testing.assert_allclose(got, expected, atol=1.e-9, rtol=1.e-10)
            constrained = solver.Backend(self.d, matrix.PRODUCT)
            native = constrained.decode(self.unit, self.d.mask(mode), self.d)
            np.testing.assert_allclose(native, encoded, atol=1.e-10)

    def test_reserve_ignores_all_matrix_coordinates(self):
        cost = solver.reserve(self.d, .5)
        initial = cost.penalty(self.unit)
        self.unit[:9] = np.linspace(-20., 30., 9)
        final = cost.penalty(self.unit)
        self.assertEqual(initial[0], final[0])
        np.testing.assert_array_equal(initial[1], final[1])
        np.testing.assert_array_equal(final[1][:9], 0.)
        self.unit[9] = 0.
        self.assertGreater(cost.penalty(self.unit)[0], initial[0])

    def test_failed_decomposition_is_a_seed_only(self):
        z = self.unit.copy()
        z[:9] = np.zeros(9)
        native = dict(point=self.unit.tolist(), start=0, objective=2., loss=2., lane="free")
        free = dict(native, point=z.tolist())
        outside = z.copy()
        outside[:9] = (np.eye(3) * 127.).ravel()
        impossible = dict(free, point=outside.tolist(), loss=1., objective=1.)
        refit = dict(native, objective=3., loss=3., lane="refit")
        with patch.object(solver.Search, "run", side_effect=[
            ([free, free], [native], []), ([impossible], [native], []), ([refit], [], []),
        ]) as run:
            result = fit.solve(self.d, "xyz", None, 1, 25)
        self.assertEqual(run.call_count, 3)
        self.assertEqual(result["linear"]["fallback"]["violations"], ["exposure"])
        self.assertEqual(result["fit"]["unit"], self.unit.tolist())
        with self.assertRaisesRegex(ValueError, "No safe"):
            solver.unit_for(result["linear"]["free"])
        self.assertEqual(solver.unit_for(result["linear"]["free"], warm=True)[0], 1.)
        with patch.object(solver.Search, "run", side_effect=[
            ([free, free], [native], []), ([free], [native], []),
        ]) as run:
            result = fit.solve(self.d, "xyz", None, 1, 25)
        self.assertIsNone(result["linear"]["fallback"])
        self.assertEqual(run.call_count, 2)
