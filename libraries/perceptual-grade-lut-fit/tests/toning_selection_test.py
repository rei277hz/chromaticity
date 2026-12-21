"""Training-only location search, screening and matched study rounds."""
from dataclasses import replace
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import control_toning as model, control_toning_select as select


class SelectionTest(unittest.TestCase):
    def test_tint_at_knots(self):
        points = np.column_stack((model.GRID, np.zeros((9, 2))))
        theta = model.NEUTRAL.copy()
        theta[model.COLOR] = np.arange(16).reshape(8, 2)
        for family in ("linear", "cubic"):
            design = model.Design(levels=model.DENSE, family=family)
            for reactive in (False, True):
                actual = model.tint(points, theta, replace(design, responsive=reactive))
                np.testing.assert_allclose(actual[1:, 1:], theta[model.COLOR], atol=1.e-12)
                np.testing.assert_array_equal(actual[:, 0], model.GRID)
                np.testing.assert_array_equal(actual[0], 0.)
        basis = model.tint_weights(np.array([0., 25., 50., 100., 200.]), model.Design(family="broad"))
        np.testing.assert_allclose(basis[[1, 2, 3, 4], [0, 1, 2, 3]], 1.)
        np.testing.assert_array_equal(basis[[0, 3], 1], 0.)

    def test_tint_and_brightness(self):
        theta = model.NEUTRAL.copy()
        theta[model.COLOR[:4]] = [[-3., 3.], [-10., -2.], [-4., 5.], [20., 30.]]
        rows = np.array([[0., 0., 0.], [33., 0., 0.], [33., -3., 20.], [-33., -3., 20.], [0., 3., 10.]])
        for design in (model.BASELINE, model.Design(family="broad"), model.Design(family="cubic")):
            for select_m in (False, True):
                for keep in (False, True):
                    d = replace(design, select_m=select_m, preserve_m=keep)
                    direct = model.tint(rows, theta, d)
                    varied = model.tint(rows, theta, replace(d, responsive=True))
                    np.testing.assert_allclose(direct[:2], varied[:2])
                    self.assertGreater(np.linalg.norm(direct[2] - varied[2]), .001)
                    for result in (direct, varied):
                        if keep:
                            np.testing.assert_allclose(model.brightness(result), model.brightness(rows))
                        else:
                            np.testing.assert_array_equal(result[:, 0], rows[:, 0])
                        np.testing.assert_allclose(result[2, 1:], result[3, 1:])
                        self.assertAlmostEqual(result[2, 0], -result[3, 0])
        # A constant tint selected by J_A has a triangular Jacobian.
        self.assertTrue(select.screen(theta, model.BASELINE)["passed"])
        # Along J_A=0 a large M-dependent shift can reverse orientation.
        theta[model.COLOR[0]] = [-100., 0.]
        self.assertFalse(select.screen(theta, model.Design(select_m=True))["passed"])

    def test_grid_selection(self):
        subset = (1, 4, 8)
        values = np.array([[1., -1.], [-3., 4.], [5., -6.]])
        rich = select._linear_basis(model.GRID[1:], subset) @ values
        choices = select.locations([(np.eye(8), rich)])
        self.assertEqual(choices["3"]["levels"], list(subset))
        self.assertLess(choices["3"]["mse_ab"], 1.e-18)
        self.assertEqual(choices["shared"]["levels"][2:], [6, 8])
        self.assertNotEqual(choices["shared"]["levels"], list(model.BASE_LEVELS))
        self.assertEqual(choices["4"]["examined"], 70)
        for fields in choices.values():
            np.testing.assert_allclose(model.tone._neutral_j(np.array(fields["nits"])) * 100., fields["j"])

    def test_rounds(self):
        proposals = model.INITIAL
        history = {}
        choices = {k: {"levels": v} for k, v in (
            ("3", [1, 2, 4]), ("4", [1, 2, 4, 7]), ("5", [2, 3, 4, 6, 8]), ("shared", [1, 5, 6, 8]))}
        for phase in (*select.PHASES[1:], None):
            for batch in proposals:
                for design in batch:
                    self.assertNotIn(design.key, history)
                    self.assertEqual(model.Design.read(design.fields()), design)
                    self.assertEqual(len(set(design.names())), model.SIZE)
                    for mode in ("xyz", "aces"):
                        z = design.start(mode, model.prior.initial_points(mode)[0])
                        theta = model.decode(z, design.mask(mode), design)
                        np.testing.assert_allclose(theta, design.reset, atol=1.e-11)
                    history[design.key] = dict(design=design.fields(), screened=True,
                                               mean_ratio=1. - .001 * len(history))
            if phase:
                selection = select.propose_batches(phase, 3, history, choices)
                proposals = select.batches_from(selection)
                self.assertGreater(sum(map(len, proposals)), 0)
                if phase == "responses":
                    self.assertEqual(sum(map(len, proposals)), 14)
        self.assertTrue(any("omit" in k for k in history))
        self.assertTrue(any("first" in k for k in history))
