"""Study design checks without private files."""
from functools import partial
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    f9_place, linear, ok_model, ok_place as layout, ok_train as train, pg01_matrix,
)


class PlacementTests(unittest.TestCase):
    def test_layout_round_trip_and_jacobian(self):
        for space in (*train.SPACES, "jmh"):
            d = ok_model.design(space)
            for index in range(4):
                trial = layout.seed(d, index, 0)
                domain = layout.Domain(trial)
                self.assertTrue(domain.valid(trial.layout))
                unit = domain.unit()
                values, jac = domain.unpack(unit)
                np.testing.assert_allclose(values, trial.layout, atol=1.e-10)
                self.assertEqual(np.linalg.matrix_rank(jac), 14)
                columns = [(domain.unpack(unit + delta)[0] - domain.unpack(unit - delta)[0]) / 2.e-6
                           for delta in np.eye(14) * 1.e-6]
                np.testing.assert_allclose(jac, np.asarray(columns).T, rtol=2.e-6, atol=1.e-7)
                self.assertEqual(layout.Layout(0).boundaries(trial), [])
                for edge in [np.zeros(14), np.ones(14)]:
                    v = domain.unpack(edge)[0]
                    self.assertTrue(domain.valid(v))
                    self.assertTrue(layout.Layout(0).boundaries(ok_model.design(space, v)))

    def test_equal_metric_residual_and_placement(self):
        scene = np.array([[0., 0., 0.], [.25, .03, -.002], [.4, .21, .42], [1., 2., 3.]])
        xyz = scene @ linear.AP1_TO_XYZ_D65.T
        target = xyz * .95
        mass = np.arange(1., 5.)
        mse = train.normalization(xyz, target, mass)
        goal = train.normalized(train.features(target), mse)
        residual = train.normalized(train.features(xyz), mse) - goal
        self.assertAlmostEqual(float(np.average(np.sum(residual**2, axis=1), weights=mass)), 1.)
        with self.assertRaises(ValueError):
            train.normalization(xyz, xyz, mass)
        d = ok_model.design("oklch-plus")
        unit = d.origin.copy()
        unit[:9] = pg01_matrix.to_unit(linear.DEFAULTS)
        samples = np.column_stack((scene, np.broadcast_to(mse, scene.shape)))
        rows = [("xyz", unit, (samples, np.asarray(goal), mass), 1.)]
        changed, result = f9_place.joint(
            rows, d, 2, program=d, layout_module=layout.Layout(0), widths=(6, 9),
            penalties=[layout.travel(d, .001)],
            loss_fn=partial(f9_place._loss, coordinates=layout.coordinates),
            curvature_fn=partial(f9_place._curvature, coordinates=layout.coordinates))
        self.assertTrue(layout.Domain(changed).valid(changed.layout))
        self.assertLess(result["ratio"], 1.)
        with self.assertRaises(ValueError):
            layout.collect(d.space, [])

    def test_incompatible_records_and_boundary_winner(self):
        trials = [dict(format=train.FORMAT, space="cam", seed=i, inputs=["a"],
                       trials=[dict(ratio=1. + i, artificial=[])]) for i in range(4)]
        self.assertEqual(layout.collect("cam", trials)["seed"], 0)
        with self.assertRaises(ValueError):
            layout.collect("oklch", trials)
        trials[0]["trials"][0]["artificial"] = ["Black endpoint maximum"]
        with self.assertRaises(ValueError):
            layout.collect("cam", trials)

    def test_refit_budget_and_metric_identity(self):
        for space in train.REFIT_SPACES:
            d = ok_model.design(space)
            stamp = train.stamp(d, dict(mode="aces"), (1., 2., 3.), True, train.REFITS)
            self.assertEqual(stamp["budgets"], [250])
            self.assertEqual(stamp["metrics"], ["cam", "oklch", "oklch-plus"])
            if space == "jmh":
                self.assertEqual(stamp["calibration"]["chroma_scale"], 1.)
        self.assertEqual(train.budgets(train.FORMAT, "oklch-plus"), (25, 100))
        with self.assertRaises(ValueError):
            train.budgets(train.FORMAT, "jmh")
        with self.assertRaises(ValueError):
            train.budgets(train.REFITS, "oklch-plus")
        trials = [dict(format=train.REFITS, space="jmh", seed=i, inputs=["a"],
                       trials=[dict(ratio=1. + i, artificial=[])]) for i in range(4)]
        self.assertEqual(layout.collect("jmh", trials, train.REFITS)["seed"], 0)
        trials[0]["format"] = train.FORMAT
        with self.assertRaises(ValueError):
            layout.collect("jmh", trials, train.REFITS)
