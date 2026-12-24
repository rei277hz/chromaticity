"""Continuous order placement with shared landmarks and independent grade settings."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, alt_interleave as model, alt_order_knots, alt_order_place as placement,
    control_appearance as appearance, control_landmarks as anchors, full,
)


def predict(design, mode, unit, scene):
    theta = model.decode(unit, design.mask(mode), design)
    return np.asarray(model.render(theta, scene, mode=mode, design=design)[1])


class OrderPlacementTest(unittest.TestCase):
    def test_domains_and_derivatives(self):
        for code in ("WTBNA", "eXTBcNSce", "eHTdBcnscdnse"):
            design = model.Design(code)
            u = placement._seed(code)
            self.assertEqual(len(u), 11 + len(design.splits))
            self.assertTrue(np.all((u >= 0.) & (u <= 1.)))
            initial = (*placement._LOCATIONS, *([.5] * len(design.splits)))
            np.testing.assert_allclose(placement._locations(u), initial, atol=1.e-12)
            u[11:] = np.linspace(.1, .8, len(design.splits))
            locations = placement._locations(u)
            self.assertEqual(locations[11:], u[11:].tolist())
            arrays = placement._make_knots(u, placement._LAYOUT)
            for actual, expected in zip(arrays, alt_order_knots.knots(locations), strict=True):
                np.testing.assert_array_equal(actual, expected)
            jac = np.concatenate(placement._knots_jac(u, placement._LAYOUT))
            self.assertEqual(np.linalg.matrix_rank(jac), len(u))
            for i, delta in enumerate(np.eye(len(u)) * 1.e-5):
                above = np.concatenate(placement._make_knots(u + delta, placement._LAYOUT))
                below = np.concatenate(placement._make_knots(u - delta, placement._LAYOUT))
                np.testing.assert_allclose(jac[:, i], (above - below) / 2.e-5, atol=1.e-7)
            for side, bounds in ((0., [1., 35., anchors.neutral(500.), 105., .25, .25]),
                                 (1., [100., 80., anchors.neutral(2500.), 300., .75, .75])):
                u[5:] = side
                positions = placement._locations(u)
                np.testing.assert_allclose(positions[5:11], bounds)
                model.Design(code, tuple(positions))

    def test_joint_refit(self):
        code = "eXTBcNSce"
        before = model.Design(code)
        positions = placement._seed(code)
        positions[:5] = np.clip(positions[:5] + [.025, -.03, .1, .01, .02], 0., 1.)
        positions[5:] = [.32, .77, .65, .55, .63, .3, .1, .84]
        target_design = model.Design(code, tuple(placement._locations(positions)))
        scene = np.geomspace(.0005, 2., 31)[:, None] * np.array([1., .32, .13])
        rows = []
        for i, mode in enumerate(("xyz", "aces")):
            unit = before.origin.copy()
            unit[alt_black.LEVEL] = .045 + .02 * i
            unit[full.WARP.start:full.WARP.stop - 1:5] = np.linspace(.2, .8, 6)
            unit[appearance.STRENGTH:appearance.SLOPE + 1] = [.19, .15, .73]
            unit[appearance.FIXED.landmarks.colors] = np.linspace(.47, .53, 10).reshape(5, 2)
            target = predict(target_design, mode, unit, scene)
            errors = np.sum((predict(before, mode, unit, scene) - target)**2, axis=1)
            for mass in (np.ones(len(scene)), np.geomspace(.2, 500., len(scene))):
                rows.append((mode, unit, (scene, target, mass), np.average(errors, weights=mass)))

        report = placement.place(code, rows, steps=4)
        json.dumps(report, allow_nan=False)
        self.assertIsNone(report["fallback"])
        self.assertLess(report["ratio"], 1.)
        self.assertAlmostEqual(report["ratio"], np.mean(report["ratios"]))
        self.assertTrue(0 < report["iterations"] <= 4)
        after = model.Design(code, tuple(report["locations"]))
        self.assertFalse(np.allclose(report["locations"], placement._locations(placement._seed(code))))
        for row, fitted, ratio in zip(rows, report["units"], report["ratios"], strict=True):
            mode, initial, (pixels, target, mass), loss = row
            z = np.asarray(fitted)
            np.testing.assert_array_equal(z[:9], initial[:9])
            np.testing.assert_array_equal(z[full.WARP], initial[full.WARP])
            np.testing.assert_array_equal(z[~before.mask(mode)], initial[~before.mask(mode)])
            replay = predict(after, mode, z, pixels)
            expected = np.average(np.sum((replay - target)**2, axis=1), weights=mass) / loss
            self.assertAlmostEqual(ratio, expected, places=7)
        with self.assertRaisesRegex(ValueError, "Unmatched training"):
            placement.place(code, [(*rows[0][:3], 2. * rows[0][-1])], steps=2)

    def test_retain_seed_on_failed_solver(self):
        code = "WTBNA"
        unit = model.Design(code).origin
        data = np.ones((1, 3)), np.zeros((1, 3)), np.ones(1)
        with self.assertRaises(ValueError):
            placement.place(code, [])
        with self.assertRaises(ValueError):
            placement.place(code, [("xyz", unit, data, 0.)])
        with patch.object(placement, "_gradient", return_value=(1., None)), patch.object(
                placement, "_diagonal", return_value=(np.ones_like(unit), np.full(11, np.nan))):
            report = placement.place(code, [("xyz", unit, data, 1.)])
        self.assertIsNotNone(report["fallback"])
        self.assertEqual(report["ratio"], 1.)
        self.assertEqual(report["ratios"], [1.])
        self.assertEqual(report["locations"], list(placement._LOCATIONS))
        self.assertEqual(report["units"], [unit.tolist()])
