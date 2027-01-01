"""Regression tests for the PG 0.1.3 Warp coefficient audit."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    jmh_density_calibrate as calibration, pg013_density as audit, pg013_density_report as report,
    pg013_reference as model,
)


class WarpCoefficientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads(Path(os.environ["AUDIT"]).read_text())

    def test_isolated_edits_match_rounded_grade(self):
        # Test the shortcut on native AP1 including signed cones and black.
        scene = np.array([[0., 0., 0.], [.15, .15, .15], [1., 0., 0.], [-.1, .02, .45],
                          [-.01, -.2, -.3], [.007, -.008, .13], [.6, 2., .004], [21., .25, 33.]])
        mass = np.arange(1., len(scene)+1)
        probes = calibration.PROBES + audit.EXTRA
        (q, moved, target, weights), norm = calibration.data_for(scene, mass, probes)

        def hk(rgb):
            cam = calibration.chart.reference_enter(np.asarray(rgb))
            return np.sqrt(cam[..., 0]**2 + 66. * np.hypot(cam[..., 1], cam[..., 2]))

        before = hk(scene)
        np.testing.assert_allclose(audit.brightness(scene), before, atol=1.e-9)
        old = audit.warp.original
        for key, value in probes:
            reference = audit.warp.reference(scene, old.parameters({key: value}))
            np.testing.assert_allclose(hk(reference), before, atol=1.e-9)
        for a in (0., 50., 55., self.results["fitted"], 66.):
            predicted = audit.render(q, moved, a)
            if a == 50.:
                for i, (key, value) in enumerate(probes):
                    np.testing.assert_allclose(predicted[i], model.evaluate_ap1(scene, {key: value}),
                                               rtol=2.e-10, atol=1.e-10)
            expected = calibration.errors(np.array([a, 0.]), q, moved, target, weights)
            actual, _, total, energy, strata = audit.measure(
                a, q, moved, target, weights, np.ones((1, len(scene))), norm)
            np.testing.assert_allclose(actual, expected / norm, rtol=1.e-9, atol=1.e-11)
            np.testing.assert_allclose(total, actual.mean(), rtol=1.e-10)
            np.testing.assert_allclose(energy, (hk(predicted) - before)**2 @ weights, rtol=1.e-9, atol=1.e-10)
            np.testing.assert_allclose(strata, energy.mean(), rtol=1.e-10)

    def test_probe_coverage_and_weighting(self):
        data = self.results
        self.assertEqual(len(data["photos"]), 18)
        self.assertEqual(len(set(data["photos"])), 18)
        self.assertEqual({data["counts"][name] for name in data["photos"]}, {128 * 128})
        self.assertEqual(data["probes"], list(map(list, calibration.PROBES)))
        self.assertEqual(data["extra"]["probes"], list(map(list, audit.EXTRA)))
        self.assertEqual(len(set(calibration.PROBES + audit.EXTRA)), 96)
        for replay in (data, data["extra"]):
            masks = report.edit_masks(replay["probes"])
            for a, b in (("radial", "midpoint"), ("increase", "decrease"), ("small", "large")):
                self.assertEqual(masks[a].sum(), 24)
                np.testing.assert_array_equal(~masks[a], masks[b])
            self.assertEqual(masks["red_increase"].sum(), 2)
        scores, grid = np.array(data["photo_scores"]), np.array(data["grid"])
        np.testing.assert_allclose(scores.mean(0), data["datasets"]["reserve"]["mix"]["curve"])
        for i, name in enumerate(data["photos"]):
            reduced = np.delete(scores, i, axis=0)
            self.assertEqual(data["paired"]["leave_one_out"][i], grid[reduced.mean(0).argmin()])
        self.assertAlmostEqual(sum(v["share_of_total"] for v in data["influence"].values()), 1.)

    def test_calibration_and_display_replays(self):
        data = self.results
        self.assertAlmostEqual(data["fitted"], 55.36296809, places=4)
        self.assertTrue(set(range(35, 76)) <= set(data["grid"]))
        train = data["datasets"]["train"]["mix"]
        self.assertLess(train["rounding_percent"], .01)
        self.assertAlmostEqual(train["at_fit"], .845988, places=5)
        self.assertAlmostEqual(data["datasets"]["holdout"]["mix"]["at_fit"], .361399, places=5)
        for replay in (data, data["extra"]):
            for name in ("ACES", "OpenDRT"):
                view = replay["display"][name]
                grid = replay["display"]["grid"]
                for field in ("maximum_vs55", "rms_vs55", "fraction_above_025"):
                    self.assertEqual(view[field][grid.index(55.)], 0.)
                    self.assertTrue(np.isfinite(view[field]).all())
                self.assertGreater(view["maximum_vs55"][grid.index(0.)], 0.)
                self.assertLess(view["mix"]["vs_zero_percent"], 0.)
                self.assertLess(view["maximum_vs55"][grid.index(data["fitted"])],
                                view["maximum_vs55"][grid.index(45.)])
                for group in ("small", "large", "red_increase", "mix"):
                    row = view[group]
                    for key, value in row["alternatives_vs55_percent"].items():
                        ratio = row["curve"][grid.index(float(key))] / row["at55"]
                        self.assertAlmostEqual(value, 100. * (ratio - 1.))
                np.testing.assert_allclose(view["mix"]["curve"],
                                           np.mean([view[k]["curve"] for k in ("small", "large")], axis=0))
        for split in ("holdout", "validation"):
            self.assertIn(55., data["datasets"][split]["mix"]["near"])
