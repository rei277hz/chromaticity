"""Check the actual chart domain, per-stage signed stress sweeps and interpolation plots."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import full, warp_checks as checks, warp_model as model


_SCENE = np.array([[0., 0., 0.], [.03, -.2, .5], [.3, .3, .3], [-.4, -.3, -.5], [4., 3., 1.]])


class WarpChecksTest(unittest.TestCase):
    def test_warp_curves(self):
        design = model.Design("f9", len(model.kernels.CHOICES) - 1)
        theta = design.reset.copy()
        controls = theta[full.WARP][:-1].reshape(6, 5)
        controls[:, 0] = [-.5, .1, -.35, .46, .25, -.22]
        controls[:, 1] = [-45., 12., 70., 23., -13., 150.]
        controls[:, 2] = [130., 127., 110., 98., 138., 120.]
        controls[:, 3] = [.3, -.2, -.3, .6, .1, .9]
        curves = checks.curves(design, theta)
        for x, y in curves.values():
            np.testing.assert_allclose(x, np.arange(361))
            np.testing.assert_allclose(y[0], y[-1], atol=1.e-8)
        series = {k: np.asarray(v[1]) for k, v in curves.items()}
        np.testing.assert_allclose(series["Exposure (EV)"][30::60], 2. * controls[:, 0])
        np.testing.assert_allclose(series["Hue shift (°)"][30::60], controls[:, 2])
        self.assertGreater(series["Hue rate"].min(), 0.)
        g = 1. + .01 * controls[:, 1]
        np.testing.assert_allclose(series["Radial gain"][30::60], g)
        np.testing.assert_allclose(series["Radial gain"][60::60], np.sqrt(g * np.roll(g, -1)) * 2.**controls[:, 3])
        json.dumps(curves, allow_nan=False)

    def test_open_and_display(self):
        for family, mode in (("split", "xyz"), ("f9", "aces")):
            design = model.Design(family)
            theta = design.reset.copy()
            theta[full.WARP][2:-1:5] = [10., 15., 12., -6., -4., 8.]
            screens = checks.screen(design, theta, _SCENE, mode, np.array([1., 0., 0., 0., 0.]))
            self.assertEqual("output" in screens, mode == "aces")
            self.assertEqual("lower_toning" in screens, family == "split")
            self.assertEqual("hue_density" in screens, family == "f9")
            self.assertTrue(all(v["passed"] for v in screens.values()), screens)
            for name, record in screens.items():
                self.assertEqual(record["chart"], len(_SCENE))
                self.assertEqual(record["failures"], 0)
                self.assertLessEqual(record["p99_9_error"], record["tolerance"])
                if name != "open_roundtrip":
                    self.assertGreater(record["synthetic"], 0)
            json.dumps(screens, allow_nan=False)

    def test_separate_full_inverse_and_zero_mass_samples(self):
        design = model.Design("f9")
        forward, backward, stage = checks._programs(design)

        def damaged(theta, result):
            # Perturb the result before inverse replay. No stage receives this perturbation.
            return backward(theta, result.at[2, 0].add(.01))

        with patch.object(checks, "_programs", return_value=(forward, damaged, stage)):
            screens = checks.screen(design, design.reset, _SCENE, "xyz", [1., 0., 0., 0., 0.])
        failure = screens.pop("open_roundtrip")
        self.assertFalse(failure["passed"])
        self.assertEqual(failure["failing_rows"], [2])
        self.assertEqual(failure["worst_input"], _SCENE[2].tolist())
        self.assertTrue(all(v["passed"] for v in screens.values()))
        json.dumps(failure, allow_nan=False)

    def test_blocks_and_failure_accounting(self):
        rows = np.tile(_SCENE, (checks._BLOCK // len(_SCENE) + 1, 1))
        lengths = []

        def record(block):
            lengths.append(len(block))
            return block, block[:, 0]

        copied, first = checks._blocks(record, rows)
        self.assertEqual(lengths, [checks._BLOCK] * 2)
        np.testing.assert_array_equal(copied, rows)
        np.testing.assert_array_equal(first, rows[:, 0])
        failed = checks._summary(_SCENE, 3, np.array([0., 2.e-8, 1.e-8, np.nan, 0.]))
        self.assertEqual(failed["chart_failures"], 1)
        self.assertEqual(failed["failing_rows"], [1])
        self.assertEqual(failed["failing_probes"], [0])
        self.assertEqual(failed["worst_source"], "probe")
        self.assertEqual(failed["worst_index"], 0)
        self.assertIsNone(failed["max_error"])
        json.dumps(failed, allow_nan=False)
