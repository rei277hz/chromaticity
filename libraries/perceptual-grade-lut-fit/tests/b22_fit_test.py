"""T17 split, normalization and frozen replay contracts."""
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b22_fit as fit, b22_model as model, b24_model, chart_fit, pg01_model, xyz


class FitTests(unittest.TestCase):
    def test_standard_modes_and_provenance(self):
        d = pg01_model.design()
        self.assertIs(fit.evaluator(d), pg01_model)
        for mode, view in (("xyz", None), ("aces", "opendrt-1.1.0-standard")):
            first, second = fit.pilot_starts(d, mode)
            np.testing.assert_array_equal(first, d.origin)
            stamp = fit.provenance(d, dict(weights_sha256="current", mode=mode), slider=True)
            self.assertEqual(stamp["code"], "PG 0.1")
            self.assertEqual(stamp["view"], view)
            snapshot = dict(fit=dict(unit=second.tolist()), provenance=stamp)
            theta = fit.winner(d, mode, snapshot, stamp)
            self.assertAlmostEqual(float(theta[0]), .25)
            self.assertAlmostEqual(float(theta[pg01_model.STRENGTH]), .55 if view else 0.)
            self.assertEqual(len(pg01_model.controls(d, theta, mode)["grade"]), 61)
            with self.assertRaisesRegex(ValueError, "changed"):
                fit.winner(d, mode, snapshot, dict(stamp, view="different"))

    def test_output_model_and_snapshot_must_agree(self):
        info = dict(weights_sha256="current")
        c2, current = b24_model.design(), model.design()
        self.assertIs(fit.evaluator(current), model)
        self.assertEqual(fit.provenance(current, info)["density_range"], [-.613, 1.])
        stamp = fit.provenance(c2, info)
        self.assertEqual(stamp["code"], b24_model.CODE)
        self.assertEqual(stamp["density_range"], [-.626, 1.])
        self.assertIs(fit.evaluator(c2), b24_model)
        snapshot = dict(fit=dict(unit=c2.origin.tolist()), provenance=stamp)
        np.testing.assert_allclose(fit.winner(c2, "aces", snapshot, stamp), c2.reset, atol=1.e-10)
        with self.assertRaisesRegex(ValueError, "changed"):
            fit.winner(current, "aces", snapshot, stamp)
        with self.assertRaisesRegex(ValueError, "changed"):
            fit.winner(c2, "aces", snapshot, fit.provenance(current, info))

    def test_grade_mask_and_independent_halves(self):
        pixels = np.full((6, 3), .25)
        source = xyz.Chart(pixels, np.zeros(6, dtype=np.uint8), np.arange(6) >= 3, ("all",), 256, "test")
        targets = pixels.copy()
        targets[[1, 3]] = [-1., .8, .5]
        photo = np.array([1., 2., 3., 4., 5., 6.])
        mass = fit.weights(source, targets, "aces", photo, "photo")
        np.testing.assert_allclose(mass, [.25, 0., .75, 0., 5. / 11., 6. / 11.])
        uniform = fit.weights(source, targets, "aces", photo, "uniform")
        np.testing.assert_allclose(uniform, [.5, 0., .5, 0., .5, .5])
        unmasked = fit.weights(source, targets, "xyz", photo, "photo")
        np.testing.assert_allclose(unmasked, photo / np.repeat([6., 15.], 3))
        _, _, training = chart_fit.training_inputs(source, targets, mass, "aces")
        np.testing.assert_allclose(training, [.25, .75])
        with self.assertRaisesRegex(ValueError, "positive photo mass"):
            fit.weights(source, -pixels, "aces", photo, "photo")

    def test_current_pilot_normalizes_grade_travel(self):
        d = model.design()
        rows = object()
        for mode in ("aces", "xyz"):
            first, second = fit.pilot_starts(d, mode)
            np.testing.assert_array_equal(first, d.origin)
            theta = model.decode(second, d.mask(mode), d)
            self.assertAlmostEqual(float(theta[0]), .25)
            self.assertEqual(float(theta[model.STRENGTH]), .55 if mode == "aces" else 0.)
            pilot = dict(loss=1.23, starts=[dict(best_unit=unit.tolist()) for unit in (second, first)])
            with patch.object(fit.b10_fit, "solve", side_effect=[{mode: pilot}, {mode: {}}]) as solver:
                fit.solve(d, mode, rows, 1, 2)
            a, b = solver.call_args_list
            self.assertEqual(a.args[4:6], ((2, 12), 0.))
            self.assertEqual(b.args[4:6], ((2, 2), .008))
            self.assertEqual(b.args[2], {mode: (rows, 1.23)})
            starts = b.args[6](mode, None)
            np.testing.assert_array_equal(starts[0][2], second)

    def test_frozen_winner_requires_matching_model_and_data(self):
        d = model.design()
        stamp = fit.provenance(d, dict(weights_sha256="current"))
        self.assertEqual(stamp["code"], "B22-T17-half-power-shared-ray")
        data = dict(fit=dict(unit=d.origin.tolist()), provenance=stamp)
        actual = fit.winner(d, "aces", data, stamp)
        np.testing.assert_allclose(actual, d.reset, atol=1.e-10)
        for wrong in (dict(stamp, code="B22-T17-pivot-shared-ray"), fit.provenance(d, dict(weights_sha256="legacy"))):
            with self.assertRaisesRegex(ValueError, "changed"):
                fit.winner(d, "aces", data, wrong)
        data["fit"]["unit"][0] = -1.
        with self.assertRaisesRegex(ValueError, "controls"):
            fit.winner(d, "aces", data, stamp)
