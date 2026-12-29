"""B08 replay must sample, validate and report the same moved landmarks as the fitted pixels."""
import json
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import b08_model as model, b08_replay as replay, control_appearance as app


class ReplayTests(TestCase):
    def test_moving_grid_and_bow_checks_use_actual_crossover(self):
        d = model.Design(odds=(False, True), ending="peak", crossover=True, centered=True,
                         saturation=(.08, .28, .52, .76, 1.))
        reset = replay.profile_check(d, replay.curves(d, d.reset))
        self.assertTrue(reset["passed"], reset)
        self.assertEqual(reset["effective_levels"], list(d.saturation))
        self.assertEqual(reset["max_curvature"], 0.)
        for direction in (-1., 1.):
            theta = d.reset.copy()
            theta[app.CONTRAST], theta[app.PIVOT] = 2.31, -.47
            theta[list(d.regional_indices)] = [.9, -model.ODDS_LIMIT, direction]
            levels = np.asarray(d.effective_levels(theta))
            data = replay.curves(d, theta)
            check = replay.profile_check(d, data)
            self.assertTrue(check["passed"], check)
            self.assertLess(check["pixel_error"], 1.e-11)
            self.assertLess(check["max_curvature_jump"], 1.e-6)
            self.assertLess(check["max_wrong_bow"], 1.e-10)
            self.assertEqual(check["effective_levels"], levels.tolist())
            self.assertEqual(check["inflection_v"], levels[1:4].tolist())
            self.assertAlmostEqual(levels[2], .52 + direction * .15)
            self.assertAlmostEqual(levels[3], (1. + levels[2]) / 2.)
            json.dumps(check, allow_nan=False)
            # A change on only one guide must still invalidate this fit.
            middle = np.searchsorted(data["guides"]["v"], levels[2])
            data["guides"]["x"][0][middle] += .001
            self.assertFalse(replay.profile_check(d, data)["passed"])

    def test_actual_peak_curvatures_against_dense_independent_sampling(self):
        d = model.Design(odds=(True, False), ending="plateau", crossover=True,
                         saturation=(.08, .28, .52, .79, .94))
        theta = d.reset.copy()
        theta[list(d.regional_indices)] = [model.ODDS_LIMIT, -.9, -.7]
        data = replay.curves(d, theta)
        check = replay.profile_check(d, data)
        self.assertTrue(check["passed"], check)
        levels = check["effective_levels"]
        v, x = np.asarray(data["guides"]["v"]), np.asarray(data["guides"]["x"])
        u = np.array([.25, .5, .75])
        gain = .725 / .275
        bands = np.array([gain * u / (1. - u + gain * u), u, u - .9 * u * (1. - u)])
        np.testing.assert_allclose(x[:, np.searchsorted(v, levels[::2])].T, bands, atol=1.e-13, rtol=0.)
        t = np.linspace(0., 1., 100001)
        first, second = 2. * t**2 * (3. - 2. * t), 12. * t * (1. - t)
        for j, (a, b, c) in enumerate((levels[:3], levels[-3:])):
            rates = np.abs(bands[j + 1] - bands[j])[:, None] / (c - a)
            curve = rates * second / (1. + (rates * first)**2)**1.5
            row, col = np.unravel_index(curve.argmax(), curve.shape)
            for i, endpoint in enumerate((a, c)):
                half = check["halves"][2 * j + i]
                width = abs(b - endpoint)
                self.assertEqual(half["curvature_guide"], u[row])
                self.assertAlmostEqual(half["max_curvature"], curve.max() / width, places=7)
                self.assertAlmostEqual(half["curvature_v"], endpoint + (b - endpoint) * t[col], places=5)
                self.assertAlmostEqual(half["max_second_derivative"], rates.max() * 3. / width)
