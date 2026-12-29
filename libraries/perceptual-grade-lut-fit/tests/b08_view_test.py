"""B08 plot samples must follow the model's moving landmarks and analytical curvature."""
from dataclasses import replace
from unittest import TestCase

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, b05_replay, b06_view, b07_view, b08_model as model, b08_view, control_appearance as app,
)


class GuideTests(TestCase):
    def test_crossover_edits_match_pixels_and_lay_out_both_bends(self):
        d = model.Design(odds=(True, False), crossover=True, saturation=(.12, .35, .54, .79, .94))
        scene = np.geomspace(.01, 5., 45)[:, None] * np.array([.8, .15, .4])
        z = d.origin.copy()
        z[list(d.regional_indices)] = [.05, .85, .6]
        result = b06_view._sweeps(d, dict(unit=z), scene, model=model, series=b07_view._tone_series,
                                  jpeg=np.asarray, controls=d.regional_indices, guide_series=b08_view._guides)
        for state, start in result["starts"].items():
            base = result["frames"][start["before"]]
            edits = start["edits"]["tonal_crossover"]
            first, last = (result["frames"][edits[i]["frame"]] for i in (0, -1))
            delta = np.subtract(last["levels"], first["levels"])
            np.testing.assert_array_equal(delta[[0, 4]], 0.)
            self.assertTrue((delta[1:4] > 0.).all())
            if state == "reset":
                np.testing.assert_allclose(first["image"], last["image"], atol=1.e-12)
            else:
                self.assertGreater(np.max(abs(first["image"] - last["image"])), .01)
            for frame in (first, last):
                self.assertNotIn("tone", frame)
                self.assertNotIn("compression", frame)
                self.assertNotEqual(frame["levels"], base["levels"])

    def test_sampled_curvature_matches_replay(self):
        for odds in ((True, False), (False, True)):
            d = model.Design(odds=odds, crossover=True, saturation=(.12, .35, .54, .79, .94))
            knots = alt_order_knots.knots(d.locations)

            @jax.jit
            def sample(z):
                theta = model.decode(z, d.mask("aces"), d)
                color = model.prepare(theta, knots, d)[1]
                return b08_view._guides(d, theta, knots, color)

            neutral = jax.device_get(sample(d.origin))
            np.testing.assert_allclose(neutral["curvature"][1:], 0., atol=1.e-10)
            for end in (0., 1.):
                z = d.origin.copy()
                z[list(d.regional_indices)] = [.04, .98, end]
                z[[app.CONTRAST, app.PIVOT]] = [.29, .61]
                frame = jax.device_get(sample(z))
                levels = frame["levels"]
                self.assertAlmostEqual(levels[2], d.saturation[2] + .15 * (2. * end - 1.))
                v, guides = frame["guides"][0], frame["guides"][1:]
                np.testing.assert_array_equal(v, frame["curvature"][0])
                self.assertTrue((np.diff(v) >= 0.).all())
                indexes = np.searchsorted(v, levels)
                np.testing.assert_allclose(v[indexes], levels, atol=1.e-12)
                np.testing.assert_allclose(frame["curvature"][1:, indexes], 0., atol=1.e-10)
                effective = replace(d, saturation=tuple(levels))
                profile = b05_replay._peaks(effective, guides[:, indexes[::2]])
                for i, half in enumerate(profile["halves"]):
                    peak = frame["curvature"][1:, indexes[i]:indexes[i + 1]].max()
                    np.testing.assert_allclose(peak, half["max_curvature"], rtol=.002)

    def test_near_miss_is_inspectable_without_declaring_a_winner(self):
        missing = dict(ergonomic=None, simpler=None, best=None)
        picks, order = b08_view._ordered(dict(reference="ref", ranking=["ref", "a", "b"], picks=missing))
        self.assertEqual(picks, dict(reference="ref"))
        self.assertEqual(order, ["a", "b", "ref"])
