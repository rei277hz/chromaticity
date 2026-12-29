"""Training objective, transport and feasibility invariants for B09."""
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_highlights, b03_feasibility, b03_search, b06_search, b09_fit, b09_model, b09_screen, b09_starts,
    control_appearance as app, f9_model,
)


class FitTests(TestCase):
    def test_a02_uses_same_moderation_on_its_own_four_draws(self):
        design = a02_highlights.A02_1000
        for mode in ("xyz", "aces"):
            original = b03_search.starts_for([design], mode, starts=4)
            draws = b09_starts.starts_for([design], mode, starts=4)
            self.assertEqual([i for _, i, _ in draws], [0, 1, 2, 3])
            for _, i, unit in draws:
                expected = original[i][-1]
                if i >= 2:
                    expected = design.origin + (.25 if i == 2 else .5) * (expected - design.origin)
                np.testing.assert_array_equal(unit, expected)

    def test_expanded_draws_match_moderated_s3_and_share_local_draws(self):
        d = b09_model.Design(source_floor=.00125, expanded_ranges=b09_screen.RANGES)
        for mode in ("xyz", "aces"):
            original = b06_search.starts_for([d.prior], mode, starts=4)
            short = b09_starts.starts_for([d], mode, starts=2)
            for _, i, unit in b09_starts.starts_for([d], mode, starts=4):
                z = original[i][-1]
                if i < 2:
                    np.testing.assert_array_equal(unit, short[i][-1])
                else:
                    z = d.prior.origin + (.25 if i == 2 else .5) * (z - d.prior.origin)
                np.testing.assert_array_equal(unit, d.from_s3(z, mode, d.prior))
                self.assertTrue(d.certified(d.warp_values(unit)))

    def test_soft_travel_cost_matches_gradient_and_respects_neutral_reset(self):
        d = b09_model.Design()
        travel = b09_fit.Travel(d, "aces", .02)
        self.assertEqual(travel.penalty(d.origin)[0], 0.)
        unit = d.origin.copy()
        idx = d.regional_indices[0]
        for x in (.035, .5, .965):
            unit[idx] = x
            cost, gradient = travel.penalty(unit)
            self.assertAlmostEqual(cost, .02 * (.65**2 if x != .5 else 0.))
            delta = np.zeros_like(unit)
            delta[idx] = 1.e-6
            numerical = (travel.penalty(unit + delta)[0] - travel.penalty(unit - delta)[0]) / 2.e-6
            self.assertAlmostEqual(numerical, gradient[idx])
        self.assertEqual(b09_fit.Travel(d, "aces", 0.).penalty(unit)[0], 0.)

    def test_inactive_controls_do_not_charge_the_objective(self):
        d = b09_model.Design(simplified=("midpoint-hue",))
        z = d.origin.copy()
        z[app.STRENGTH] = 0.
        z[app.KNEE] = z[app.SLOPE] = z[f9_model._PROTECTION] = 1.
        z[f9_model._LIMIT] = 0.
        z[b09_model._THRESHOLDS] = 1.
        z[f9_model._ANCHORS[:, 4]] = 0.
        travel = b09_fit.Travel(d, "aces", 1.)
        self.assertEqual(travel.penalty(z)[0], 0.)
        z[app.STRENGTH] = .5
        self.assertGreater(travel.penalty(z)[0], 0.)

    def test_limit_has_no_penalty_at_hard_clip_including_shared_threshold(self):
        for simple in ((), ("shared-threshold",)):
            d = b09_model.Design(simplified=simple)
            travel = b09_fit.Travel(d, "aces", 1.)
            z = d.origin.copy()
            z[f9_model._LIMIT] = 1.
            z[b09_model._THRESHOLDS] = (1., .3, .7) if simple else 1.
            self.assertEqual(travel.penalty(z)[1][f9_model._LIMIT], 0.)
            z[b09_model._THRESHOLDS.start] = .4
            self.assertGreater(travel.penalty(z)[1][f9_model._LIMIT], 0.)

    def test_objective_selects_only_feasible_starts_and_preserves_pixel_loss(self):
        d = b09_model.Design()
        travel = b09_fit.Travel(d, "aces", .2)
        records = []
        for i, loss in enumerate((1., 1.1)):
            z = d.origin.copy()
            z[d.regional_indices[0]] = .5 * i
            records.append(dict(jax_loss=loss + travel.penalty(z)[0], initial_unit=z.tolist(), best_unit=z.tolist(),
                                start=i, termination="done", iterations=1))
        fit = b09_fit.summarize(records, 2., d, travel, .02, 10.)
        self.assertEqual(fit["start"], 1)
        self.assertAlmostEqual(fit["starts"][0]["loss"], 1.)
        fit["reset_feasibility"] = {"passed": True}
        for s in fit["starts"]:
            s["feasibility"] = {"passed": True}
        self.assertEqual(b03_feasibility.choose(fit, [0, 1]), 1)
        fit["starts"][1]["feasibility"]["passed"] = False
        self.assertEqual(b03_feasibility.choose(fit, [0, 1]), 0)
        self.assertIsNone(b03_feasibility.choose(fit, [1]))
