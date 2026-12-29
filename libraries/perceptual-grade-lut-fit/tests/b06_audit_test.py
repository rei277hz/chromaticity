"""Verify B06 pressure counts and the physical meaning of independent edit diagnostics."""
from dataclasses import replace
import json
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, alt_tone, b06_audit as audit, b06_model as model, control_appearance as app,
    f9_model, full, optimizer,
)


class AuditTests(TestCase):
    def test_widened_controls_keep_the_old_limit_visible(self):
        baseline = model.Design()
        for variant in (replace(baseline, tone_id="sc6"), replace(baseline, tone_id="high40")):
            for regional in ("wide", "odds2", "odds3"):
                design = replace(variant, regional_id=regional)
                u = baseline.origin.copy()
                u[11], u[alt_tone.SHADOW], u[app.FOLLOW], u[-2] = 1., 0., 1., 0.
                z = design.transport(u, "xyz")
                theta = model.decode(z, design.mask("xyz"), design)
                rows = audit._controls(design, "xyz", z, theta)
                self.assertEqual(len(rows), int(design.mask("xyz").sum()))
                self.assertEqual(sum(r["scope"] in audit.SCOPES for r in rows.values()), 13)
                self.assertEqual(sum(r["old_limit"] for r in rows.values()), 3)
                for i in (11, alt_tone.SHADOW, app.FOLLOW, len(u) - 2):
                    r = rows[design.names()[i]]
                    self.assertTrue(r["problematic"])
                    self.assertEqual(r["old_limit"], not r["exact"])
                self.assertEqual(rows["merged_black_level"]["status"], "neutral")

    def test_pressure_distinguishes_neutral_and_inactive_endpoints(self):
        d = model.Design(appearance_id="pivot")
        z = d.origin.copy()
        z[app.KNEE], z[app.SLOPE], z[-3], z[0] = 0., 0., 1., 1.
        z[full.WARP.start], z[11] = 1., .95
        rows = audit._controls(d, "aces", z, model.decode(z, d.mask("aces"), d))
        for i in (app.KNEE, app.SLOPE, -3, f9_model._LIMIT - 1):
            self.assertEqual(rows[d.names()[i]]["status"], "inactive")
        for i in (app.STRENGTH, alt_black.LEVEL, f9_model._LIMIT):
            self.assertEqual(rows[d.names()[i]]["status"], "neutral")
        self.assertTrue(rows["input_highlights_nits"]["near"])
        self.assertFalse(rows["input_highlights_nits"]["exact"])
        self.assertFalse(rows["input_highlights_nits"]["problematic"])
        for i, scope in ((0, "linear"), (full.WARP.start, "warp")):
            self.assertEqual(rows[d.names()[i]]["scope"], scope)
            self.assertTrue(rows[d.names()[i]]["problematic"])
        z[app.STRENGTH] = .25
        active = audit._controls(d, "aces", z, model.decode(z, d.mask("aces"), d))
        self.assertTrue(active["saturation_knee"]["problematic"])
        self.assertTrue(active["compression_density"]["problematic"])

    def test_hue_travel_does_not_cross_a_neighbor_even_if_the_endpoint_is_valid(self):
        d = model.Design()
        z = d.origin.copy()
        i = full.WARP.start + 2
        travel = audit._travel(d, z)
        np.testing.assert_allclose(travel[i], (60. - d.hue_gap) / 360., atol=1.e-10)
        for side in (-1., 1.):
            moved = audit._move(d, z, i, side * travel[i, int(side > 0.)])
            self.assertTrue(d.certified(d.warp_values(moved)))
            moved[i] += side * .001
            self.assertFalse(d.certified(d.warp_values(moved)))

    def test_pairwise_cancellation_requires_opposed_effects_of_comparable_size(self):
        vectors = np.array([[1., 0.], [1., 0.], [0., 1.], [-1., 0.], [0., 0.]])
        overlap, cancelled = audit._pairs(vectors, np.array([1., -1., 1., .1, 1.]))
        np.testing.assert_allclose(overlap[0], [0., 1., 0., 1., 0.])
        np.testing.assert_allclose(cancelled[0], [0., 1., 0., .2 / 1.01, 0.])
        np.testing.assert_allclose(cancelled[1], [1., 0., 0., 0., 0.])

    def test_frozen_edit_losses_match_every_retained_row_of_each_chart_half(self):
        d = model.Design(tone_id="swap-peak", regional_id="odds2", appearance_id="dual")
        mode = "xyz"
        z = d.origin.copy()
        z[alt_tone.SHADOW], z[app.FOLLOW], z[app.STRENGTH] = 0., .95, .15
        z[0] = 1.
        scene = np.exp2(np.random.default_rng(16).uniform(-8., 2., (40, 3)))
        keep = np.arange(len(scene)) % 5 != 0
        train = np.arange(keep.sum()) % 2 == 0
        weights = np.linspace(.2, 1., len(train))
        target = np.full((len(train), 3), 15.)

        def loss(u):
            theta = model.decode(u, d.mask(mode), d)
            error = np.asarray(model.render(theta, scene, mode=mode, design=d)[1])[keep] - target
            return np.array([optimizer.replay_loss(error[mask], weights[mask]) for mask in (train, ~train)])

        before = loss(z)
        starts = [dict(start=i, best_unit=point, feasibility=dict(passed=i == 0))
                  for i, point in enumerate((z, d.origin))]
        fit = dict(unit=z, loss=before[0], starts=starts)
        result = audit.audit(d, model.backend(d), mode, fit, scene, target, keep, weights, train)
        rows = result["controls"]
        inward = rows["shadow_contrast"]["inward"]
        expected = 100. * (loss(model.edit(d, z, alt_tone.SHADOW, .05)) / before - 1.)
        np.testing.assert_allclose([inward["train_pct"], inward["holdout_pct"]], expected, atol=1.e-9)
        self.assertAlmostEqual(rows["shadow_color"]["inward"]["step"], -.05)
        for name in ("shadow_color", "highlight_color", "peak_contrast", "muted_stops", "vivid_stops"):
            self.assertAlmostEqual(rows[name]["reset"]["directness"], 1.)
            self.assertLess(rows[name]["reset"]["leakage"], 1.e-12)
        self.assertTrue(rows["compression_density"]["reset"]["inactive"])
        self.assertFalse(rows["compression_density"]["fitted"]["inactive"])
        self.assertNotIn("midtone_contrast", rows)
        totals = audit.summary([result])
        self.assertEqual(totals["starts"]["count"], 2)
        self.assertEqual(totals["starts"]["feasible"], 1)
        self.assertEqual(totals["pressure"], totals["problematic"] + totals["transferred"])
        self.assertGreater(totals["transferred"], 0)
        self.assertTrue(0. <= totals["predictability"] <= 1.)
        json.dumps((result, totals), allow_nan=False)
