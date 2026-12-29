"""Checks for the joint shadow budget, physical response sweeps and independent edits."""
import json
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_tone, b07_audit as audit, b07_model as model, optimizer,
)


class AuditTests(TestCase):
    def test_effective_travel_exposes_a_flat_tail(self):
        u = audit._STEPS
        curves = np.tile(u[:, None]**3, (1, 4))
        r = dict(unit=.30, near=False, constrained=False, status="interior")
        audit._flag(r, curves)
        self.assertTrue(r["near"] and r["effective_near"])
        self.assertFalse(r["nominal_near"])
        self.assertAlmostEqual(sum(r["effective_travel"]), 1.)
        self.assertLess(r["effective_travel"][0], .03)
        self.assertAlmostEqual(r["strength"], 1.)
        self.assertAlmostEqual(r["path"], 1.)
        still = audit._travel(.5, np.zeros_like(curves))
        self.assertTrue(still["effective_near"])
        self.assertEqual(still["strength"], 0.)
        self.assertEqual(still["effective_travel"], [0., 0.])

    def test_blocked_active_travel_counts_once(self):
        for status in ("inactive", "neutral", "interior", "near"):
            row = dict(status=status, constrained=True, problematic=False)
            audit._flag(row)
            self.assertEqual(row["problematic"], status in ("interior", "near"))

    def test_shadow_budget_counts_both_controls_and_rejected_starts(self):
        d = model.Design(shadow_id="brightness", geometry_values=(.42, .94))
        mode = "xyz"
        point = d.origin.copy()
        point[alt_tone.SHADOW], point[-1] = 0., 1.
        scene = np.exp2(np.random.default_rng(7).uniform(-14., 2., (128, 3)))
        keep = np.arange(len(scene)) % 5 != 0
        train = np.arange(keep.sum()) % 2 == 0
        weights = np.linspace(.2, 1., len(train))
        target = np.full((len(train), 3), 15.)
        theta = model.decode(point, d.mask(mode), d)
        error = np.asarray(model.render(theta, scene, mode=mode, design=d)[1])[keep] - target
        loss = optimizer.replay_loss(error[train], weights[train])
        other = point.copy()
        other[-1] = 0.
        starts = [dict(start=i, best_unit=z, feasibility=dict(passed=i == 0))
                  for i, z in enumerate((point, other))]
        fit = dict(unit=point, loss=loss, starts=starts)
        result = audit.audit(d, model.backend(d), mode, fit, scene, target, keep, weights, train)
        summary = audit.summary([result], d)
        flags = summary["shadow"]
        self.assertEqual(flags["exact"], 2)
        self.assertEqual(flags["near"], 2)
        self.assertEqual(flags["starts_exact"], 4)
        self.assertEqual(flags["repeats"], 1)
        self.assertEqual(flags["other_flags"] + 2, summary["pressure"])
        controls = result["controls"]
        for name in ("shadow_contrast", "shadow_brightness"):
            row = controls[name]
            self.assertTrue(row["effective_near"])
            self.assertGreater(row["strength"], 0.)
            self.assertAlmostEqual(row["reset"]["directness"], 1.)
            self.assertLess(row["reset"]["leakage"], 1.e-12)
            self.assertIsNotNone(row["inward"])
            for other_name in ("exposure", "input_shadows_nits", "midtone_contrast", "merged_black_level"):
                pair = row["fitted"]["pairs"][other_name]
                self.assertTrue(0. <= pair["overlap"] <= 1.)
                self.assertTrue(0. <= pair["cancellation"] <= 1.)
        self.assertEqual(flags["mutual"],
                         controls["shadow_contrast"]["fitted"]["pairs"]["shadow_brightness"]["overlap"])
        json.dumps((result, summary), allow_nan=False)

    def test_screen_counts_joint_hits_and_excludes_the_disabled_control(self):
        for layout, geometry in (("off", ()), ("current", ()), ("split", (.45, .65))):
            d = model.Design(shadow_id=layout, geometry_values=geometry)
            z = d.origin.copy()
            z[list(d.shadow_indices)] = 1.
            result = audit.screen(d, [("xyz",), ("aces",)], [z, d.origin])
            count = len(d.shadow_indices)
            self.assertEqual(result["shadow"]["exact"], count)
            self.assertEqual(result["shadow"]["near"], count)
            self.assertEqual(len(result["shadow"]["per_control"]), count)
            self.assertEqual(result["shadow"]["strength"] > 0., bool(count))
            self.assertEqual(result["shadow"]["strength_reset"] > 0., bool(count))
            json.dumps(result, allow_nan=False)
