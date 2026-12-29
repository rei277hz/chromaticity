"""B08 joint physical travel and frozen chart audit checks."""
import json
from unittest import TestCase

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, b02_color, b06_audit, b08_audit as audit, b08_model as model,
    control_appearance, optimizer,
)


class AuditTests(TestCase):
    def test_sweeps_reproduce_guides_with_shifted_landmarks_and_global_controls(self):
        d = model.Design(crossover=True, odds=(True, False))
        z = d.origin.copy()
        z[list(d.regional_indices)] = [.85, .25, .9]
        z[control_appearance.PIVOT], z[control_appearance.CONTRAST] = .7, .4
        mask = d.mask("xyz")
        values, shifts, sweeps = audit._sweeps(d, z[None], mask[None])
        self.assertEqual(sweeps.shape, (1, 3, 65, 3 * 257))
        theta = model.decode(z, mask, d)
        np.testing.assert_allclose(values[0], theta, atol=1.e-12)
        np.testing.assert_allclose(shifts[0], model.midpoint(d, theta), atol=1.e-12)
        knots = alt_order_knots.knots(d.locations)
        h = b02_color.height(jnp.linspace(0., 1., 257), knots[0][-1])
        for k, i in enumerate(d.regional_indices):
            edit = z.copy()
            edit[i] = 21. / 64.
            changed = model.decode(edit, mask, d)
            _, prepared = model.prepare(changed, knots, d)
            guides = d.guides(changed, knots, h, prepared)
            np.testing.assert_allclose(sweeps[0, k, 21], guides.ravel(), atol=1.e-12)
        left, right, crossover = [audit._intent(d, i, theta) for i in d.regional_indices]
        low, _, mid, _, high = np.asarray(model.effective_levels(d, theta))
        self.assertGreater(mid, d.saturation[2])
        v = b06_audit._V
        np.testing.assert_array_equal(left[1], v < mid)
        np.testing.assert_array_equal(right[1], v > mid)
        np.testing.assert_array_equal(crossover[1], (v > low) & (v < high))
        np.testing.assert_array_equal(crossover[2], np.ones_like(v))

    def test_screen_excludes_disabled_or_inactive_crossover(self):
        for enabled in (False, True):
            d = model.Design(crossover=enabled, odds=(True, False))
            z = d.origin.copy()
            z[-1] = 1.
            result = audit.screen(d, [("xyz",)], [z])
            regional = result["regional"]
            self.assertEqual(len(regional["per_control"]), 2 + int(enabled))
            self.assertEqual(regional["exact"], 0)
            self.assertEqual(regional["near"], 0)
            self.assertEqual(regional["crossover_active"], 0)
            self.assertIsNone(regional["crossover_overlap"])
            self.assertIsNone(regional["crossover_strength"])
            self.assertEqual(regional["other_flags"], result["pressure"])
            json.dumps(result, allow_nan=False)

    def test_replay_counts_physical_stops_and_rejected_starts_once_per_slider(self):
        d = model.Design(crossover=True, odds=(True, False))
        mode = "xyz"
        z = d.origin.copy()
        z[list(d.regional_indices)] = [1., 0., 1.]
        z[list(d.shadow_indices)] = 0.
        scene = np.exp2(np.random.default_rng(8).uniform(-14., 2., (128, 3)))
        keep = np.arange(len(scene)) % 5 != 0
        train = np.arange(keep.sum()) % 2 == 0
        weights = np.linspace(.2, 1., len(train))
        theta = model.decode(z, d.mask(mode), d)
        predicted = np.asarray(model.render(theta, scene, mode=mode, design=d)[1])[keep]
        reset = np.asarray(model.render(d.reset, scene, mode=mode, design=d)[1])[keep]
        target = predicted + .01

        def loss(y):
            return optimizer.replay_loss((y - target)[train], weights[train])

        inactive = d.origin.copy()
        inactive[-1] = 1.
        starts = [dict(start=i, best_unit=p, loss=loss(predicted if i % 2 == 0 else reset),
                       feasibility=dict(passed=i == 0))
                  for i, p in enumerate((z, inactive, z, d.origin))]
        fit = dict(start=0, unit=z, loss=loss(predicted), starts=starts, reset_loss=loss(reset),
                   reset_feasibility=dict(passed=True))
        scores = audit.scores(d, model.backend(d), mode, fit, scene, target, keep, weights, train)
        self.assertEqual([r["start"] for r in scores["single"]], [0, None, None, None])
        self.assertEqual([r["start"] for r in scores["omit"]], [None, 0, 0, 0])
        result = fit["audit"]
        summary = audit.summary([result], d)
        self.assertEqual(summary["starts"]["count"], 4)
        self.assertEqual(summary["starts"]["feasible"], 1)
        self.assertEqual(summary["shadow"]["repeats"], 1)
        flags = summary["regional"]
        self.assertEqual(flags["starts_exact"], 6)
        self.assertEqual(flags["repeats"], 3)
        self.assertEqual(flags["old_limit"], 2)
        self.assertEqual(flags["other_flags"] + 3, summary["pressure"])
        self.assertEqual(flags["crossover_active"], 1)
        self.assertGreater(flags["crossover_strength"], 0.)
        self.assertTrue(0. <= flags["crossover_overlap"] <= 1.)
        for key in ("exact", "near", "nominal_near", "effective_near", "problematic"):
            self.assertEqual(flags[key], 3)
        controls = result["controls"]
        names = [d.names()[i] for i in d.regional_indices]
        for name in names:
            row = controls[name]
            self.assertEqual(row["scope"], "appearance")
            self.assertIsNotNone(row["inward"])
            self.assertFalse(row["fitted"]["inactive"])
            self.assertEqual(row["reset"]["inactive"], name == "tonal_crossover")
            for other in set(names) - {name}:
                self.assertTrue(0. <= row["fitted"]["pairs"][other]["overlap"] <= 1.)
        np.testing.assert_allclose([controls[name]["midpoint"] for name in names[:2]], [.225, -.225])
        json.dumps((result, summary), allow_nan=False)
