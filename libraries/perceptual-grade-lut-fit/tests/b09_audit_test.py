"""Independent stage and chart travel checks for widened B09 controls."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b07_audit, b08_model, b09_audit as audit, b09_model as model, control_appearance as app,
    f9_model, linear, optimizer, tone,
)


class AuditTests(TestCase):
    def test_white_control_keeps_y_fixed_until_polygon_edge(self):
        d = model.Design()
        z = d.origin.copy()
        z[1:3] = [.4, .8]
        white = linear.from_unit(z[:9])
        for value in (0., .3, .7, 1.):
            moved = audit._edit(d, z, 1, value)
            self.assertTrue(np.all((0. <= moved) & (moved <= 1.)))
            changed = linear.from_unit(moved[:9])
            self.assertAlmostEqual(float(changed[2]), float(white[2]), places=10)
            self.assertGreaterEqual((moved[1] - z[1]) * (value - z[1]), 0.)
            if not np.isclose(moved[1], value):
                self.assertLess(min(moved[2], 1. - moved[2]), 1.e-9)

    def test_only_crossed_expanded_s3_limits_count(self):
        d = model.Design(source_floor=.00125, expanded_ranges=("warp-exposure", "limit", "slope"),
                         kappa=(.5, 0.), authority=(1.2, .9))
        z = d.origin.copy()
        z[9] = d.shadow_unit(tone.LOWER[0])
        self.assertEqual(audit._old_side(d, 9, z, {}), "low")
        z[9] += .01
        self.assertIsNone(audit._old_side(d, 9, z, {}))
        self.assertIsNone(audit._old_side(model.Design(), 9, np.zeros_like(z), {}))
        i, j = d.regional_indices
        self.assertEqual(audit._old_side(d, i, z, dict(midpoint=-.225)), "low")
        self.assertIsNone(audit._old_side(d, j, z, dict(midpoint=.225)))
        k = f9_model._ANCHORS[0, 0]
        z[k] = .8
        self.assertEqual(audit._old_side(d, k, z, {}), "high")
        z[f9_model._LIMIT] = .6
        self.assertEqual(audit._old_side(d, f9_model._LIMIT, z, {}), "high")
        z[app.KNEE] = 0.
        self.assertEqual(audit._old_side(d, app.SLOPE, z, dict(value=-1.05)), "low")
        z[app.KNEE] = 1.
        self.assertIsNone(audit._old_side(d, app.SLOPE, z, dict(value=-1.05)))
        peak = b08_model.Design(odds=(False, True))
        self.assertIsNone(audit._old_side(peak, j, z, dict(midpoint=.225)))

    def test_widened_controls_need_independent_travel_in_all_three_measures(self):
        def classify(**changes):
            row = dict(status="interior", exact=False, constrained=False, nominal_near=False,
                       old_side="low", chart_missing=False, travel=[.2, .8],
                       stage_travel=[.1, .9], chart_travel=[.05, .95])
            row.update(changes)
            audit._classify(row)
            return row

        self.assertFalse(classify()["problematic"])
        self.assertTrue(classify()["near"])
        for key in ("travel", "stage_travel", "chart_travel"):
            result = classify(**{key: [.049, .951]})
            self.assertTrue(result["old_exhausted"])
            self.assertTrue(result["problematic"])
        self.assertTrue(classify(constrained=True, old_side=None)["blocked"])
        self.assertTrue(classify(chart_travel=[1., 0.], old_side=None)["blocked"])
        self.assertFalse(classify(chart_travel=[0., 0.], chart_missing=True, old_side=None)["blocked"])
        for status in ("neutral", "inactive"):
            self.assertFalse(classify(status=status, exact=True, constrained=True,
                                      chart_travel=[0., 0.], chart_missing=True)["problematic"])

    def test_integrated_distance_uses_both_sides_of_the_fitted_point(self):
        energy = np.repeat([1., 9.], audit._HALF)
        np.testing.assert_allclose(audit._travel(energy), [.25, .75])
        self.assertEqual(audit._travel(np.zeros_like(energy)), [0., 0.])
        with self.assertRaises(ValueError):
            audit._travel(energy * np.nan)

    def test_confirmation_rechecks_apparent_pass_at_old_stop_on_all_retained_pixels(self):
        d = SimpleNamespace(mask=lambda _: [True], names=lambda: ["exposure"])
        z = np.array([.15])
        row = dict(status="interior", exact=False, constrained=False, nominal_near=False,
                   old_side="low", travel=[.15, .85], stage_travel=[.1, .9], scope="linear")
        # A sparse sample leaves just over 5% of the response. The full
        # chart would reject this same fit at the previous lower stop.
        sample = np.repeat([[.051**2, .949**2]], audit._HALF, axis=1)
        pixels = np.zeros((audit._SAMPLE + 5, 3))
        with patch.object(audit.prior, "_decode", side_effect=lambda d, m, units, **kw: units), \
                patch.object(audit, "_chart", return_value=sample), \
                patch.object(audit, "_full_chart", return_value=[.049, .951]) as full:
            for confirmation in (False, True):
                cell = row.copy()
                audit._sweeps(d, "aces", z, {"exposure": cell}, pixels, confirmation=confirmation)
                audit._classify(cell)
                self.assertEqual(cell["problematic"], confirmation)
                self.assertEqual(cell["chart_rows"], len(pixels) if confirmation else audit._SAMPLE)
            full.assert_called_once()

    def test_full_chart_pools_squares_before_roots_and_masks_padding(self):
        lengths = []

        def chart(design, mode, values, pixels, count):
            self.assertEqual(len(pixels), audit._BLOCK)
            lengths.append(count)
            return np.repeat([[1., 0.] if len(lengths) == 1 else [0., 9.]], audit._HALF, axis=1)

        with patch.object(audit, "_chart", chart):
            rows = np.zeros((audit._BLOCK + 7, 3))
            travel = audit._full_chart(model.Design(), "aces", np.zeros((33, 2)), rows)
        self.assertEqual(lengths, [audit._BLOCK, 7])
        np.testing.assert_allclose(travel, [.25, .75])

    def test_only_bypassed_protection_and_limit_are_inactive(self):
        d = model.Design()
        z = d.origin.copy()
        self.assertTrue(audit._bypassed(d, f9_model._PROTECTION, z))
        z[f9_model._ANCHORS[3, 0]] += .001
        self.assertFalse(audit._bypassed(d, f9_model._PROTECTION, z))
        z[model._THRESHOLDS.start] = 1.
        self.assertFalse(audit._bypassed(d, f9_model._LIMIT, z))
        shared = model.Design(simplified=("shared-threshold",))
        self.assertTrue(audit._bypassed(shared, f9_model._LIMIT, z))

    def test_replay_preserves_legacy_shadow_sweep_and_covers_all_panels(self):
        d = model.Design(source_floor=.00125, expanded_ranges=("warp-exposure", "saturation"))
        mode = "aces"
        z = d.origin.copy()
        z[9] = d.shadow_unit(.008)
        z[d.shadow_indices[0]] = .4
        z[d.regional_indices[0]] = 0.
        z[f9_model._ANCHORS[1, 0]] = .77
        z[app.PIVOT] = .87
        z[app.STRENGTH] = .4
        z[f9_model._LIMIT] = .4
        scene = np.exp2(np.random.default_rng(9).uniform(-15., 2., (128, 3)))
        keep = np.arange(len(scene)) % 5 != 0
        train = np.arange(keep.sum()) % 2 == 0
        weights = np.linspace(.2, 1., len(train))
        theta = model.decode(z, d.mask(mode), d)
        predicted = np.asarray(model.render(theta, scene, mode=mode, design=d)[1])[keep]
        target = predicted + .01
        loss = optimizer.replay_loss((predicted - target)[train], weights[train])
        alternate = z.copy()
        alternate[[f9_model._LIMIT, app.STRENGTH, app.KNEE, app.SLOPE, f9_model._PROTECTION]] = 0.
        alternate[model._THRESHOLDS] = 0.
        alternate[f9_model._ANCHORS[:, 0]] = .5
        starts = [dict(start=i, best_unit=point, feasibility=dict(passed=i == 0))
                  for i, point in enumerate((z, alternate))]
        result = audit.audit(d, model.backend(d), mode, dict(starts=starts, unit=z, loss=loss),
                             scene, target, keep, weights, train)
        rows = result["controls"]
        self.assertEqual(set(r["scope"] for r in rows.values()),
                         {"linear", "tone", "appearance", "warp", "toning", "output"})
        self.assertEqual(len(rows), d.mask(mode).sum())
        self.assertTrue(rows[d.names()[d.regional_indices[0]]]["repeat"])
        self.assertTrue(rows[d.names()[9]]["old_limit"])
        other = result["starts"][1]["controls"]
        for i in (f9_model._PROTECTION, app.KNEE, app.SLOPE, model._THRESHOLDS.start):
            self.assertEqual(other[d.names()[i]]["status"], "inactive")
            self.assertFalse(other[d.names()[i]]["problematic"])
        for i in (app.STRENGTH, f9_model._LIMIT):
            self.assertEqual(other[d.names()[i]]["status"], "neutral")
            self.assertFalse(other[d.names()[i]]["problematic"])
        for row in rows.values():
            self.assertEqual(row["chart_rows"], int(keep.sum()))
            self.assertIn("overlap", row["fitted"])
            self.assertIn("overlap", row["reset"])
            for key in ("stage_travel", "chart_travel", "effective_travel"):
                self.assertTrue(np.all((0. <= np.array(row[key])) & (np.array(row[key]) <= 1.)))
            if row["old_limit"]:
                self.assertIsNotNone(row["inward"])
        shadow = rows[d.names()[d.shadow_indices[0]]]
        legacy = b07_audit._sweep(d, z[None], d.mask(mode)[None])
        np.testing.assert_allclose(shadow["legacy_sweep"]["strength"],
                                   b07_audit._travel(.4, np.asarray(legacy[0, 0]))["strength"])
        self.assertLess(audit._NITS[0], b07_audit._NITS[0])
        self.assertGreaterEqual(audit.summary([result], d)["pressure"], 1)
        json.dumps(result, allow_nan=False)
