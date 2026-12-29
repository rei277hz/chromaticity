"""B12 admits only reversible open Grades and independently checks forward node Output."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_validation, b02_replay as replay, b09_audit as audit, b09_metrics, b12_model as model, chart,
    control_appearance as app, f9_model, optimizer,
)


def design():
    return model.Design(source_floor=.00125, kappa=(.5, .5), authority=(1.6, 1.6),
                        expanded_ranges=("saturation", "slope", "warp-exposure"))


class CheckTests(TestCase):
    def test_screen_checks_post_exposure_pixels_and_skips_xyz_output(self):
        d = design()
        z = d.origin.copy()
        z[list(model.COMPRESSION)] = [.75, .4, .8]
        z[f9_model._ANCHORS[:, 0]] = .625
        scene = np.array([[0., 0., 0.], [.18, .18, .18], [-.03, .3, 1.], [1., .1, 3.]])
        with patch.object(replay, "_forward_output", wraps=replay._forward_output) as finish:
            for mode in ("xyz", "aces"):
                theta = model.decode(z, d.mask(mode), d)
                checks = replay.screen(d, theta, scene, mode, np.array([0., 1., 1., 0.]))
                expected = {*a02_validation.STAGES, "color"} - {"compression"}
                if mode == "aces":
                    expected.add("output")
                self.assertEqual(set(checks), expected)
                self.assertTrue(all(s["passed"] for s in checks.values()), checks)
                self.assertEqual(checks["open_roundtrip"]["tolerance"], 2.e-8)
                json.dumps(checks, allow_nan=False)
            finish.assert_called_once()
            actual = finish.call_args.args[-1]
            expected = chart.enter(model.grade(theta, scene, design=d))
            np.testing.assert_allclose(actual, expected, atol=1.e-8, rtol=1.e-9)
            out = checks["output"]
            self.assertTrue(out["legal"] and out["forward_only"] and out["gradient_finite"])
            self.assertEqual(out["chart"], len(scene))
            self.assertGreater(out["synthetic"], 0)

    def test_signed_knee_density_and_strength_bounds(self):
        d = design()
        rows = np.array([[-100., -150., 100.], [0., 20., 40.], [90., -20., 30.]])
        for knee, density in ((0., 0.), (1., 1.), (.5, .5)):
            z = d.origin.copy()
            z[list(model.COMPRESSION)] = [1., knee, density]
            theta = model.decode(z, d.mask("aces"), d)
            result = replay._forward_output(d, theta, rows)
            self.assertTrue(result["passed"], result)
            self.assertTrue(result["sign_preserved"])
        for i, value in ((app.STRENGTH, -1.), (app.KNEE, 1.), (app.SLOPE, 2.1)):
            invalid = np.array(theta)
            invalid[i] = value
            result = replay._forward_output(d, invalid, rows)
            self.assertFalse(result["legal"])
            self.assertFalse(result["passed"])

    def test_forward_check_rejects_changed_signed_rays_and_invalid_gradients(self):
        d = design()
        rows = np.array([[-100., 150., 100.], [0., 2., 1.], [90., 1., 1.]])

        def malformed(design, theta, points):
            moved = points.copy()
            moved[0, 0] *= -1.
            moved[1, 1:] *= -1.
            finite = np.ones(len(points), bool)
            finite[2] = False
            return moved, finite

        with patch.object(replay, "_finish", malformed):
            result = replay._forward_output(d, d.reset, rows)
        self.assertFalse(result["passed"])
        self.assertFalse(result["gradient_finite"])
        self.assertEqual(result["chart_failures"], 3)

    def test_two_start_audit_checks_full_retained_chart_and_routes_compression_to_output(self):
        d = design()
        mode = "aces"
        z = d.origin.copy()
        z[list(model.COMPRESSION)] = [.4, .1, .85]
        scene = np.exp2(np.random.default_rng(12).uniform(-10., 2., (audit._SAMPLE + 17, 3)))
        keep = np.arange(len(scene)) >= 3
        train = np.arange(keep.sum()) % 2 == 0
        weights = np.ones(keep.sum())
        theta = model.decode(z, d.mask(mode), d)
        predicted = np.asarray(model.render(theta, scene, mode=mode, design=d)[1])[keep]
        target = predicted + .01
        loss = optimizer.replay_loss((predicted - target)[train], weights[train])
        cost = dict(loss=loss, penalty_cost=0., objective=loss)
        starts = [dict(cost, start=i, best_unit=unit, feasibility=dict(passed=True))
                  for i, unit in enumerate((z, d.origin))]
        fit = dict(cost, starts=starts, unit=z)
        result = audit.audit(d, model.backend(d), mode, fit, scene, target, keep, weights, train)
        cells = result["controls"]
        outputs = {name for name, row in cells.items() if row["scope"] == "output"}
        self.assertEqual(outputs, {d.names()[i] for i in model.COMPRESSION})
        for name in outputs:
            self.assertGreater(min(cells[name]["stage_travel"]), 0.)
            self.assertIn("directness", cells[name]["fitted"])
        slope = cells[d.names()[app.SLOPE]]
        self.assertEqual(slope["old_side"], "high")
        self.assertEqual(slope["chart_rows"], int(keep.sum()))
        self.assertEqual(result["starts"][1]["controls"][d.names()[app.SLOPE]]["status"], "inactive")
        screens = replay.screen(d, theta, scene[keep], mode, weights)
        fit.update(audit=result, screens=screens, passed=True, profile=dict(passed=True, smooth=True),
                   diagnostics=dict(passed=True), holdout=dict(photo=dict(loss=result["base"]["holdout"])))
        b09_metrics.check_fit(d, mode, fit, "photo", 0.)
        slope["chart_rows"] = audit._SAMPLE
        with self.assertRaisesRegex(ValueError, "full-chart"):
            b09_metrics.check_fit(d, mode, fit, "photo", 0.)
        screens["output"]["forward_only"] = False
        with self.assertRaisesRegex(ValueError, "forward Output"):
            b09_metrics.check_fit(d, mode, fit, "photo", 0.)
