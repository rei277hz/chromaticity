"""Frozen placement, matched weighting and numerical checks for B01 without private charts."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_validation, alt_tone, b01_model, b01_replay as replay, b01_report as report, control_appearance,
    control_landmarks, tone,
)


def _selection():
    d = b01_model.FIXED
    locations = [6.84, 55.1, 15.935, 37.76, 60.2, 83.11, 62.234567890123, 171.75, 163.01, 0., .4999]
    winner = dict(seed=6, phase="refine", ratio=.93, locations=locations, iterations=2300,
                  boundaries=[], converged=True, stop="converged")
    return dict(next=[dict(code=replay.CONTINUOUS, design=replace(d, locations=locations).fields())],
                winner=winner, placements=[winner], errors=[])


def _study():
    targets = {}
    for i in range(9):
        mode = "xyz" if i < 2 else "aces"
        row = targets[str(i)] = dict(mode=mode, orders={}, validation_sha256=str(i), validation_retained=175)
        for model, factor in zip(replay.CODES, (1., 1.1, .9), strict=True):
            pair = row["orders"][model] = {}
            for objective in ("photo", "uniform"):
                loss = (i + 1) * factor
                metrics = {part: {w: dict(loss=loss if w == objective else 11., mean_delta_e=2., p95_delta_e=3.)
                                  for w in ("photo", "uniform")} for part in ("fit", "holdout", "validation")}
                stages = a02_validation.STAGES + (("output",) if mode == "aces" else ())
                screens = {s: dict(passed=True, tested=21, failures=0, max_error=1.e-12, tolerance=2.e-8)
                           for s in stages}
                if model != replay.REFERENCE:
                    screens["tone"].update(single_bend_profile=True, max_endpoint_error=1.e-12,
                                           max_inverse_error=1.e-10, min_slope=.25, max_follow_error=1.e-8)
                pair[objective] = dict(**metrics, loss=loss, start=37, prefix_loss=loss / .99,
                                       settings=dict.fromkeys(report._TONE, i - 4.), hits=[],
                                       starts=[dict(stop="converged", iterations=10)] * 64,
                                       screens=screens, passed=True)
    return targets


class B01ReportTests(unittest.TestCase):
    def test_training_only_preview(self):
        selection = _selection()
        selection["winner"]["ratios"] = [.8, 1.06] * 9
        text = report.placement_markdown(selection, [f"grade-{i}" for i in range(9)])
        self.assertIn("grade-8 | -20.000% | +6.000%", text)
        self.assertIn("62.234567890123", text)
        self.assertIn("Training placement only", text)

    def test_tone_input_travel_at_shadow_limit(self):
        d = b01_model.FIXED
        locations = list(d.locations)
        locations[0] = control_landmarks.neutral(tone.LOWER[0])
        ranges = report.input_ranges(replace(d, locations=locations))
        self.assertAlmostEqual(ranges["input_shadows_nits"]["min_ev"], 0.)
        self.assertGreater(ranges["input_shadows_nits"]["max_ev"], 10.)
        self.assertLess(report.input_ranges(d)["input_shadows_nits"]["min_ev"], -4.)

    def test_matched_scores_independent_placements_and_review(self):
        selected, targets = _selection(), _study()
        pair = targets["0"]["orders"][replay.CONTINUOUS]
        pair["photo"]["validation"]["photo"]["loss"] = 2.
        fit = targets["1"]["orders"][replay.REFERENCE]["uniform"]
        fit["screens"]["hue_density"].update(passed=False, failures=1)
        fit["passed"] = False
        data = report.summarize(selected, targets, "A", "B")
        self.assertEqual(data["models"][replay.REFERENCE]["passed_fits"], 17)
        result = data["models"][replay.CONTINUOUS]
        self.assertEqual(result["landmarks"]["black_endpoint"]["value"], 62.234567890123)
        self.assertAlmostEqual(result["landmarks"]["black_level_cap"]["value"], 62.234567890123 * (1.-np.sqrt(.1)))
        self.assertNotEqual(result["landmarks"]["tone_peak"], result["landmarks"]["toning_highlights"])
        self.assertAlmostEqual(result["convergence"]["mean_gain_pct"], 1.)
        self.assertEqual(result["controls"]["color_follows_contrast"]["positive"], 8)
        self.assertAlmostEqual(result["scores"]["holdout"]["joint_change_pct"], -10.)
        self.assertAlmostEqual(result["scores"]["validation"]["joint_change_pct"], -10. + 110./18.)
        self.assertAlmostEqual(result["scores"]["validation"]["loss"], 4.5 + 1.1/18.)
        self.assertAlmostEqual(result["scores"]["validation"]["worst_diagonal_grade_pct"], 100.)
        self.assertEqual(result["scores"]["validation"]["improved"], 17)
        self.assertAlmostEqual(data["placement_effect"]["holdout"]["joint_change_pct"], -20./1.1)
        text = report.markdown(data)
        for snippet in ("62.234567890123", "1 / uniform", "hue_density", "Remap Fit", "before rounding"):
            self.assertIn(snippet, text)
        selected["errors"] = ["</script>"]
        html = report.html(data)
        payload = html.split('id="study">', 1)[1].split('</script>', 1)[0]
        self.assertEqual(json.loads(payload)["selection"], selected)

    def test_placement_spread_and_additional_profile_gates(self):
        selection, targets = _selection(), _study()
        second = deepcopy(selection["winner"])
        second["seed"] = 3
        second["locations"][6] += 2.97
        selection["placements"].append(second)
        fit = targets["3"]["orders"][replay.CONTINUOUS]["uniform"]
        fit["screens"]["tone"].update(single_bend_profile=False, max_follow_error=None, passed=False)
        fit["passed"] = False
        page = report.markdown(report.summarize(selection, targets, "A", "B"))
        for text in ("Agreement between refinements", "2.97", "B01-Continuous | 17 / 18", "nonfinite"):
            self.assertIn(text, page)

    def test_replay_rejects_changed_scores(self):
        targets = _study()
        archive = dict(entry=dict(code=replay.REFERENCE, design=replay.A02_1000.fields()), phase="final",
                       targets=targets, chart="a", validation="b")
        rows = {grade: dict(row, values=deepcopy(row["orders"][replay.REFERENCE]))
                for grade, row in targets.items()}
        result = dict(chart="a", validation_chart="b", targets=rows)
        replay._check_archive(archive, result)
        rows["1"]["values"]["photo"]["holdout"]["uniform"]["loss"] += 1.
        self.assertRaisesRegex(ValueError, "baseline loss", replay._check_archive, archive, result)

    def test_rejects_stale_design_and_incomplete_results(self):
        selected, targets = _selection(), _study()
        self.assertRaises(ValueError, report.summarize, selected, targets, "A", "A")
        del targets["2"]["orders"][replay.FIXED]["photo"]
        self.assertRaises(ValueError, report.summarize, selected, targets, "A", "B")
        selected["winner"]["locations"][2] += 1.
        self.assertRaises(ValueError, replay.designs, selected)

    def test_toning_basis_and_actual_curves(self):
        d = replay.designs(_selection())[replay.CONTINUOUS]
        basis = report.toning_basis(d)
        np.testing.assert_allclose(np.array(basis["weights"])[:, 64::64], np.eye(5))
        theta = d.reset.copy()
        theta[alt_tone.SHADOW] = .9
        theta[control_appearance.FOLLOW] = -.75
        for model in (replay.A02_1000, d):
            view = replay.curves(model, theta)
            self.assertTrue(np.all(np.diff(view["input"]) > 0.))
            np.testing.assert_allclose(view["stops"], np.asarray(view["response"]) * -.75)
            np.testing.assert_allclose(np.asarray(view["output"])[:-1:96], view["target"])
        self.assertNotEqual(view["actual"][1], view["target"][1])
        scene = np.array([[-.1, -.08, -.25], [0., 0., 0.], [.18, .18, .18], [8., 4., .75]])
        checks = replay.screen(d, theta, scene, "aces", None)
        self.assertTrue(checks["tone"]["passed"], checks["tone"])
        self.assertTrue(checks["tone"]["single_bend_profile"])
        for stage in a02_validation.STAGES:
            self.assertEqual(checks[stage]["tolerance"], 2.e-8)
        self.assertEqual(checks["output"]["tolerance"], 1.e-10)
