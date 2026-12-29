"""Matched B02 replay, sensitivity and recommendation on synthetic fits."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_validation, alt_tone, b01_model, b02_model as model, b02_replay as replay, b02_report as report,
    control_appearance as appearance,
)


def fixture():
    entries = {report.REFERENCE: replay.A02_1000, report.CONTINUOUS: b01_model.FIXED}
    candidate = model.Design(3, 6, "early")
    entries[candidate.key] = candidate
    grades = {("ev0-rgc-8547" if i == 0 else str(i)): dict(mode="xyz" if i < 2 else "aces",
              validation_sha256=str(i), validation_retained=23) for i in range(9)}
    selection = dict(chart="A", next=[dict(code=k, design=d.fields()) for k, d in entries.items()])
    archive = dict(chart="A", validation_chart="B", targets=grades, budget=(64, 1500),
                   models={k: dict(design=d.fields(), scores={p: dict(loss=1.) for p in report._SPLITS})
                           for k, d in entries.items() if k in report.REFERENCES})
    rows = []
    for code, d in entries.items():
        targets = {}
        diagnostics = dict(passed=True, controls=dict(test=dict(overlap=.25, leakage=.2, directness=1.,
                           consistency=.95, reversals=0, dead=False, exempt=False, at_bound=False, travel=[.5, .5])))
        for i, (grade, metadata) in enumerate(grades.items()):
            fits = {}
            for w in ("photo", "uniform"):
                baseline = i + 1.
                loss = baseline * (1. + .03 * (code == candidate.key))
                omit = [dict(holdout=loss * (1.1 if j == 3 and code == candidate.key else 1.)) for j in range(8)]
                metrics = {k: {obj: dict(loss=loss, mean_delta_e=1., p95_delta_e=2.)
                               for obj in ("photo", "uniform")} for k in report._SPLITS}
                stages = list(a02_validation.STAGES)
                if code == candidate.key:
                    stages.append("color")
                if metadata["mode"] == "aces":
                    stages.append("output")
                fits[w] = dict(**metrics, loss=loss, settings={"test": .5}, hits=[], start=5,
                               diagnostics=diagnostics, profile=dict(passed=True), passed=True,
                               screens={s: dict(passed=True, tested=10, max_error=1.e-12, failures=0,
                                                tolerance=2.e-8) for s in stages},
                               starts=[dict(start=j, iterations=15, stop="done") for j in range(8)],
                               sensitivity=dict(half=dict(holdout=loss, loss=loss), omit=omit))
            targets[grade] = dict(metadata, values=fits)
        rows.append(dict(code=code, design=d.fields(), targets=targets, chart="A", validation_chart="B",
                         budget=(8, 250), reset=dict(passed=True, diagnostics=diagnostics)))
    return selection, rows, archive


class ReportTests(unittest.TestCase):
    def test_matches_and_reselections(self):
        selection, rows, archive = fixture()
        data = report.summarize(selection, rows, archive)
        code = rows[-1]["code"]
        m = data["models"][code]
        self.assertEqual(data["recommendation"], code)
        self.assertAlmostEqual(m["scores"]["validation"]["joint_change_pct"], 3.)
        self.assertAlmostEqual(m["stability"]["half"], 3.)
        self.assertAlmostEqual(m["stability"]["omit"][3], 13.3)
        summary = report.markdown(data)
        self.assertTrue(summary.startswith("# B02 ·"))
        self.assertIn("B02-T3-C6-early", summary)
        self.assertEqual(m["control_count"], 8)
        json.dumps(data, allow_nan=False)
        row = rows[-1]["targets"]["ev0-rgc-8547"]["values"]["photo"]
        row.update(passed=False, profile=dict(passed=False))
        rejected = report.summarize(selection, rows, archive)
        self.assertIsNone(rejected["recommendation"])
        self.assertIn("## Failed fits", report.markdown(rejected))
        rows[0]["budget"] = (64, 1500)
        self.assertRaises(ValueError, report.summarize, selection, rows, archive)

    def test_placement_table_keeps_all_designs(self):
        selection = dict(placements=[dict(design=d.fields(), seed=report.REFERENCE, ratio=1. + .1 * (d.stage == "late"),
                                         iterations=100) for d in model.candidates()])
        _, note, _, rows = report._placement_table(selection)
        self.assertIn("45 of 45", note)
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0][-1], "+0.000% / +10.000%")
        self.assertEqual(rows[3][-1], "—")
        selection["placements"].pop()
        self.assertRaises(ValueError, report._placement_table, selection)

    def test_tradeoff_uses_relative_band_and_excludes_failures(self):
        def item(change, quality, count, passed=True):
            return dict(scores={"holdout": dict(joint_change_pct=change)}, eligible=passed,
                        quality=quality, control_count=count)

        result = report.rank(dict(a=item(-10., .5, 7), b=item(-5.5, .6, 6), c=item(-5., .95, 7),
                                  d=item(-5.5, .6, 7), e=item(-30., 1., 4, False)))
        self.assertEqual(result["best"], "a")
        self.assertEqual(result["recommendation"], "b")
        self.assertEqual(set(result["pareto"]), {"a", "b", "c"})
        self.assertNotIn("c", result["near"])

    def test_detects_s_bend_and_overshoot_on_display_axis(self):
        v = np.linspace(0., 1., 65)
        def guides(q):
            return np.array([.25, .5, .75])[:, None] + q
        self.assertTrue(replay.profile_check(v, guides(.12*v**2))["passed"])
        self.assertFalse(replay.profile_check(v, guides(.12*(v-.4)**2))["passed"])
        self.assertFalse(replay.profile_check(v, guides(.12*(v-.4)**3))["passed"])
        v[-1] = np.inf
        self.assertFalse(replay.profile_check(v, guides(np.zeros_like(v)))["passed"])

    def test_tone_edits_move_only_linked_guides_at_fixed_lightness(self):
        for law in (1, 2, 3, 6):
            d = model.Design(3, law, "early")
            theta = d.reset.copy()
            theta[appearance.FOLLOW] = .8
            controls = replay.sensitivity(d, theta)["controls"]
            effect = controls["input_midtones_nits"]["guide_shift_pp"]
            if law in (1, 2):
                self.assertGreater(effect, .01)
            else:
                self.assertLess(effect, 1.e-12)

    def test_reselects_on_training_alone_with_reset_eligible(self):
        design = SimpleNamespace(origin=np.array([.25]), reset=np.array([.25]), mask=lambda _: None,
                                 certified=lambda _: True, warp_values=lambda z: z)
        backend = SimpleNamespace(decode=lambda z, *_: z,
                                  render=lambda z, *_, **kw: (None, np.array([z, 1. - z])))
        # Lower training loss always means higher holdout loss. The four
        # retained starts can only tie reset, so reset wins that subset.
        starts = [dict(start=i, best_unit=[z], loss=z**2)
                  for i, z in enumerate([.25, .9, .15, .1, .7, .8, .6, .5])]
        fit = dict(starts=starts, start=3, unit=[.1], loss=.1**2, reset_loss=.25**2)
        args = (design, backend, "xyz", fit, None, np.zeros((2, 1)), np.ones(2, bool),
                np.ones(2), np.array([True, False]))
        result = replay._sensitivity_scores(*args)
        self.assertIsNone(result["half"]["start"])
        self.assertEqual(result["omit"][3]["start"], 2)
        self.assertAlmostEqual(result["omit"][3]["holdout"], .85**2)
        self.assertEqual(result["omit"][0]["start"], 3)
        fit.update(start=None, unit=[.25])
        self.assertRaises(ValueError, replay._sensitivity_scores, *args)

    def test_control_metrics_and_identity(self):
        for d in (replay.A02_1000, b01_model.FIXED, model.Design(3, 1, "late"), model.Design(2, 0, "none")):
            reset = replay._reset(d)
            self.assertTrue(reset["passed"], reset)
            self.assertTrue(reset["diagnostics"]["passed"])
            if getattr(d, "color", None) == 1:
                self.assertTrue(reset["diagnostics"]["controls"]["contrast_color"]["exempt"])
            json.dumps(reset, allow_nan=False)

    def test_fitted_curves_and_all_stage_roundtrips(self):
        scene = np.array([[-.1, -.08, -.25], [0., 0., 0.], [.18, .18, .18], [8., 4., .75]])
        self.assertEqual(replay._iterative_inverses(model.Design(3, 6, "early")), ())
        for d in (model.Design(8, 5, "early"), model.Design(7, 6, "late")):
            theta = d.reset.copy()
            theta[alt_tone.SHADOW] = 1.3
            theta[alt_tone.FIT] = -.6
            theta[appearance.CONTRAST] = 2.
            theta[appearance.PIVOT] = -.25
            theta[appearance.FOLLOW] = .8
            theta[-2] = -.5
            view = replay.curves(d, theta)
            self.assertTrue(replay.profile_check(**view["guides"])["passed"])
            np.testing.assert_allclose(view["target"], view["actual"], atol=1.e-10)
            checks = replay.screen(d, theta, scene, "aces", None)
            self.assertTrue(all(s["passed"] for s in checks.values()), checks)
            self.assertTrue(checks["open_roundtrip"]["analytic_outside_tone"])
            self.assertEqual(checks["open_roundtrip"]["iterative_inverses"], ["T"])
            self.assertEqual([k for k, s in checks.items() if s.get("iterative_inverse")], ["tone"])
            diagnostics = replay.sensitivity(d, theta)
            self.assertTrue(diagnostics["passed"])
            self.assertFalse(diagnostics["controls"]["shadow_color"]["dead"])
            json.dumps((checks, view, diagnostics), allow_nan=False)
            with patch.object(replay, "_iterative_inverses", return_value=("T", "F")):
                failed = replay.screen(d, theta, scene, "aces", None)
                self.assertFalse(failed["open_roundtrip"]["passed"])
                self.assertFalse(failed["color"]["passed"])
                self.assertTrue(failed["tone"]["passed"])
