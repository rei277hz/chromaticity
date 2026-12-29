"""Continuous B10 report pairing, readiness checks and coverage."""
from dataclasses import replace
import json
from unittest import TestCase

from color_tools.perceptual_grade_lut_fit import a02_validation, b09_layout, b10_model, b10_report as report


def cell(**fields):
    return dict(dict(scope="tone", value=1., unit=.5, status="interior", chart_missing=False,
                     travel=[.5, .5], stage_travel=[.3, .7], chart_travel=[.6, .4], chart_rows=20,
                     near=False, exact=False, blocked=False, constrained=False, problematic=False,
                     old_limit=False, old_side=None, old_exhausted=False, repeat=False, inward=None), **fields)


def replay(code, loss=1., *, starts=4):
    data = dict(code=code, budget=[starts, 200 if starts == 4 else 60], chart="256", validation_chart="512",
                reset=dict(passed=True), targets={}, penalty=.005)
    design = b10_model.Design(seed=int(code[-3:])) if code.startswith("B10-") else None
    if design:
        data["design"] = design.fields()
    for i in range(9):
        mode = "aces" if i < 7 else "xyz"
        target = data["targets"][str(i)] = dict(mode=mode, validation_retained=25, validation_sha256=f"hash-{i}",
                                                values={})
        for w in ("photo", "uniform"):
            scores = {w: dict(loss=loss)}
            fit = target["values"][w] = dict(passed=True, fit=scores, holdout=scores, validation={w: dict(loss=2.)})
            if not design:
                continue
            screens = {name: dict(passed=True) for name in (*a02_validation.STAGES, "color")}
            screens["open_roundtrip"].update(max_error=2.e-8, analytic_outside_tone=True, chart=20)
            if mode == "aces":
                screens["output"] = dict(passed=True)
            panels = ["linear", "tone", "appearance", "toning", "warp", "output"]
            controls = {name: cell(scope=panels[j % 6]) for j, (name, live) in
                        enumerate(zip(design.names(), design.mask(mode), strict=True)) if live}
            base = dict(penalty_cost=.5, loss=loss, objective=loss + .5)
            trials = [dict(start=j, feasibility=dict(passed=True), iterations=60, stop="limit", **base)
                      for j in range(starts)]
            omit = [dict(start=1 if j == 0 else 0, holdout=loss * (1.1 if j == 0 else 1.)) for j in range(starts)]
            fit.update(start=0, starts=trials, screens=screens, diagnostics=dict(passed=True),
                       profile=dict(passed=True, smooth=True, max_curvature=10., tone_inflections=[0] * 4),
                       sensitivity=dict(omit=omit), penalty_weight=data["penalty"],
                       audit=dict(controls=controls, starts=[], base=dict(holdout=loss)), **base)
    return data


class ReportTests(TestCase):
    def setUp(self):
        self.warm = replay("B10-001", starts=2)
        self.refs = [replay(report.PARENT, .9), replay(report.S3), replay(report.A02, 1.01)]

    def test_mixed_budgets_use_raw_paired_losses_and_keep_all_coordinates(self):
        cold = replay("B10-002")
        cold["targets"]["0"]["values"]["photo"]["validation"]["photo"]["loss"] = 200.
        data = report.collect([self.warm, cold], *self.refs)
        json.dumps(data, allow_nan=False)
        item = data["models"][cold["code"]]
        self.assertEqual(len(item["coordinates"]), 15)
        self.assertIn("shadow_pivot", item["coordinates"])
        self.assertEqual(item["roundtrip"], 2.e-8)
        self.assertEqual(item["against"][report.S3]["fit"], 0.)
        self.assertGreater(item["validation"], 100.)
        self.assertFalse(item["against"][report.PARENT]["accuracy_passed"])
        self.assertIn("B09-024 accuracy", item["failures"])
        self.assertFalse(item["ready"])
        self.assertIn("warm starts only", data["models"]["B10-001"]["failures"])
        self.assertTrue(item["against"][report.A02]["accuracy_passed"])
        self.assertTrue(item["against"][report.S3]["accuracy_passed"])
        self.assertAlmostEqual(item["omissions"][0]["mean"], 10.)
        summary = "\n".join(report.sections(data))
        for text in ("Warm starts", "Cold starts", "shadow_pivot", "A02_1000", "B09-024", "B07 S3"):
            self.assertIn(text, summary)

    def test_continuous_bend_intervals_agree_with_full_domain_peaks(self):
        d = b10_model.Design(saturation=(.06, .48, .63, .82, 1.), authority=(1.6, 1.6), kappa=(.5, .5))
        windows = report._bend_windows(d, b09_layout.peaks(d))
        for i, window in zip((1, 3), windows.values(), strict=True):
            self.assertTrue(window["inside"])
            for side in ("low", "high"):
                levels = list(d.saturation)
                levels[i] = window[side]
                moved = replace(d, saturation=tuple(levels))
                self.assertLessEqual(max(b09_layout.peaks(moved)), 15. + 1.e-10)
                if side == "high":
                    self.assertAlmostEqual(max(b09_layout.peaks(moved)), 15.)

    def test_reject_mismatched_chart_grade_weight_or_omission(self):
        for field, value in (("mode", "xyz"), ("validation_retained", 20), ("validation_sha256", "changed"),
                             ("values", {})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                row = replay("B10-001")
                row["targets"]["0"][field] = value
                report.collect([row], *self.refs)
        with self.assertRaises(ValueError):
            report.collect([dict(self.warm, chart="other")], *self.refs)
        with self.assertRaises(ValueError):
            report.collect([self.warm], dict(self.refs[0], budget=[2, 60]), *self.refs[1:])
        self.warm["targets"]["0"]["values"]["photo"]["sensitivity"]["omit"][0]["start"] = 0
        with self.assertRaises(ValueError):
            report.collect([self.warm], *self.refs)

    def test_uncovered_and_old_crossings_stay_visible_without_counting_neutral_stops(self):
        controls = dict(
            missing=cell(chart_missing=True, chart_travel=[0., 0.]),
            weak=cell(near=True, chart_travel=[.98, .02]),
            neutral=cell(exact=True, status="neutral", travel=[0., 1.]),
            old=cell(near=True, old_limit=True, old_side="high", old_exhausted=True, problematic=True,
                     travel=[.995, .005], chart_travel=[.8, .2]))
        fit = dict(audit=dict(controls=controls, starts=[]))
        audit = report._travel([("grade", "photo", fit)])
        self.assertEqual(audit["problematic"], 1)
        self.assertEqual(audit["min_position"], .005)
        self.assertEqual(audit["under_one_percent"], 1)
        self.assertEqual(audit["old_minima"][0]["chart_travel"], .2)
        self.assertEqual(audit["uncovered"][0]["name"], "missing")
        self.assertEqual(audit["near_breakdown"]["weak"], dict(total=1, travel=0, stage_travel=0, chart_travel=1))

    def test_invalid_numerical_or_penalty_metadata_cannot_claim_a_pass(self):
        fit = self.warm["targets"]["0"]["values"]["photo"]
        rt = fit["screens"]["open_roundtrip"]
        rt["max_error"] = 2.1e-8
        with self.assertRaises(ValueError):
            report.collect([self.warm], *self.refs)
        fit["passed"] = rt["passed"] = False
        item = report.collect([self.warm], *self.refs)["models"][self.warm["code"]]
        self.assertIn("numerical checks", item["reasons"])
        fit["objective"] = fit["loss"]
        with self.assertRaises(ValueError):
            report.collect([self.warm], *self.refs)
