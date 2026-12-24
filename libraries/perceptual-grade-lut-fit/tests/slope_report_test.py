"""Eligibility, the relative 1% rule and a complete small offline slope report."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_html, control_slope as study, control_slope_html as html, control_slope_replay as replay,
    control_slope_report as report, control_slope_select as select,
)
from tests.toning_example import build_report


class SlopeReportTest(unittest.TestCase):
    def test_current_preference_only_within_one_percent(self):
        def row(name, b, change):
            return dict(design=name, slope_shape=b, mean_change_pct={"holdout": change},
                        folds=[], warp_failures=[], inverse_failures=[])

        bad = dict(row("failed", 2., -55.), inverse_failures=["xyz"])
        best = row("gentle", .5, -50.)
        current = row("current", 1., -49.5)
        ranking = [bad, best, current, row("reference", 1., 0.)]
        self.assertEqual(report.choose(ranking),
                         {"best": "failed", "best_eligible": "gentle", "recommended": "current"})
        self.assertEqual([r["in_band"] for r in ranking], [False, True, True, False])
        current["mean_change_pct"]["holdout"] = -49.49
        self.assertEqual(report.choose(ranking)["recommended"], "gentle")
        best["warp_failures"] = ["xyz"]
        self.assertEqual(report.choose(ranking)["recommended"], "current")
        current["folds"] = ["xyz"]
        with self.assertRaises(ValueError):
            report.choose(ranking[:-1])

    def test_screen(self):
        for shape in study.SHAPES:
            d = study.design(shape, 65.)
            inside = replay.screen(np.array([[1., 50., 1.]]), np.array([3., .75, .7]), d)
            self.assertTrue(inside["passed"])
            self.assertEqual(inside["chart"], 1)
            self.assertGreater(inside["synthetic"], 100)
            bad = replay.screen(np.array([[1., np.nan, 0.]]), np.array([3., .75, .7]), d)
            self.assertEqual(bad["nonfinite"], 1)
            self.assertFalse(bad["passed"])

    def test_report(self):
        base = study.BASELINE
        training = {base.key: {"design": base.fields(), "grades": {"ev0-rgc-5219": {}}}}
        starts = select.knots(select.seeds(), None)[0]
        selection = select.select(training, [
            dict(seed=i, initial=a, transition=join, shape=shape, ratio=1., grades=[1.], iterations=1, stop="test")
            for shape, join in zip(study.SHAPES, (79., 65.2, 48.), strict=True) for i, a in enumerate(starts)])
        designs = [base, study.design("gentle", 80.), study.design("strong", 50.)]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = build_report(folder, designs, study, report, selection, replay.diagnostics)
            json.dumps(data, allow_nan=False)
            self.assertEqual(data["search"]["termination"], {"test": 192})
            self.assertEqual(data["search"]["placement_termination"], {"test": 192})
            self.assertEqual(data["recommended"], base.key)
            self.assertEqual([p["rounded"] for p in data["placements"]], [80., 65., 50.])
            for d in designs:
                w = data["targets"]["ev0-rgc-5219"]["designs"][d.key]["winner"]
                self.assertTrue(w["inverse_screen"]["passed"])
                self.assertEqual(w["inverse_screen"]["chart"], 16)
                self.assertNotIn("transition", w)
                self.assertTrue((folder / "ev0-rgc-5219" / d.key / "fitted.exr").is_file())
                self.assertEqual(np.load(folder / "ev0-rgc-5219" / d.key / "residuals.npy").shape, (4, 4, 3))
            page = control_html.page(data, extra=html.explore(data))
            for label in ("32 versus 64 starts", "600 steps maximum", "slope-response", "Compression Slope",
                          "Square roots", "P95 ΔE", "Reference · 65"):
                self.assertIn(label, page)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                report.summarize(data, {d.key: d for d in designs[:-1]})
            selection["studies"][0]["winner"] = 63
            with self.assertRaisesRegex(ValueError, "Placement winners"):
                report.summarize(data, {d.key: d for d in designs})
