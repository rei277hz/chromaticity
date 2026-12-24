"""Selection guardrails, signed recovery and complete offline quick-screen report."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_appearance as study, control_appearance_html as html, control_appearance_replay as replay,
    control_appearance_report as report, control_appearance_select as select, control_html,
)
from tests.toning_example import build_report


class ReportTest(unittest.TestCase):
    def test_guardrails(self):
        def row(name, size, change, **flags):
            data = dict(design=name, controls={"xyz": size}, mean_change_pct={"holdout": change}, practical=True,
                        regressions=[], folds=[], warp_failures=[], inverse_failures=[])
            return dict(data, **flags)

        ranking = [row("split", 63, -70., practical=False), row("fold", 60, -62., folds=["xyz"]),
                   row("warp", 60, -61., warp_failures=["xyz"]), row("inverse", 60, -60., inverse_failures=["aces"]),
                   row("bad grade", 60, -55., regressions=["xyz"]), row("full", 62, -50.),
                   row("compact", 61, -49.5), row("smallest", 60, -49.49)]
        self.assertEqual(report.choose(ranking),
                         {"best": "split", "best_eligible": "full", "recommended": "compact"})
        self.assertEqual([r["in_band"] for r in ranking], [False] * 5 + [True, True, False])
        with self.assertRaises(ValueError):
            report.choose(ranking[:5])

    def test_signed_screen(self):
        result = replay.screen(np.array([0., 1.e-8, np.nan, 1.e-7]), 3)
        self.assertEqual(result, {"max_error": 1.e-7, "nonfinite": 1, "failures": 2,
                                  "chart_failures": 1, "synthetic_failures": 1})

    def test_report(self):
        name = "ev0-rgc-5219"
        training = {d.key: {"design": d.fields(), "grades": {name: {"loss": 1., "start": None}}}
                    for d, in study.INITIAL}
        selection = select.select(training)
        designs = [d for d, in (*study.INITIAL, *select.batches(selection))]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = build_report(folder, designs, study, report, selection, replay.diagnostics)
            json.dumps(data, allow_nan=False)
            self.assertEqual(data["search"]["termination"], {"test": 160})
            self.assertEqual(data["search"]["max_iterations"], 250)
            self.assertEqual(len(data["factors"]), 25)
            self.assertEqual(len(data["omit_start_best"]), 8)
            self.assertEqual(data["designs"][data["recommended"]]["appearance_count"], 3)
            for d in designs:
                entry = data["targets"][name]["designs"][d.key]
                w = entry["winner"]
                self.assertTrue(w["inverse_screen"]["passed"])
                self.assertEqual(w["inverse_screen"]["chart"], 16)
                self.assertEqual(w["inverse_screen"]["synthetic"], 171)
                self.assertEqual(len(w["overlap"]), d.appearance_count + 1 + int(d.follow == "split"))
                self.assertTrue((folder / name / d.key / "fitted.exr").is_file())
                self.assertEqual(np.load(folder / name / d.key / "residuals.npy").shape, (4, 4, 3))
            page = control_html.page(data, extra=html.explore(data))
            for label in ("Appearance and Color Follows Contrast", "250 scaled", "response-point",
                          "Split diagnostic", "Omit one start", "Slider overlap", "P95 ΔE"):
                self.assertIn(label, page)
            mapping = {d.key: d for d in designs}
            entry["starts"][0]["max_iterations"] = 600
            with self.assertRaisesRegex(ValueError, "budget"):
                report.audit(data["targets"], mapping, selection)
            entry["starts"][0]["max_iterations"] = 250
            entry["starts"].pop()
            with self.assertRaisesRegex(ValueError, "Unmatched starts"):
                report.audit(data["targets"], mapping, selection)
