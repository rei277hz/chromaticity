"""Matched references, eligibility, start sensitivity and offline artifacts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_html, control_protection as study, control_protection_html as html,
    control_protection_replay as replay, control_protection_report as report,
)
from tests.toning_example import build_report


class ProtectionReportTest(unittest.TestCase):
    def test_matched_placements_and_curves(self):
        lower = (study.TONE[0] - 1., study.TONE[1])
        original = study.Design("gaussian", 60.)
        gaussian = study.Design("gaussian", 60., "rounded", tone=lower)
        current = study.Design("current", 60., "rounded", tone=lower)
        other = study.Design("steep", 60., "rounded", tone=(lower[0] - 1., lower[1]))
        shifted = study.Design("gaussian", 70., "rounded", tone=lower)
        designs = {d.key: d for d in (original, gaussian, current, other, shifted)}
        changes = [pair for label, pairs in report.pairs(designs) if not label.startswith("Fix transition")
                   for pair in pairs]
        self.assertCountEqual(changes, [(current, gaussian), (original, gaussian)])

    def test_choice(self):
        def row(name, mean, worst, rounded=False, failed=False):
            return dict(design=name, practical=True, rounded=rounded, mean_change_pct={"holdout": mean},
                        folds=[], warp_failures=["sample"] if failed else [], cost_vs_free={"worst": worst})

        rounded = row("round", -9.11, 4., True)
        best = row("fine", -10., 3.)
        bad = row("over", -13., 5.1)
        failed = row("warp", -20., 1., failed=True)
        probe = dict(row("probe", -21., 1.), practical=False, cost_vs_free=None)
        choice = report.choose([probe, failed, bad, best, rounded])
        self.assertEqual(choice["recommended"], "round")
        self.assertEqual(choice["best_practical"], "fine")
        self.assertFalse(choice["used_minimax"])
        rounded["mean_change_pct"]["holdout"] = -9.
        self.assertEqual(report.choose([best, rounded])["recommended"], "fine")
        choice = report.choose([probe, failed, row("other", -14., 5.3), bad])
        self.assertTrue(choice["used_minimax"])
        self.assertEqual(choice["recommended"], "over")
        with self.assertRaises(ValueError):
            report.choose([probe, failed])

    def test_sensitivity(self):
        def row(i, fit, holdout):
            return {"start": i, "fit": {"loss": fit}, "holdout": {"loss": holdout, "mean_delta_e": 1.}}

        draws = [row(i, 10., 10.) for i in range(32)]
        draws[16] = row(16, 4., 2.)
        draws[20] = row(20, 3., 3.)
        grade = {"designs": {"test": {"starts": draws, "winner": draws[20]}}, "reset": row(None, 11., 1.)}
        result = report.sensitivity({"xyz": grade}, "test")
        self.assertEqual(result["wide"], 1)
        self.assertEqual(result["grades"]["xyz"]["eight_start"], 16)
        self.assertEqual(result["holdout"], 50.)
        draws.pop()
        with self.assertRaises(ValueError):
            report.sensitivity({"xyz": grade}, "test")

    def test_replay(self):
        designs = [study.BASELINE, study.Design("current", 60.), study.Design("variable", 60.),
                   study.Design("steep"), study.Design("steep", 100.)]
        with TemporaryDirectory() as folder:
            result = build_report(Path(folder), designs, study, report, {"studies": {}}, replay.diagnostics)
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["search"]["solver"], "scaled")
            self.assertEqual(result["search"]["max_iterations"], 250)
            self.assertEqual(result["search"]["curvature_samples"], 1024)
            self.assertEqual(result["search"]["refresh"], 50)
            self.assertEqual(result["search"]["placement_steps"], 350)
            self.assertEqual(result["search"]["polish_steps"], 55)
            self.assertEqual(result["search"]["termination"], {"test": 32 * len(designs)})
            self.assertEqual(result["search"]["transition"]["maximum"], 100.)
            self.assertEqual(result["search"]["previous_rows"], list(study.PREVIOUS_ROWS))
            self.assertNotEqual(result["constants"]["warp_curve"], "variable")
            for d in designs:
                entry = result["targets"]["ev0-rgc-5219"]["designs"][d.key]
                self.assertEqual(len(entry["starts"]), 32)
                winner = entry["winner"]
                self.assertTrue(winner["screen"]["passed"] and winner["warp_screen"]["passed"])
                self.assertEqual(max(t["j"] for t in winner["transition"]), 100.)
                exr = Path(folder) / "ev0-rgc-5219" / d.key / "fitted.exr"
                self.assertTrue(exr.is_file())
                self.assertEqual(np.load(exr.with_name("residuals.npy")).shape, (4, 4, 3))
            page = control_html.page(result, extra=html.explore(result))
            self.assertIn("At half influence", page)
            self.assertIn("Probe exponent", page)
            self.assertIn("Eight versus 32 starts", page)
            self.assertIn("Scaled L-BFGS · 250 steps", page)
            self.assertIn("Grades improved", page)
            self.assertIn("Holdout results by grade", page)
            self.assertIn("Loss vs free", page)
            self.assertNotIn("1,500 iterations", page)
            with self.assertRaises(ValueError):
                report.summarize(result, {d.key: d for d in designs if d != study.Design("steep")})
            entry["starts"][0]["max_iterations"] = 1500
            with self.assertRaisesRegex(ValueError, "iteration budget"):
                report.summarize(result, {d.key: d for d in designs})
