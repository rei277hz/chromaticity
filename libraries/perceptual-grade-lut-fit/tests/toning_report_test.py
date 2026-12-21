"""Replay an EXR through the study and check selection and reporting."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_html, control_toning_html as html, control_toning_report as report,
)
from tests.toning_example import example


class ToningReportTest(unittest.TestCase):
    def test_selection(self):
        def row(key, loss, count, eligible=True, failures=(), regressions=()):
            return {"design": key, "practical": eligible, "folds": failures, "regressions": regressions,
                    "mean_change_pct": {"holdout": loss}, "controls": {"xyz": count}}

        ranking = [row("rich", -25., 70, False), row("fold", -22., 57, failures=["a"]),
                   row("regress", -21., 59, regressions=["b"]), row("full", -20., 60),
                   row("small", -19.21, 57), row("outside", -19.19, 56)]
        self.assertEqual(report.choose(ranking), {"best": "rich", "best_practical": "full", "recommended": "small"})
        self.assertEqual([r["design"] for r in ranking if r["in_band"]], ["full", "small"])

    def test_replay(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            result = example(folder)
            json.dumps(result, allow_nan=False)
            self.assertEqual(len(list(folder.rglob("fitted.exr"))), 3)
            self.assertEqual(len(list(folder.rglob("residuals.npy"))), 3)
            for row in result["ranking"]:
                self.assertAlmostEqual(sum(g["loss_share"] for g in row["mapped"]["holdout"]["regions"]), 1.)
                self.assertAlmostEqual(sum(g["mass"] for g in row["mapped"]["fit"]["regions"]), 1.)
                self.assertFalse(row["folds"])
                self.assertIn("input_midtones_nits", row["overlap"])
            self.assertEqual(len(result["moves"]), 24)
            for move in result["moves"]:
                uniform, responsive = move["views"]
                self.assertEqual(uniform[8], responsive[8])
                self.assertEqual(uniform[-1][0], responsive[-1][0])
                self.assertNotEqual(uniform[0][0]["c"], uniform[8][0]["c"])
            for move in result["tone_moves"]:
                reset, mapped = move["views"]
                if "Contrast" in move["label"]:
                    self.assertGreater(np.ptp(reset[0][1]), .1)
                else:
                    np.testing.assert_allclose(reset[0][1], 1., atol=1.e-10)
                self.assertGreater(np.max(np.abs(np.array(mapped[0][0]) - mapped[-1][0])), .01)
            page = control_html.page(result, extra=html.explore(result))
            self.assertIn("Tone shaping and Toning", page)
            self.assertIn("Mapped holdout errors", page)
            self.assertIn("no level 6", page)
            self.assertNotIn("adaptance", page.lower())
            with self.assertRaisesRegex(ValueError, "repeated replay"):
                report.merge(result["targets"], result["targets"])
