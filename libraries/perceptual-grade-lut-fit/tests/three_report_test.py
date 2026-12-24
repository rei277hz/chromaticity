"""Eight versus three matched starts, paired layouts and variable-length curves."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_html, control_three_anchor as study, control_three_html as html,
    control_three_replay as replay, control_three_report as report,
)
from tests.toning_example import build_report


class ThreeReportTest(unittest.TestCase):
    def test_subset(self):
        def row(i, train, holdout):
            return {"start": i, "fit": {"loss": train}, "holdout": {"loss": holdout, "mean_delta_e": 1.}}

        trials = [row(i, 10. - i, 5.) for i in range(8)]
        trials[4] = row(4, 4., 2.)
        trials[7] = row(7, 3., 3.)
        d = study.BASELINE.key
        entry = {"starts": trials, "winner": trials[7]}
        t = {"reset": row(None, 12., 1.), "designs": {d: entry}}
        result = report.sensitivity({"test": t}, d)
        self.assertEqual(result["fit"]["eight_vs_three_pct"], -25.)
        self.assertEqual(result["holdout"]["eight_vs_three_pct"], 50.)
        self.assertEqual(result["wins"], [0] * 7 + [1])
        self.assertEqual(result["grades"]["test"]["three_start"], 4)
        trials.pop()
        with self.assertRaises(ValueError):
            report.sensitivity({"test": t}, d)

    def test_replay(self):
        shared = study.Design(layout="shared3", extra_tone=35., extra_toning=35.)
        designs = [study.BASELINE, study.REVISED, study.BENDS, shared, replace(shared, middle_contrast=True),
                   replace(shared, layout="toning3", extra_tone=None), replace(shared, layout="tone3", extra_toning=None)]
        with TemporaryDirectory() as path:
            result = build_report(Path(path), designs, study, report, {}, replay.diagnostics)
            json.dumps(result, allow_nan=False)
            target = result["targets"]["ev0-rgc-5219"]
            self.assertEqual(result["search"]["previous_rows"], [0, 1, 4])
            self.assertEqual(len(result["factors"]), 1)
            for d in designs:
                w = target["designs"][d.key]["winner"]
                k = w["curves"]["landmarks"]
                self.assertEqual(len(k["source_gap_ev"]), len(d.sources) - 1)
                self.assertEqual(len(k["mapped_gap_j"]), len(d.sources) - 1)
                np.testing.assert_allclose(k["actual_j"], k["nominal_j"], atol=1.e-9)
                self.assertEqual(len(w["mapped"]["holdout"]["mean_abs_weight"]), len(d.colors))
                self.assertTrue(w["screen"]["passed"])
                self.assertEqual(len(w["curves"]["a"]), 361)
                self.assertEqual(len(target["designs"][d.key]["starts"]), 8)
                self.assertTrue((Path(path) / "ev0-rgc-5219" / d.key / "fitted.exr").is_file())
            for row in result["ranking"]:
                self.assertEqual(len(row["omit_start_pct"]), 8)
                self.assertEqual(len(row["reference_holdout_pct"]), 3)
                self.assertEqual(len(row["start_comparison"]["wins"]), 8)
            page = control_html.page(result, extra=html.explore(result))
            self.assertIn("Omit 7", page)
            self.assertIn("Low midtones", page)
            self.assertIn("Shared 3 · middle tangent", page)
            self.assertNotIn("adaptance", page.lower())
