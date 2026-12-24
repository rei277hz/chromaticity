"""Uniform preference, fixed bins and the offline hue-placement report."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_html, control_hue as study, control_hue_html as html, control_hue_replay as replay,
    control_hue_report as report, control_hue_select as select, warp,
)
from tests.toning_example import build_report


class HueReportTest(unittest.TestCase):
    def test_preference(self):
        def row(d, delta):
            return dict(design=d.key, practical=True, mean_change_pct={"holdout": delta},
                        regressions=[], folds=[], inverse_failures=[], warp_failures=[])

        rotated = study.UNIFORM[0]
        mapping = {d.key: d for d in (study.BASELINE, rotated, study.WARM, study.BLUE)}
        rows = [row(study.WARM, -12.), row(study.BLUE, -3.), row(rotated, -2.04), row(study.BASELINE, 0.)]
        rows[0]["regressions"] = ["xyz"]
        choose = lambda: report.choose(rows, mapping)
        self.assertEqual(choose()["best"], study.WARM.key)
        self.assertEqual(choose()["best_eligible"], study.BLUE.key)
        self.assertEqual(choose()["recommended"], rotated.key)
        rows[2]["mean_change_pct"]["holdout"] = -2.02
        self.assertEqual(choose()["recommended"], study.BLUE.key)
        rows[1]["mean_change_pct"]["holdout"] = -.9
        rows[2]["mean_change_pct"]["holdout"] = -.7
        self.assertEqual(choose()["recommended"], study.BASELINE.key)
        rows[1]["warp_failures"] = ["xyz"]
        self.assertIsNone(choose()["best_uneven"])
        rows[2]["inverse_failures"] = ["abc"]
        self.assertIsNone(choose()["best_rotation"])

    def test_wrap_screen(self):
        for d in (study.WARM, study.BLUE, study.Design((33.415, 111., 159., 198., 252.9, 328.2))):
            values = warp.DEFAULTS.copy()
            values[2:-1:5] = [160., 169., 178., -179., -171., -177.]
            screen, hue = replay.inspect(values, d)
            self.assertTrue(screen["passed"])
            np.testing.assert_allclose(hue["destinations"], (d.angles + values[2:-1:5]) % 360., atol=1.e-10)
            self.assertAlmostEqual(hue["shift"][0], hue["shift"][-1])
            values[2:-1:5] = [0., 170., 0., 0., 0., 0.]
            self.assertFalse(replay.inspect(values, d)[0]["passed"])

    def test_report(self):
        name = "ev0-rgc-5219"
        training = {d.key: {"design": d.fields(), "grades": {name: {"loss": 1., "start": None}}}
                    for d, in study.INITIAL}
        records = [{"seed": d.key, "ratio": 1., "grades": [1.], "iterations": 12, "stop": "test",
                    "design": {"angles": [26.123456789 + i, 85., 140.5, 210., 276., 340.]}}
                   for i, d in enumerate(select.seeds(training))]
        selection = select.select(training, records)
        designs = [d for d, in (*study.INITIAL, *select.batches(selection))]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            data = build_report(directory, designs, study, report, selection, replay.diagnostics,
                                hue_step=replay.HUE_STEP)
            json.dumps(data, allow_nan=False)
            self.assertEqual(data["recommended"], study.BASELINE.key)
            self.assertEqual(data["search"]["termination"], {"test": 144})
            self.assertEqual(len(data["ranking"]), 18)
            self.assertEqual(len(data["hue_bands"]), 24)
            self.assertEqual(data["search"]["fixed"]["compression_strength_max"], 8.)
            for d in designs:
                w = data["targets"][name]["designs"][d.key]["winner"]
                self.assertTrue(w["inverse_screen"]["passed"] and w["warp_screen"]["passed"])
                self.assertIn("warp_radial_hue_offset_red", w["settings"])
                self.assertEqual(len(w["hue"]["shift"]), 361)
                self.assertTrue((directory / name / d.key / "fitted.exr").is_file())
            page = control_html.page(data, extra=html.explore(data))
            for title in ("Warp hue anchor placement", "hue-wheel", "hue-map", "hue-errors", "Learned 1",
                          "26.123456789", "Continuous placement", "Original", "Hue 15–30°", "Blue focus"):
                self.assertIn(title, page)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                report.summarize(data, {d.key: d for d in designs[1:]})
