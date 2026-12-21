"""Reference inclusion, matched subset selection and offline refinement replay."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_html, control_refinement as study, control_refinement_html as html,
    control_refinement_replay as replay, control_refinement_report as report,
    control_refinement_select as select,
)
from tests.toning_example import build_report


class RefinementReportTest(unittest.TestCase):
    def test_choice(self):
        def row(name, mean):
            return dict(design=name, mean_change_pct={"holdout": mean}, folds=[], warp_failures=[])

        base = row(study.BASELINE.key, 0.)
        best = row("best", -.5)
        other = row("other", .6)
        bad = dict(row("bad", -5.), folds=["bad"])
        ranked = [bad, best, base, other]
        self.assertEqual(report.choose(ranked)["recommended"], "best")
        self.assertEqual([r["in_band"] for r in ranked], [False, True, True, False])
        best["warp_failures"] = ["bad"]
        self.assertEqual(report.choose(ranked)["recommended"], study.BASELINE.key)
        with self.assertRaises(ValueError):
            report.choose([bad, best])

    def test_subset(self):
        def record(i, loss, holdout):
            return dict(start=i, fit={"loss": loss}, holdout={"loss": holdout, "mean_delta_e": 1.})

        starts = [record(i, 9., 9.) for i in range(64)]
        starts[19] = record(19, 2., 4.)
        starts[54] = record(54, 1., 3.)
        target = {"reset": record(None, 5., 2.), "designs": {"d": {"starts": starts, "winner": starts[54]}}}
        result = report.previous.sensitivity({"test": target}, "d", count=64, subset=range(32), prefix="previous")
        self.assertEqual(result["grades"]["test"]["previous_start"], 19)
        self.assertEqual((result["local"], result["wide"]), (1, 0))
        self.assertEqual(result["holdout"], -25.)

    def test_replay(self):
        training = {study.BASELINE.key: {"grades": {"ev0-rgc-5219": {}}}}
        levels = tuple(select.model.neutral(203. * np.exp2([-8.4, -2.52])))
        exact = [replace(study.BASELINE, grid="continuous", transition=j, tone=levels) for j in study.TRANSITIONS]
        selection = select.select(training, [
            dict(seed=i, design=d.fields(), ratio=1., grades=[1.], iterations=1)
            for d in exact for i in range(select.SEEDS)])
        designs = [study.BASELINE, *(select.nearest(d) for d in exact)]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = build_report(folder, designs, study, report, selection, replay.diagnostics)
            json.dumps(data, allow_nan=False)
            self.assertEqual(data["search"]["max_iterations"], 600)
            self.assertEqual(data["search"]["termination"], {"test": 256})
            self.assertEqual(len(data["search"]["local_rows"]), 48)
            self.assertEqual(len(data["placements"]), 3)
            self.assertEqual(data["constants"]["warp_curve"], "current")
            for record in data["placements"]:
                self.assertAlmostEqual(record["continuous"]["tone_ev"][0], -8.4)
                self.assertAlmostEqual(record["rounded"]["tone_ev"][0], -8.5)
            for d in designs:
                entry = data["targets"]["ev0-rgc-5219"]["designs"][d.key]
                self.assertEqual(len(entry["starts"]), 64)
                self.assertEqual([s["j"] for s in entry["winner"]["transition"]], list(study.TRANSITIONS))
                self.assertTrue((folder / "ev0-rgc-5219" / d.key / "fitted.exr").is_file())
                self.assertEqual(np.load(folder / "ev0-rgc-5219" / d.key / "residuals.npy").shape, (4, 4, 3))
            page = control_html.page(data, extra=html.explore(data))
            for label in ("32 versus 64 starts", "600 steps maximum", "nearest half stops", "Reference · 60"):
                self.assertIn(label, page)
            mapping = {d.key: d for d in designs}
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                report.summarize(data, {d.key: d for d in designs[:-1]})
            entry["starts"][0]["max_iterations"] = 250
            with self.assertRaisesRegex(ValueError, "iteration budget"):
                report.summarize(data, mapping)
            selection["studies"][0]["winner"] = 63
            with self.assertRaisesRegex(ValueError, "Placement winners"):
                report.summarize(data, mapping)
