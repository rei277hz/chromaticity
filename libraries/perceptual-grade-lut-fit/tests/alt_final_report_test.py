"""Match source, target, design and settings before comparing finalists."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from color_tools.perceptual_grade_lut_fit import alt_final_report as study, alt_model


class FinalReportTest(unittest.TestCase):
    def test_uniform_match(self):
        design = alt_model.BASELINE
        with TemporaryDirectory() as folder:
            grade = Path(folder) / "test.exr"
            grade.write_bytes(b"target")
            trial = {"grade": "test", "target": sha256(b"target").hexdigest(), "design": design.fields(),
                     "mode": "aces", "chart": "source", "start": None, "theta": design.reset.tolist(),
                     "starts": [{"start": i} for i in range(alt_model.REFINE_STARTS)]}
            start, theta = study.uniform_settings(trial, design, "aces", "source", grade)
            self.assertIsNone(start)
            self.assertEqual(theta.tolist(), trial["theta"])
            for changes in ({"target": "old"}, {"design": {}}, {"chart": "other"}, {"mode": "xyz"},
                            {"theta": [1.]}, {"starts": trial["starts"][1:]}):
                with self.assertRaises(ValueError):
                    study.uniform_settings({**trial, **changes}, design, "aces", "source", grade)

    def test_match_results(self):
        metrics = {"loss": 2., "mean_delta_e": 1., "p95_delta_e": 3.}
        cells = dict.fromkeys(("photo", "uniform"), metrics)
        outcomes = dict.fromkeys(("photo", "uniform"), dict(passed=True, fit=cells, holdout=cells, validation=cells))
        targets = {str(i): {"mode": "xyz" if i < 2 else "aces", "values": outcomes} for i in range(9)}
        first = {"batch": 0, "chart": "train", "validation_chart": "validation",
                 "design": {"key": "reference"}, "targets": targets}
        second = {**first, "batch": 1, "design": {"key": "output", "order": "WTBNA", "groups": {"output": []}},
                  "targets": {**targets, "0": None, "1": None}}
        report = study.collect([first, second, None])
        self.assertEqual(report["targets"]["0"]["orders"]["F2"], outcomes)
        self.assertEqual(report["alternatives"]["robust"], 1)
        for changes in ({"batch": 0}, {"chart": "other"}, {"validation_chart": "train"},
                        {"targets": {**targets, "3": None}}, {"targets": {}}):
            with self.assertRaises(ValueError):
                study.collect([first, {**second, **changes}])
