"""Uniform replay must preserve the photo-trained winners and the graded SDR masks."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_dataset, alt_model, alt_uniform_audit as audit
from color_tools.perceptual_grade_lut_fit import chart_weights, linear, xyz


REF = alt_model.BASELINE
ORDER = alt_model.Design(order="TWBNA")
OUTPUT = alt_model.Design.make({"output": ["power-half"]})


def describe(design):
    return {**design.fields(), "phase": "orders", "label": design.key, "photo_eligible": True,
            "diagnostic": False}


def entry(fit, holdout):
    def score(value):
        return {"loss": value**2, "mean_delta_e": value, "p95_delta_e": value}
    return {"winner": {"start": 3, "fit": score(fit), "holdout": score(holdout),
                       "screens": {"tone": {"passed": True}}}}


def residuals(path, design, rows):
    folder = path / design.key
    folder.mkdir()
    residual = np.zeros((16, 3))
    residual[:, 0] = rows
    np.save(folder / "residuals.npy", residual.reshape(4, 4, 3), allow_pickle=False)


class UniformAuditTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.source = xyz.Chart(np.tile([[-.2, .8, 3.]], (16, 1)), np.zeros(16), np.arange(16) >= 8,
                                ("chart",), 4, "test")
        self.weights = chart_weights._normalize(np.tile([1., 2., 0., 0.], 4), self.source)
        rgb = np.full((16, 3), .5)
        rgb[3::4, 1] = 1.01
        rgb[11, 0] = -.01
        self.grade = rgb @ linear.REC709_TO_XYZ_D65.T
        self.target = {"mode": "aces", "target_sha256": "grade",
                       "filter": alt_dataset.restrict(self.source, self.weights, self.grade)[1],
                       "designs": {REF.key: entry(2., 4.), ORDER.key: entry(1., 2.)}}
        self.designs = {d.key: describe(d) for d in (ORDER, REF)}
        self.mask = alt_dataset.rec709_mask(self.grade).reshape(4, 4)
        np.save(self.path / "included.npy", self.mask, allow_pickle=False)
        residuals(self.path, REF, [2., 2., 2., 50.] * 2 + [4., 4., 4., 60.] * 2)
        residuals(self.path, ORDER, [1., 1., 4., 70.] * 2 + [2., 2., 9., 80.] * 2)

    def score(self):
        return audit.score_target(self.source, self.weights, self.target, self.grade, self.path, self.designs)

    def test_uniform_pixels_and_open_output(self):
        display = self.score()
        self.assertEqual(display["coverage"]["fit"], {"retained": 6, "supported": 4})
        record = display["designs"][ORDER.key]
        self.assertEqual(record["start"], 3)
        self.assertEqual(record["photo"]["fit"]["loss"], 1.)
        self.assertEqual(record["uniform"]["fit"]["loss"], 6.)
        self.assertAlmostEqual(record["uniform"]["holdout"]["loss"], 89. / 3.)
        self.assertAlmostEqual(record["uniform"]["holdout"]["mean_delta_e"], 13. / 3.)
        self.assertEqual(record["uniform"]["holdout"]["p95_delta_e"], 9.)
        self.target["mode"] = "xyz"
        self.target.pop("filter")
        (self.path / "included.npy").unlink()
        self.target["designs"][OUTPUT.key] = entry(2., 4.)
        self.designs[OUTPUT.key] = describe(OUTPUT)
        opened = self.score()
        self.assertEqual(opened["coverage"]["fit"]["retained"], 8)
        self.assertEqual(opened["designs"][OUTPUT.key]["reused"], REF.key)
        self.assertEqual(opened["designs"][OUTPUT.key]["uniform"], opened["designs"][REF.key]["uniform"])
        self.assertEqual(opened["designs"][ORDER.key]["uniform"]["fit"]["p95_delta_e"], 70.)
        self.target["designs"][OUTPUT.key]["winner"]["start"] = 2
        with self.assertRaisesRegex(ValueError, "open winner"):
            self.score()

    def test_reject_mismatched_arrays(self):
        self.target["designs"][ORDER.key]["winner"]["fit"]["loss"] = 2.
        with self.assertRaisesRegex(ValueError, "Photo loss"):
            self.score()
        np.save(self.path / "included.npy", ~self.mask, allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "Saved mask"):
            self.score()

    def test_frozen_eligibility_and_equal_grade_weight(self):
        display = self.score()
        self.target["mode"] = "xyz"
        self.target.pop("filter")
        (self.path / "included.npy").unlink()
        opened = self.score()
        grades = {str(i): "xyz" if i < 2 else "aces" for i in range(8)}
        grades[alt_dataset.DIRECT] = "aces"
        metadata = {"designs": self.designs, "grades": grades, "choices": {"recommended": ORDER.key},
                    "search": {"starts": 8, "max_iterations": 250, "regression_limit_pct": 5.}}
        rows = [{"metadata": metadata, "name": k, "target": deepcopy(display if mode == "aces" else opened)}
                for k, mode in grades.items()]
        with self.assertRaisesRegex(ValueError, "exactly once"):
            audit.collect(rows[:-1] + [rows[0]])
        report = audit.collect(rows)
        self.assertEqual(report["choices"]["recommended"], ORDER.key)
        info = report["designs"][ORDER.key]
        self.assertTrue(info["photo_eligible"])
        self.assertFalse(info["uniform_eligible"])
        self.assertFalse(info["eligible_both"])
        self.assertTrue(report["designs"][REF.key]["eligible_both"])
        self.assertEqual(info["photo"]["holdout"]["mean_change_pct"], -75.)
        expected = 100. * ((7. * 89. / 48. + 2. * (89. + 80.**2) / (48. + 60.**2)) / 9. - 1.)
        self.assertAlmostEqual(info["uniform"]["holdout"]["mean_change_pct"], expected)
        self.assertIn("Uniform fit", audit.markdown(report))
        json.dumps(report, allow_nan=False)
