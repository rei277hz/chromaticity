"""Cross-check the historical +2.5 EV A02 and its 18 fits against the completed study."""
import json
import os
from pathlib import Path
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import f9_model
from color_tools.perceptual_grade_lut_fit.a02_model import A02


class A02FinalTest(TestCase):
    def test_frozen_design_and_grade_settings(self):
        selected = json.loads(Path(os.environ["SELECTED"]).read_text())
        report = json.loads(Path(os.environ["REPORT"]).read_text())
        code = selected["code"]
        self.assertEqual(report["recommendations"]["retained"], code)
        self.assertEqual(code, "A02")
        self.assertEqual(selected["grid"]["tone_peak"], 2.5)
        self.assertEqual(selected["grid"]["toning_highlights"], 2.5)
        self.assertEqual(report["designs"][code], A02.fields())
        self.assertEqual(selected["design"], A02.fields())
        row = next(r for r in report["ranking"] if r["code"] == code)
        self.assertTrue(row["safe"])
        self.assertIn(row["kind"], ("incumbent", "variant"))
        self.assertEqual(row["eligible"], selected["eligible"])
        self.assertEqual(row["failures"], selected["failures"])
        self.assertEqual(len(report["targets"]), 9)
        for key in ("units", "grade_settings"):
            self.assertEqual(selected[key].keys(), report["targets"].keys())
        for name, target in report["targets"].items():
            active = A02.mask(target["mode"])
            self.assertEqual(int(active.sum()), 62 if target["mode"] == "xyz" else 66)
            for weight in ("photo", "uniform"):
                with self.subTest(grade=name, objective=weight):
                    record = target["orders"][code][weight]
                    self.assertTrue(record["passed"])
                    unit = selected["units"][name][weight]
                    self.assertEqual(unit, record["unit"])
                    slider = selected["grade_settings"][name][weight]
                    self.assertEqual(slider, record["settings"])
                    theta = f9_model.decode(np.asarray(unit), active, A02)
                    values = f9_model.physical(theta, A02)
                    keys = [k for k, enabled in zip(A02.names(), active, strict=True) if enabled]
                    self.assertEqual(set(keys), slider.keys())
                    np.testing.assert_allclose(values[active], [slider[k] for k in keys], atol=1.e-12, rtol=1.e-12)
