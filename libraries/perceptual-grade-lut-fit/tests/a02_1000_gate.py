"""Strict numerical gate for the standard model, independent of its adoption."""
import json
import os
from pathlib import Path
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import f9_model
from color_tools.perceptual_grade_lut_fit.a02_final import A02_FINAL
from color_tools.perceptual_grade_lut_fit.a02_highlights import CODE, ROUNDTRIP_TOLERANCE


class HighlightsGate(TestCase):
    def test_all_winners(self):
        report = json.loads(Path(os.environ["REPORT"]).read_text())
        self.assertEqual(report["design"], A02_FINAL.fields())
        self.assertEqual(report["budget"], [64, 1500])
        self.assertEqual(len(report["targets"]), 9)
        for name, row in report["targets"].items():
            active = A02_FINAL.mask(row["mode"])
            names = [n for n, enabled in zip(A02_FINAL.names(), active, strict=True) if enabled]
            for w in ("photo", "uniform"):
                with self.subTest(grade=name, objective=w):
                    fit = row["orders"][CODE][w]
                    screens = fit["screens"]
                    self.assertTrue(screens["open_roundtrip"]["analytic_inverse"])
                    self.assertEqual("output" in screens, row["mode"] == "aces")
                    for stage, check in screens.items():
                        with self.subTest(stage=stage):
                            self.assertEqual(check["tolerance"], 1.e-10 if stage == "output" else ROUNDTRIP_TOLERANCE)
                            self.assertGreater(check["chart"], 0)
                            self.assertTrue(check["passed"], check)
                            self.assertEqual(check["failures"], 0)
                            self.assertLessEqual(check["max_error"], check["tolerance"])
                    theta = f9_model.decode(np.asarray(fit["unit"]), active, A02_FINAL)
                    values = f9_model.physical(theta, A02_FINAL)
                    self.assertEqual(fit["settings"].keys(), set(names))
                    np.testing.assert_allclose(values[active], [fit["settings"][n] for n in names],
                                               atol=1.e-12, rtol=1.e-12)
        self.assertTrue(report["passed"], report["failures"])
