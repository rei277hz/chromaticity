"""Check the tracked landmarks against a new export and the actual fitted controls."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_layout, b26_frozen, b26_model, b26_spec


class FrozenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(Path(os.environ["SELECTED"]).read_text())
        cls.design = b26_frozen.design()

    def test_reproducible_landmarks(self):
        self.assertEqual(Path(b26_spec.__file__).read_bytes(), Path(os.environ["GENERATED"]).read_bytes())
        self.assertEqual(self.record["selected"], b26_spec.MODEL)
        self.assertEqual(self.record["model"], self.design.key)
        self.assertEqual(self.design.law, "precision")
        native = b25_layout.Domain(self.design).base
        expected = self.record["coordinates"]
        self.assertEqual(set(expected), {b25_layout.NAMES[i] for i in b25_layout.ACTIVE})
        self.assertEqual(len(expected), 14)
        for i in b25_layout.ACTIVE:
            self.assertAlmostEqual(native[i], expected[b25_layout.NAMES[i]]["native"], places=10)
        for key, value in self.design.fields().items():
            if key in ("locations", "saturation", "regional_peak"):
                np.testing.assert_allclose(value, self.record["design"][key], atol=1.e-11, rtol=0.)
            else:
                self.assertEqual(value, self.record["design"][key])

    def test_reproduce_physical_settings(self):
        d = self.design
        self.assertEqual(len(self.record["grades"]), 9)
        for name, row in self.record["grades"].items():
            with self.subTest(grade=name):
                mode = row["mode"]
                mask = d.mask(mode)
                np.testing.assert_allclose(b26_model.decode(d.origin, mask, d), d.reset, atol=1.e-10, rtol=0.)
                theta = b26_model.decode(np.asarray(row["unit"]), mask, d)
                physical = b26_model.controls(d, theta, mode)
                self.assertEqual(physical["output"], row["controls"]["output"])
                actual, wanted = physical["grade"], row["controls"]["grade"]
                self.assertEqual(actual.keys(), wanted.keys())
                np.testing.assert_allclose([actual[k] for k in wanted], list(wanted.values()),
                                           atol=1.e-10, rtol=1.e-12)
