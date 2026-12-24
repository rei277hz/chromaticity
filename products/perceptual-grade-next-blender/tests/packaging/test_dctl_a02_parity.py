"""Check the numerical behavior of the DCTLs shipped alongside the extension."""

from importlib.resources import files
import json
import unittest

from tests.support import dctl


RESOURCES = files("tests.perceptual_grade_blender")


class ReleaseDCTLParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((RESOURCES / "precision.json").read_text(encoding="utf-8"))

    def test_both_editions_use_the_measured_transform(self):
        # The host compiles the English edition. The release bundle test checks
        # both archived files byte for byte against these generated sources.
        sources = RESOURCES / "dctl"
        english = (sources / dctl.filename("en")).read_text(encoding="utf-8")
        chinese = (sources / dctl.filename("zh_HANS")).read_text(encoding="utf-8")
        self.assertEqual(dctl.body(chinese), dctl.body(english))
        self.assertEqual(dctl.entry(chinese), dctl.entry(english))
        controls = dctl.controls(english)
        # The mixed AP1 grade exercises the open controls and the output limiter.
        self.assertEqual({item["name"] for item in controls}, set(self.report["controls"]["ap1"]))
        for en, zh in zip(controls, dctl.controls(chinese), strict=True):
            # Labels and translated option text are the only localized fields.
            with self.subTest(control=en["name"]):
                for control in (en, zh):
                    del control["label"]
                    if "options" in control:
                        control["options"] = control["options"][0]
                self.assertEqual(zh, en)

    def test_a02_1000_parity_and_open_round_trips(self):
        report = self.report
        self.assertEqual(report["model"], "A02-1000")
        self.assertGreaterEqual(report["samples"], 2190)
        self.assertEqual(report["xyz_relative_limit"], .001)
        self.assertEqual(report["xyz_absolute_floor"], 1.e-7)
        self.assertEqual(set(report["results"]), {
            "open", "inverse", "ap1", "rec2020", "rec709", "open_round_trip", "inverse_round_trip",
        })
        for case, result in report["results"].items():
            with self.subTest(case=case):
                self.assertEqual(result["failed_pixels"], 0, result["worst"])
                self.assertLessEqual(result["maximum_tolerance_fraction"], 1., result["worst"])
        self.assertTrue(report["passed"])
        reference = report["fp64_reference_round_trip"]
        self.assertEqual(reference["space"], "AP1")
        self.assertEqual(reference["tolerance"], 2.e-8)
        self.assertEqual(reference["failed_pixels"], 0)
        self.assertLessEqual(reference["maximum_normalized_error"], reference["tolerance"])
