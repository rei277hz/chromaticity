import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools.perceptual_grade.reports.full_image_timing_report import (
    MODES, SIZES, SMOKE_SIZE, WORKLOADS, summarize_report, write_report,
)


def fixture(profile="smoke"):
    cases = []
    for width, height in SIZES if profile == "full" else (SMOKE_SIZE,):
        for mode in MODES:
            for workload in WORKLOADS:
                samples = []
                for index, elapsed in enumerate((5., 1., 3., 2.)):
                    value = 2 ** index * (.2 if workload == "grade" else .1)
                    rgba = [value, .25, .75, 1.]
                    samples.append({
                        "index": index, "dimensions": [width, height], "request_seconds": elapsed,
                        "evaluation_seconds": None if mode == "shader" else elapsed / 2,
                        "witnesses": [{"xy": xy, "expected": list(rgba), "observed": list(rgba)}
                                      for xy in ([2, 1], [width - 1, height - 2])],
                    })
                evidence = None
                if mode != "shader":
                    probe = 1. + 2. ** -12
                    half = struct.unpack("e", struct.pack("e", probe))[0]
                    evidence = {"device": "CPU" if mode == "cpu_full" else "GPU",
                                "precision": "AUTO" if mode == "gpu_half" else "FULL",
                                "input": probe, "observed": half if mode == "gpu_half" else probe}
                cases.append({"width": width, "height": height, "mode": mode, "workload": workload,
                              "environment": {"renderer": "Mesa llvmpipe", "blender": "5.2", "cpu": "EPYC"},
                              "space": "Linear Rec.2020", "precision_evidence": evidence,
                              "samples": samples})
    return {"schema": 1, "profile": profile, "cases": cases, "run_id": "test-run",
            "worker_image": "sha256:example", "extension_sha256": "f" * 64}


class FullImageTimingReportTests(unittest.TestCase):
    def test_complete_full_matrix_preserves_samples_and_reports_first_and_warm_separately(self):
        report = fixture("full")
        with tempfile.TemporaryDirectory() as path:
            write_report(path, report)
            saved = json.loads((Path(path) / "report.json").read_text())
            text = (Path(path) / "report.md").read_text()
        self.assertEqual(len(saved["cases"]), 40)
        self.assertEqual(len(saved["summary"]), 20)
        self.assertEqual(saved["cases"][0]["samples"], report["cases"][0]["samples"])
        self.assertEqual(saved["summary"][0]["grade"]["request"],
                         {"first_seconds": 5., "warm_median_seconds": 2.})
        self.assertIsNone(saved["summary"][0]["passthrough"]["evaluation"])
        self.assertEqual(saved["summary"][-1]["grade"]["evaluation"],
                         {"first_seconds": 2.5, "warm_median_seconds": 1.})
        self.assertIn("3840 x 2160", text)
        self.assertIn("GPU half", text)
        self.assertIn("Passthrough warm (s)", text)
        self.assertIn("Live Compositor evaluation", text)

    def test_requires_each_requested_case_once(self):
        report = fixture()
        self.assertEqual(len(summarize_report(report)), 4)
        report["cases"].append(report["cases"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_report(report)
        report["cases"].pop()
        report["profile"] = "full"
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            summarize_report(report)
        report["profile"] = "smoke"
        report["cases"].pop()
        with self.assertRaisesRegex(ValueError, "Missing"):
            summarize_report(report)

    def test_requires_four_completed_full_size_evaluations_and_finite_timings(self):
        for mutation in ({"dimensions": [1, 1]}, {"index": 1}, {"request_seconds": float("inf")},
                         {"evaluation_seconds": 6.}, {"evaluation_seconds": None}):
            with self.subTest(mutation=mutation):
                report = fixture()
                case = next(c for c in report["cases"] if c["mode"] == "cpu_full")
                case["samples"][0].update(mutation)
                with self.assertRaises(ValueError):
                    summarize_report(report)
        report = fixture()
        report["cases"][0]["samples"].pop()
        with self.assertRaisesRegex(ValueError, "three warm"):
            summarize_report(report)

    def test_rejects_stale_ungraded_and_incorrect_results(self):
        report = fixture()
        graded, direct = report["cases"][:2]
        graded["samples"][1]["witnesses"] = [
            {**witness, "observed": list(witness["observed"])}
            for witness in graded["samples"][0]["witnesses"]
        ]
        with self.assertRaisesRegex(ValueError, "cannot distinguish this sample"):
            summarize_report(report)
        for grade_sample, direct_sample in zip(graded["samples"], direct["samples"]):
            grade_sample["witnesses"] = direct_sample["witnesses"]
        with self.assertRaisesRegex(ValueError, "distinguish Grade"):
            summarize_report(report)
        graded["samples"][0]["witnesses"][0]["observed"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "expected output"):
            summarize_report(report)

    def test_effective_precision_requires_a_mode_specific_numeric_witness(self):
        for mode, wrong_mode in (("gpu_half", "gpu_full"), ("gpu_full", "gpu_half"),
                                 ("cpu_full", "gpu_half")):
            with self.subTest(mode=mode):
                report = fixture()
                case = next(c for c in report["cases"] if c["mode"] == mode)
                wrong = next(c for c in report["cases"] if c["mode"] == wrong_mode)
                case["precision_evidence"]["observed"] = wrong["precision_evidence"]["observed"]
                with self.assertRaisesRegex(ValueError, "precision witness"):
                    summarize_report(report)
                case["precision_evidence"].update(input=1., observed=1.)
                with self.assertRaisesRegex(ValueError, "distinguish half and full"):
                    summarize_report(report)

    def test_requires_the_requested_working_space_and_renderer(self):
        report = fixture()
        report["cases"][0]["space"] = "Linear Rec.709"
        with self.assertRaisesRegex(ValueError, "Linear Rec.2020"):
            summarize_report(report)
        report = fixture()
        report["cases"][0]["environment"]["renderer"] = "hardware GPU"
        with self.assertRaisesRegex(ValueError, "llvmpipe"):
            summarize_report(report)


if __name__ == "__main__":
    unittest.main()
