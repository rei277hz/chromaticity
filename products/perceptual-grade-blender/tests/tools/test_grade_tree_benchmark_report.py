from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from tools.perceptual_grade.reports.grade_tree_benchmark_report import (
    compare_reports,
    summarize_report,
    write_report,
)


BUCKETS = (
    "linear", "warp", "tone", "black", "toning", "warp_exposure",
    "appearance", "output", "parameter_binding_aux",
    "group_endpoints_aux", "decode_aux", "alpha_restore_aux",
)
ROLE_SIZES = {
    "parameter": (512, 1),
    "capacity": (103, 33),
}
EDITS = {"linear.exposure": 1., "tone.input_midtones_ev": 1.}
REFERENCE = {"linear.exposure": 0., "tone.input_midtones_ev": 0.}


def image_rows():
    rows = []
    for role, (width, height) in ROLE_SIZES.items():
        banks = (0, 1) if role == "parameter" else (None,)
        rows.extend({
            "role": role, "bank": bank, "width": width, "height": height,
            "channels": 4, "format": "RGBA32F", "bytes": width * height * 16,
        } for bank in banks)
    return rows


def set_parameter_bank_width(tree, width):
    byte_count = width * ROLE_SIZES["parameter"][1] * 16
    for image in tree["images"]:
        if image["role"] == "parameter":
            image["width"] = width
            image["bytes"] = byte_count
    for case in tree["cases"]:
        for sample in case["samples"]:
            role = sample["roles"]["parameter"]
            role["bytes_written"] = role["writes"] * byte_count


def role_sample(index):
    roles = {}
    for role in ROLE_SIZES:
        preparation = .01 + .001 * index
        writes = int(role == "parameter")
        size = ROLE_SIZES[role][0] * ROLE_SIZES[role][1] * 16
        roles[role] = {
            "preparation_seconds": preparation if role == "parameter" else None,
            "changed": bool(writes),
            "writes": writes,
            "write_seconds": .002 if writes else 0.,
            "pack_seconds": .003 if writes else 0.,
            "bytes_written": size * writes,
            "replaced": False,
        }
    return roles


def sample(index):
    edit = .01 + .001 * index
    preparation = .02 + .001 * index
    publication = .03 + .001 * index
    return {
        "edit_seconds": edit,
        "preparation_seconds": preparation,
        "publication_seconds": publication,
        "total_seconds": edit + preparation + publication + .004,
        "components": {"grade": .017 + index * .001,
                       "parameter_assembly": .015 + index * .001},
        "roles": role_sample(index),
    }


def make_report():
    trees = {}
    for tree_type in ("ShaderNodeTree", "CompositorNodeTree"):
        images = image_rows()
        trees[tree_type] = {
            "tree_type": tree_type,
            "node_counts": {name: index + 1 for index, name in enumerate(BUCKETS)},
            "node_total": sum(range(1, len(BUCKETS) + 1)),
            "images": images,
            "reference": dict(REFERENCE),
            "cases": [{
                "setting": setting,
                "value": value,
                "samples": [sample(index) for index in range(5)],
            } for setting, value in EDITS.items()],
        }
    return {
        "schema": 2,
        "environment": {"blender": "5.3.1", "cpu": "fixture", "worker_image": "sha256:fixture"},
        "profile": {"samples": 5, "space": "Linear Rec.709", "reference": REFERENCE,
                    "edits": EDITS},
        "trees": trees,
    }


class GradeTreeBenchmarkReportTests(unittest.TestCase):
    def test_summarizes_five_runs_by_setting_and_separates_wall_phases(self):
        report = make_report()
        summary = summarize_report(report)
        case = summary["trees"]["ShaderNodeTree"]["cases"]["linear.exposure"]
        self.assertAlmostEqual(case["p50"]["edit_seconds"], .012)
        self.assertAlmostEqual(case["p50"]["preparation_seconds"], .022)
        self.assertAlmostEqual(case["p50"]["publication_seconds"], .032)
        self.assertAlmostEqual(case["p50"]["total_seconds"], .07)
        self.assertNotEqual(case["p50"]["total_seconds"],
                            sum(case["p50"][key] for key in
                                ("edit_seconds", "preparation_seconds", "publication_seconds")))
        tree = summary["trees"]["ShaderNodeTree"]
        self.assertTrue(tree["node_budget_passed"])
        self.assertEqual(tree["node_limit_exclusive"], 1000)
        self.assertTrue(tree["bank_image_budget_passed"])
        self.assertEqual(tree["bank_image_bytes"], ROLE_SIZES["parameter"][0] * 16)
        self.assertEqual(tree["bank_image_limit_bytes"], 10 * 1024 * 1024)

    def test_node_and_parameter_bank_budgets_are_strict(self):
        report = make_report()
        tree = report["trees"]["ShaderNodeTree"]
        tree["node_counts"]["appearance"] = 1000
        tree["node_total"] = sum(tree["node_counts"].values())
        limit = 10 * 1024 * 1024
        set_parameter_bank_width(tree, limit // 16)
        measured = summarize_report(report)["trees"]["ShaderNodeTree"]
        self.assertFalse(measured["node_budget_passed"])
        self.assertFalse(measured["bank_image_budget_passed"])
        self.assertEqual(measured["bank_image_bytes"], limit)
        self.assertEqual(measured["image_bytes"], 2 * limit + 103 * 33 * 16)

    def test_stage_breakdown_and_current_baseline(self):
        report = make_report()
        summary = summarize_report(report)
        self.assertEqual(set(summary["trees"]["ShaderNodeTree"]["node_counts"]),
                         set(BUCKETS))

        with tempfile.TemporaryDirectory() as directory:
            baseline_directory = Path(directory) / "baseline"
            write_report(baseline_directory, report)
            baseline = json.loads((baseline_directory / "baseline.json").read_text())
            output_directory = Path(directory) / "candidate"
            result = write_report(output_directory, report, baseline)

        self.assertTrue(result["comparison"]["compatible"])
        shader = result["comparison"]["trees"]["ShaderNodeTree"]
        self.assertEqual(shader["new_node_buckets"], [])
        self.assertEqual(shader["new_images"], [])

    def test_reports_parameter_preparation_write_pack_bytes_and_reuse(self):
        summary = summarize_report(make_report())
        roles = summary["trees"]["ShaderNodeTree"]["cases"]["tone.input_midtones_ev"]["roles"]
        self.assertEqual(roles["capacity"]["writes"], 0)
        self.assertEqual(roles["capacity"]["reused_samples"], 5)
        self.assertEqual(roles["parameter"]["writes"], 1)
        self.assertEqual(roles["parameter"]["bytes_written"],
                         ROLE_SIZES["parameter"][0] * 16)
        self.assertEqual(summary["trees"]["ShaderNodeTree"]["image_bytes"],
                         sum(image["bytes"] for image in image_rows()))

        report = make_report()
        report["trees"]["ShaderNodeTree"]["cases"][0]["samples"][0]["roles"]["parameter"].update(
            changed=False, writes=1,
            bytes_written=ROLE_SIZES["parameter"][0] * 16,
        )
        self.assertEqual(summarize_report(report)["schema"], 2)

    def test_rejects_missing_samples_invalid_inventory_and_incomplete_settings(self):
        report = make_report()
        report["trees"]["ShaderNodeTree"]["cases"][0]["samples"].pop()
        with self.assertRaisesRegex(ValueError, "requires 5"):
            summarize_report(report)

        report = make_report()
        report["trees"]["CompositorNodeTree"]["images"][0]["bytes"] += 1
        with self.assertRaisesRegex(ValueError, "dimensions"):
            summarize_report(report)

        report = make_report()
        report["trees"]["ShaderNodeTree"]["cases"].pop()
        with self.assertRaisesRegex(ValueError, "settings"):
            summarize_report(report)

    def test_rejects_overlapping_phase_double_count(self):
        report = make_report()
        run = report["trees"]["ShaderNodeTree"]["cases"][0]["samples"][0]
        run["total_seconds"] = .02
        with self.assertRaisesRegex(ValueError, "phases exceed"):
            summarize_report(report)

    def test_compatible_comparison_reports_timing_and_structural_deltas(self):
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, make_report())
            baseline = json.loads((Path(directory) / "baseline.json").read_text())

        candidate = make_report()
        tree = candidate["trees"]["ShaderNodeTree"]
        tree["node_counts"]["tone"] += 1
        tree["node_total"] += 1
        set_parameter_bank_width(tree, ROLE_SIZES["parameter"][0] + 1)
        tree["cases"][0]["samples"][0]["total_seconds"] += .01
        comparison = compare_reports(candidate, baseline)
        self.assertTrue(comparison["compatible"], comparison["reasons"])
        self.assertEqual(comparison["trees"]["ShaderNodeTree"]["node_total"], 1)
        self.assertEqual(comparison["trees"]["ShaderNodeTree"]["image_bytes"], 32)
        case_delta = comparison["trees"]["ShaderNodeTree"]["cases"]["linear.exposure"]
        self.assertAlmostEqual(case_delta["p50"]["total_seconds"], .003)

    def test_timing_comparison_rejects_environment_and_workload_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, make_report())
            baseline = json.loads((Path(directory) / "baseline.json").read_text())
        candidate = make_report()
        candidate["environment"]["cpu"] = "different"
        old_tree = baseline["trees"]["ShaderNodeTree"]
        added_count = old_tree["node_counts"].pop("tone")
        old_tree["node_total"] -= added_count
        comparison = compare_reports(candidate, baseline)
        self.assertFalse(comparison["compatible"])
        self.assertEqual(comparison["reasons"], ["Benchmark environment differs"])
        shader = comparison["trees"]["ShaderNodeTree"]
        self.assertEqual(shader["new_node_buckets"], ["tone"])
        self.assertEqual(shader["node_counts"]["tone"], added_count)
        role = shader["cases"]["linear.exposure"]["roles"]["parameter"]
        self.assertEqual(role["writes"], 0)
        self.assertNotIn("write_seconds", role)
        self.assertEqual(shader["cases"]["linear.exposure"]["bytes_written"], 0)
        candidate["profile"]["space"] = "ACEScg"
        mismatch = compare_reports(candidate, baseline)
        self.assertEqual(mismatch["trees"]["ShaderNodeTree"]["cases"], {})

    def test_structural_deltas_are_shown_for_named_helper_roles(self):
        baseline_report = make_report()
        for tree in baseline_report["trees"].values():
            for case in tree["cases"]:
                for sample in case["samples"]:
                    sample["roles"]["parameter"].update(
                        writes=0, bytes_written=0, write_seconds=0., pack_seconds=0.,
                        changed=False,
                    )
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, baseline_report)
            baseline = json.loads((Path(directory) / "baseline.json").read_text())
        candidate = deepcopy(baseline_report)
        candidate["environment"]["blender"] = "new build"
        samples = candidate["trees"]["ShaderNodeTree"]["cases"][0]["samples"]
        width, height = ROLE_SIZES["parameter"]
        set_parameter_bank_width(candidate["trees"]["ShaderNodeTree"], width + 1)
        for sample in samples[:3]:
            sample["roles"]["parameter"].update(
                writes=1, bytes_written=(width + 1) * height * 16, write_seconds=.002,
                pack_seconds=.003, changed=True, replaced=True,
            )
        with tempfile.TemporaryDirectory() as directory:
            comparison = write_report(directory, candidate, baseline)["comparison"]
            markdown = (Path(directory) / "report.md").read_text()
        parameter_delta = comparison["trees"]["ShaderNodeTree"]["cases"]["linear.exposure"]["roles"]["parameter"]
        self.assertEqual(parameter_delta["writes"], 1)
        self.assertEqual(parameter_delta["replaced_samples"], 3)
        self.assertEqual(parameter_delta["changed_samples"], 3)
        self.assertEqual(parameter_delta["reused_samples"], -3)
        self.assertNotIn("write_seconds", parameter_delta)
        self.assertIn(f"| ShaderNodeTree | linear.exposure | parameter | +1 | +{(width + 1) * height * 16:,} "
                      "| +3 | -3 | +3 |", markdown)

    def test_report_writes_raw_data_markdown_and_compact_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            result = write_report(directory, make_report())
            output = Path(directory)
            raw = json.loads((output / "report.json").read_text())
            baseline_text = (output / "baseline.json").read_text()
            baseline = json.loads(baseline_text)
            markdown = (output / "report.md").read_text()
        self.assertIn("samples", raw["trees"]["ShaderNodeTree"]["cases"][0])
        tree_lines = baseline_text.splitlines()
        for setting in EDITS:
            self.assertEqual(sum(line.lstrip().startswith(f'"{setting}": [') for line in tree_lines), 2)
        self.assertIn("columns", baseline["trees"]["ShaderNodeTree"])
        self.assertIn("node_total", result["summary"]["ShaderNodeTree"])
        self.assertIn("Helper image", markdown)
        self.assertIn("Total p50", markdown)


if __name__ == "__main__":
    unittest.main()
