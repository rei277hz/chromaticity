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
    "stage_1_linear", "stage_2_tone", "stage_3_color", "parameter_binding_aux",
    "group_endpoints_aux", "output_projection_guard_aux", "alpha_restore_aux",
    "scope_plot_support_aux",
)
ROLE_SIZES = {
    "parameter": (512, 1),
    "web": (8193, 32),
    "web_toe": (1537, 1),
    "adaptance": (8193, 8),
    "boundary_seed": (2, 2),
    "adaptance_inverse": (257, 257),
}
EDITS = {"linear.exposure": 1., "tone.fit": 1.}
REFERENCE = {"linear.exposure": 0., "tone.fit": 0.}


def image_rows():
    rows = []
    for role, (width, height) in ROLE_SIZES.items():
        banks = (None,) if role in {"boundary_seed", "adaptance_inverse"} else (0, 1)
        rows.extend({
            "role": role, "bank": bank, "width": width, "height": height,
            "channels": 4, "format": "RGBA32F", "bytes": width * height * 16,
        } for bank in banks)
    return rows


def role_sample(index):
    roles = {}
    for role in ROLE_SIZES:
        preparation = None if role == "boundary_seed" and index == 1 else .01 + .001 * index
        if role == "adaptance_inverse":
            preparation = None
        writes = int(role in ("parameter", "boundary_seed"))
        size = ROLE_SIZES[role][0] * ROLE_SIZES[role][1] * 16
        roles[role] = {
            "preparation_seconds": preparation,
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
        "components": {"linear": .017 + index * .001, "tone": .015 + index * .001},
        "roles": role_sample(index),
    }


def make_report():
    trees = {}
    for tree_type in ("ShaderNodeTree", "CompositorNodeTree"):
        images = image_rows()
        sample_roles = role_sample
        if tree_type == "CompositorNodeTree":
            images = [image for image in images if image["role"] != "adaptance_inverse"]
            sample_roles = lambda index: {
                role: value for role, value in role_sample(index).items()
                if role != "adaptance_inverse"
            }
        trees[tree_type] = {
            "tree_type": tree_type,
            "node_counts": {name: index + 1 for index, name in enumerate(BUCKETS)},
            "node_total": sum(range(1, len(BUCKETS) + 1)),
            "images": images,
            "reference": dict(REFERENCE),
            "cases": [{
                "setting": setting,
                "value": value,
                "samples": [dict(sample(index), roles=sample_roles(index)) for index in range(5)],
            } for setting, value in EDITS.items()],
        }
    return {
        "schema": 1,
        "environment": {"blender": "5.3.0", "cpu": "fixture", "worker_image": "sha256:fixture"},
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
        self.assertEqual(tree["bank_image_bytes"], sum(
            ROLE_SIZES[role][0] * ROLE_SIZES[role][1] * 16
            for role in ("parameter", "web", "web_toe", "adaptance")))
        self.assertEqual(tree["bank_image_limit_bytes"], 10 * 1024 * 1024)

    def test_node_and_mutable_bank_budgets_are_strict_and_exclude_boundary(self):
        report = make_report()
        tree = report["trees"]["ShaderNodeTree"]
        tree["node_counts"]["stage_3_color"] = 1000
        tree["node_total"] = sum(tree["node_counts"].values())
        for image in tree["images"]:
            if image["role"] == "web":
                image["width"] = 32769
                image["bytes"] = image["width"] * image["height"] * 16
        measured = summarize_report(report)["trees"]["ShaderNodeTree"]
        self.assertFalse(measured["node_budget_passed"])
        self.assertFalse(measured["bank_image_budget_passed"])
        self.assertEqual(measured["bank_image_bytes"], sum(
            sum(image["bytes"] for image in tree["images"]
                if image["role"] == role and image["bank"] == 0)
            for role in ("parameter", "web", "web_toe", "adaptance")))

    def test_stage_3_color_component_breakdown_and_legacy_baseline(self):
        report = make_report()
        expected = {
            "web": 1, "adaptance": 1, "scale": 0,
            "chart_state": 0, "hk_repair": 1, "remaining_color": 0,
        }
        for tree in report["trees"].values():
            tree["node_components"] = dict(expected)

        summary = summarize_report(report)
        self.assertEqual(summary["trees"]["ShaderNodeTree"]["node_components"], expected)

        invalid = make_report()
        invalid["trees"]["ShaderNodeTree"]["node_components"] = dict(expected)
        invalid["trees"]["ShaderNodeTree"]["node_components"]["web"] = 2
        with self.assertRaisesRegex(ValueError, "detail does not match"):
            summarize_report(invalid)

        with tempfile.TemporaryDirectory() as directory:
            baseline_directory = Path(directory) / "baseline"
            legacy_report = make_report()
            for tree in legacy_report["trees"].values():
                tree["images"] = [image for image in tree["images"]
                                  if image["role"] != "adaptance_inverse"]
                for case in tree["cases"]:
                    for run in case["samples"]:
                        del run["roles"]["adaptance_inverse"]
            write_report(baseline_directory, legacy_report)
            baseline = json.loads((baseline_directory / "baseline.json").read_text())
            output_directory = Path(directory) / "candidate"
            result = write_report(output_directory, report, baseline)
            markdown = (output_directory / "report.md").read_text()

        self.assertTrue(result["comparison"]["compatible"])
        shader = result["comparison"]["trees"]["ShaderNodeTree"]
        self.assertEqual(shader["new_node_components"], sorted(expected))
        self.assertEqual(shader["node_components"], expected)
        self.assertEqual(shader["new_images"], ["adaptance_inverse:None"])
        self.assertIn("| Stage 3 Color detail | Count |", markdown)
        self.assertIn("| **Stage 3 Color total** | **3** |", markdown)

    def test_reports_role_preparation_write_pack_bytes_and_reuse(self):
        summary = summarize_report(make_report())
        roles = summary["trees"]["ShaderNodeTree"]["cases"]["tone.fit"]["roles"]
        self.assertEqual(roles["boundary_seed"]["preparation_samples"], 4)
        self.assertEqual(roles["adaptance_inverse"]["preparation_samples"], 0)
        self.assertIsNone(roles["adaptance_inverse"]["preparation_seconds"])
        self.assertEqual(roles["adaptance_inverse"]["reused_samples"], 5)
        self.assertEqual(roles["parameter"]["writes"], 1)
        self.assertEqual(roles["parameter"]["bytes_written"],
                         ROLE_SIZES["parameter"][0] * 16)
        self.assertEqual(roles["web"]["reused_samples"], 5)
        self.assertEqual(summary["trees"]["ShaderNodeTree"]["image_bytes"],
                         sum(image["bytes"] for image in image_rows()))

        report = make_report()
        report["trees"]["ShaderNodeTree"]["cases"][0]["samples"][0]["roles"]["parameter"].update(
            changed=False, writes=1,
            bytes_written=ROLE_SIZES["parameter"][0] * 16,
        )
        self.assertEqual(summarize_report(report)["schema"], 1)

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
        tree["node_counts"]["stage_2_tone"] += 1
        tree["node_total"] += 1
        for row in tree["images"]:
            if row["role"] == "web":
                row["height"] += 1
                row["bytes"] += row["width"] * 16
        tree["cases"][0]["samples"][0]["total_seconds"] += .01
        comparison = compare_reports(candidate, baseline)
        self.assertTrue(comparison["compatible"], comparison["reasons"])
        self.assertEqual(comparison["trees"]["ShaderNodeTree"]["node_total"], 1)
        self.assertEqual(comparison["trees"]["ShaderNodeTree"]["image_bytes"], 8193 * 32)
        case_delta = comparison["trees"]["ShaderNodeTree"]["cases"]["linear.exposure"]
        self.assertAlmostEqual(case_delta["p50"]["total_seconds"], .003)

    def test_timing_comparison_rejects_environment_and_workload_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, make_report())
            baseline = json.loads((Path(directory) / "baseline.json").read_text())
        candidate = make_report()
        candidate["environment"]["cpu"] = "different"
        old_tree = baseline["trees"]["ShaderNodeTree"]
        added_count = old_tree["node_counts"].pop("stage_2_tone")
        old_tree["node_total"] -= added_count
        comparison = compare_reports(candidate, baseline)
        self.assertFalse(comparison["compatible"])
        self.assertEqual(comparison["reasons"], ["Benchmark environment differs"])
        shader = comparison["trees"]["ShaderNodeTree"]
        self.assertEqual(shader["new_node_buckets"], ["stage_2_tone"])
        self.assertEqual(shader["node_counts"]["stage_2_tone"], added_count)
        role = shader["cases"]["linear.exposure"]["roles"]["parameter"]
        self.assertEqual(role["writes"], 0)
        self.assertNotIn("write_seconds", role)
        self.assertEqual(shader["cases"]["linear.exposure"]["bytes_written"], 0)
        candidate["profile"]["space"] = "ACEScg"
        mismatch = compare_reports(candidate, baseline)
        self.assertEqual(mismatch["trees"]["ShaderNodeTree"]["cases"], {})

    def test_structural_deltas_are_shown_for_named_helper_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, make_report())
            baseline = json.loads((Path(directory) / "baseline.json").read_text())
        candidate = make_report()
        candidate["environment"]["blender"] = "new build"
        samples = candidate["trees"]["ShaderNodeTree"]["cases"][0]["samples"]
        width, height = ROLE_SIZES["web"]
        for sample in samples[:3]:
            sample["roles"]["web"].update(
                writes=1, bytes_written=width * height * 16, write_seconds=.002,
                pack_seconds=.003, changed=True, replaced=True,
            )
        toe_width, toe_height = ROLE_SIZES["web_toe"]
        samples[0]["roles"]["web_toe"].update(
            writes=1, bytes_written=toe_width * toe_height * 16, write_seconds=.002,
            pack_seconds=.003,
        )
        with tempfile.TemporaryDirectory() as directory:
            comparison = write_report(directory, candidate, baseline)["comparison"]
            markdown = (Path(directory) / "report.md").read_text()
        web_delta = comparison["trees"]["ShaderNodeTree"]["cases"]["linear.exposure"]["roles"]["web"]
        self.assertEqual(web_delta["writes"], 1)
        self.assertEqual(web_delta["replaced_samples"], 3)
        self.assertEqual(web_delta["changed_samples"], 3)
        self.assertEqual(web_delta["reused_samples"], -3)
        self.assertNotIn("write_seconds", web_delta)
        self.assertIn(f"| ShaderNodeTree | linear.exposure | web | +1 | +{width * height * 16:,} "
                      "| +3 | -3 | +3 |", markdown)
        toe_delta = comparison["trees"]["ShaderNodeTree"]["cases"]["linear.exposure"]["roles"]["web_toe"]
        self.assertEqual(toe_delta["writes"], 0)
        self.assertEqual(toe_delta["bytes_written"], 0)
        self.assertEqual(toe_delta["reused_samples"], -1)
        self.assertIn("| ShaderNodeTree | linear.exposure | web_toe | +0 | +0 | +0 | -1 | +0 |", markdown)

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
