"""Tests for per-hue saturation-slider response curves."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import OpenEXR
import numpy as np

import saturation_response
from color_tools.color_core import linear


CONTROL_VALUES = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)


def _write_series(directory, baseline, variants=None, *, dimension_mismatch=None):
    directory.mkdir()
    variants = variants or {}
    entries = []
    for index, control in enumerate(CONTROL_VALUES):
        filename = f"setting-{index}.exr"
        xyz = variants.get(control, baseline)
        if dimension_mismatch == control:
            xyz = xyz[:-1]
        channels = {
            name: np.ascontiguousarray(xyz[..., channel], dtype=np.float32)
            for channel, name in enumerate("RGB")
        }
        header = {
            "compression": OpenEXR.ZIP_COMPRESSION,
            "colorSpace": "Linear CIE XYZ D65",
        }
        with OpenEXR.File(header, channels) as image:
            image.write(str(directory / filename))
        entries.append({"value": control, "file": filename})
    catalog = {
        "dataset_name": "Synthetic saturation response",
        "control_name": "Saturation",
        "baseline_value": 0,
        "input_encoding": "Linear CIE XYZ D65",
        "viewing_reference_nits": 203,
        "images": entries,
    }
    (directory / "metadata.json").write_text(json.dumps(catalog), encoding="utf-8")


class SaturationResponseTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    @staticmethod
    def _baseline_features():
        hue = np.repeat((np.arange(24) + 0.5) * 15.0, 32)
        saturation = np.tile(np.linspace(0.1, 3.2, 32), 24)
        lightness = 10.0 + 15.0 * saturation
        return {"hue": hue, "saturation": saturation, "lightness": lightness}

    def test_hue_sectors_and_curves_use_paired_baseline_coordinates(self):
        baseline = self._baseline_features()
        hue_bins, saturation_bins, order, offsets, eligible = saturation_response._baseline_groups(
            baseline
        )
        self.assertEqual(eligible, 24 * 32)
        self.assertEqual(len(hue_bins), 24)
        self.assertEqual(len(saturation_bins), 24 * 16)
        self.assertTrue(all(row["baseline_count"] == 2 for row in saturation_bins))

        destination_saturation = baseline["saturation"] * 0.7
        destination_lightness = baseline["lightness"] + 4.0
        saturation_rows, lightness_rows = saturation_response._curve_rows(
            1.0, baseline, destination_lightness, destination_saturation,
            saturation_bins, order, offsets,
        )
        self.assertEqual(len(saturation_rows), 24 * 16)
        self.assertEqual(len(lightness_rows), 24 * 16)
        for saturation_row, lightness_row, source_bin in zip(
                saturation_rows, lightness_rows, saturation_bins):
            self.assertEqual(saturation_row["hue_bin"], source_bin["hue_bin"])
            self.assertAlmostEqual(
                saturation_row["destination_saturation_median"],
                source_bin["median"] * 0.7,
            )
            self.assertAlmostEqual(lightness_row["delta_ja_median"], 4.0)

        base_saturation_rows, base_lightness_rows = saturation_response._curve_rows(
            0.0, baseline, baseline["lightness"], baseline["saturation"],
            saturation_bins, order, offsets,
        )
        for row, source_bin in zip(base_saturation_rows, saturation_bins):
            self.assertAlmostEqual(row["destination_saturation_median"], source_bin["median"])
        self.assertTrue(all(row["delta_ja_median"] == 0.0 for row in base_lightness_rows))

    def test_hue_shift_groups_filter_baseline_and_use_wrap_aware_deltas(self):
        lightness = np.repeat(np.arange(10.0, 190.0, 20.0), 24)
        hue = np.tile((np.arange(24) + 0.5) * 15.0, 9)
        chroma = np.full(lightness.size, 2.0)
        lightness[0] = -1.0
        lightness[1] = 201.0
        chroma[2] = 0.9
        hue[3] = np.nan
        hue[23] = 359.0
        baseline = {"lightness": lightness, "chroma": chroma, "hue": hue}

        ja_bins, hue_bins, order, offsets, eligible = (
            saturation_response._baseline_hue_shift_groups(baseline)
        )
        self.assertEqual(eligible, lightness.size - 4)
        self.assertEqual(len(ja_bins), 9)
        self.assertEqual(len(hue_bins), 24)
        self.assertEqual(sum(item["count"] for item in ja_bins), eligible)
        self.assertTrue(all(
            ja_bins[index]["maximum"] <= ja_bins[index + 1]["minimum"]
            for index in range(8)
            if ja_bins[index]["count"] and ja_bins[index + 1]["count"]
        ))

        destination_hue = (hue + 2.0) % 360.0
        destination_hue[24 + 1] = np.nan
        rows = saturation_response._hue_shift_rows(
            1.0, hue, destination_hue, ja_bins, hue_bins, order, offsets
        )
        self.assertEqual(len(rows), 9 * 24)
        wrap_row = next(row for row in rows if row["ja_bin"] == 0 and row["hue_bin"] == 23)
        self.assertAlmostEqual(wrap_row["delta_hue_median"], 2.0)
        baseline_rows = saturation_response._hue_shift_rows(
            0.0, hue, hue, ja_bins, hue_bins, order, offsets
        )
        self.assertTrue(all(row["delta_hue_median"] == 0.0 for row in baseline_rows
                            if row["valid_pair_count"]))

    def test_tied_lightness_values_keep_all_nine_slice_slots(self):
        baseline = {
            "lightness": np.full(24, 100.0),
            "chroma": np.full(24, 2.0),
            "hue": (np.arange(24) + 0.5) * 15.0,
        }
        ja_bins, hue_bins, order, offsets, eligible = (
            saturation_response._baseline_hue_shift_groups(baseline)
        )
        self.assertEqual(eligible, 24)
        self.assertEqual(len(ja_bins), 9)
        self.assertEqual(ja_bins[0]["count"], 24)
        self.assertTrue(all(item["count"] == 0 for item in ja_bins[1:]))

        rows = saturation_response._hue_shift_rows(
            0.0, baseline["hue"], baseline["hue"], ja_bins, hue_bins, order, offsets
        )
        self.assertEqual(len(rows), 9 * 24)
        self.assertTrue(all(row["valid_pair_count"] == 0 for row in rows[24:]))

    def test_analysis_writes_three_nine_panel_curve_reports(self):
        rgb = np.array([
            [0.55, 0.12, 0.08], [0.10, 0.45, 0.12],
            [0.08, 0.16, 0.62], [0.48, 0.42, 0.08],
            [0.07, 0.43, 0.46], [0.52, 0.09, 0.40],
            [0.35, 0.31, 0.29], [0.65, 0.40, 0.21],
        ], dtype=np.float64)
        rgb = np.tile(rgb, (8, 1)).reshape(8, 8, 3)
        rgb *= np.tile(np.linspace(0.5, 1.0, 8), (8, 1))[..., None]
        rgb_to_xyz = np.asarray(linear.rgb_to_xyz("Linear Rec.709"), dtype=np.float64)
        baseline = rgb @ rgb_to_xyz.T
        variants = {
            control: baseline * (1.0 + control * 0.02)
            for control in CONTROL_VALUES if control != 0.0
        }
        dataset = self.root / "dataset"
        output = self.root / "results"
        _write_series(dataset, baseline, variants)

        analysis = saturation_response.analyze(dataset, output)
        self.assertEqual(analysis["control_values"], list(CONTROL_VALUES))
        self.assertEqual(len(analysis["hue_bins"]), 24)
        curve_bin_count = len(analysis["source_saturation_bins"])
        self.assertGreater(curve_bin_count, 0)
        self.assertEqual(len(analysis["files"]), 9)
        for filename in (
                "saturation-response-curves.png", "lightness-response-curves.png",
                "hue-shift-response-curves.png"):
            self.assertEqual((output / filename).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(len(list(csv_rows(output / "saturation-response-curves.csv"))),
                         9 * curve_bin_count)
        self.assertEqual(len(list(csv_rows(output / "lightness-response-curves.csv"))),
                         9 * curve_bin_count)
        self.assertEqual(len(list(csv_rows(output / "hue-shift-by-lightness.csv"))),
                         9 * 9 * 24)
        report = (output / "study.md").read_text(encoding="utf-8")
        self.assertIn("saturation-response-curves.png", report)
        self.assertIn("lightness-response-curves.png", report)
        self.assertIn("hue-shift-response-curves.png", report)

    def test_rejects_misaligned_image_windows(self):
        rgb_to_xyz = np.asarray(linear.rgb_to_xyz("Linear Rec.709"), dtype=np.float64)
        baseline_rgb = np.tile([0.25, 0.16, 0.12], (6, 6, 1)).astype(np.float64)
        baseline = baseline_rgb @ rgb_to_xyz.T
        dataset = self.root / "dataset"
        _write_series(dataset, baseline, dimension_mismatch=1.0)
        with self.assertRaisesRegex(ValueError, "expected 6×6 pixels"):
            saturation_response.analyze(dataset, self.root / "results")


def csv_rows(path):
    import csv

    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


if __name__ == "__main__":
    unittest.main()
