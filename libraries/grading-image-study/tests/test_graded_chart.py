import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import OpenEXR

from color_tools.color_core import linear, modcam16
from chart_study import analyze, hue_delta


CONTROLS = tuple(range(-2, 6))
METRICS = ("lightness", "chroma", "saturation", "hue")
FIGURES = (
    "lightness-change-heatmaps.png", "saturation-change-heatmaps.png",
    "saturation-lightness-binned.png", "chroma-lightness-binned.png",
    "hue-lightness-change.png", "hue-rotation.png",
)


def write_series(directory, baseline, variants=None, headers=None):
    """Use shuffled catalog order and neutral filenames to exercise value lookup."""
    directory.mkdir()
    variants = variants or {}
    headers = headers or {}
    entries = []
    for index, control in enumerate((2, -1, 0, 4, -2, 1, 5, 3)):
        filename = f"frame-{index}.exr"
        xyz = variants.get(control, baseline)
        channels = {
            name: np.ascontiguousarray(xyz[..., channel], dtype=np.float32)
            for channel, name in enumerate("RGB")
        }
        header = {
            "compression": OpenEXR.ZIP_COMPRESSION,
            "colorSpace": "Linear CIE XYZ D65",
            **headers.get(control, {}),
        }
        with OpenEXR.File(header, channels) as image:
            image.write(str(directory / filename))
        entries.append({"value": control, "file": filename})
    catalog = {
        "dataset_name": "Paired chart fixture", "control_name": "Control",
        "baseline_value": 0, "viewing_reference_nits": 203,
        "input_encoding": "Linear CIE XYZ D65", "images": entries,
    }
    (directory / "metadata.json").write_text(json.dumps(catalog))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class GradedChartTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dataset = Path(temporary.name) / "dataset"
        self.output = Path(temporary.name) / "results"

    def test_clipped_baseline_ties_diverging_controls_and_pairwise_validity(self):
        # Two chart positions share a clipped value at control=0, then diverge.
        baseline = np.zeros((2, 2, 3), dtype=np.float32)
        baseline[0] = [2.0, 1.5, -0.125]
        split = baseline.copy()
        split[0, 0] *= 0.25
        split[0, 1] *= 2
        invalid = baseline.copy()
        invalid[0, 1, 0] = np.nan
        write_series(self.dataset, baseline, {1: split, 5: invalid})
        analyze(self.dataset, self.output, expected_size=2)

        analysis = json.loads((self.output / "analysis.json").read_text())
        self.assertEqual(analysis["baseline_value"], 0)
        summary = {row["control_value"]: row for row in analysis["summary"]}
        self.assertEqual(set(summary), set(CONTROLS))
        for control, row in summary.items():
            self.assertEqual(row["pixel_count"], 4)
            valid = 3 if control == 5 else 4
            for metric in METRICS:
                expected_count = valid - 2 if metric == "hue" else valid
                self.assertEqual(row[f"{metric}_valid_count"], expected_count)
                if control != 1:
                    for stat in ("p10", "median", "p90"):
                        self.assertEqual(row[f"delta_{metric}_{stat}"], 0.0)

        # Independently evaluate the two varied XYZ values to check channel order,
        # the D65 basis, signed values and the baseline-relative direction.
        cat16 = np.array(linear.CAT16)
        cone_white = cat16 @ linear.xyz(linear.D65)

        def lightness(xyz):
            return modcam16.encode_cones((xyz @ cat16.T) / cone_white, reference=203).ja

        expected = np.quantile(lightness(split[0]) - lightness(baseline[0]), [.1, .5, .9])
        self.assertLess(expected[0], 0)
        self.assertGreater(expected[2], 0)
        for filename in ("hue-coordinate-trends.csv", "hue-saturation-lightness-trends.csv"):
            rows = read_csv(self.output / filename)
            self.assertEqual(len(rows), len(CONTROLS))
            for row in rows:
                self.assertEqual(int(row["pixel_count"]), 2)
            row = next(row for row in rows if float(row["control_value"]) == 1)
            actual = [float(row[f"delta_lightness_{stat}"]) for stat in ("p10", "median", "p90")]
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

        for filename in ("saturation-coordinate-trends.csv", "chroma-coordinate-trends.csv"):
            rows = read_csv(self.output / filename)
            for control in CONTROLS:
                counts = [int(row["pixel_count"]) for row in rows
                          if float(row["control_value"]) == control]
                self.assertEqual(sorted(counts), [2, 2])

        report = (self.output / "study.md").read_text()
        self.assertCountEqual([path.name for path in self.output.glob("*.png")], FIGURES)
        for filename in FIGURES:
            self.assertIn(filename, report)
            with (self.output / filename).open("rb") as image:
                self.assertEqual(image.read(8), b"\x89PNG\r\n\x1a\n")

    def test_all_neutral_baseline_has_defined_saturation_and_undefined_hue(self):
        write_series(self.dataset, np.zeros((2, 2, 3), dtype=np.float32))
        analyze(self.dataset, self.output, expected_size=2)
        summary = json.loads((self.output / "analysis.json").read_text())["summary"]
        for row in summary:
            self.assertEqual(row["saturation_valid_count"], 4)
            self.assertEqual(row["delta_saturation_median"], 0)
            self.assertEqual(row["hue_valid_count"], 0)
            self.assertIsNone(row["delta_hue_median"])
        self.assertEqual(read_csv(self.output / "hue-coordinate-trends.csv"), [])
        self.assertEqual(read_csv(self.output / "hue-saturation-lightness-trends.csv"), [])

    def test_shortest_signed_hue_differences(self):
        current = np.array([1., 359., 180., 135., np.nan])
        reference = np.array([359., 1., 0., 135., 90.])
        np.testing.assert_allclose(
            hue_delta(current, reference), [2., -2., -180., 0., np.nan],
        )

    def test_shifted_display_window_with_matching_data_dimensions(self):
        baseline = np.zeros((2, 2, 3), dtype=np.float32)
        window = (np.array([-1, 0], dtype=np.int32), np.array([1, 1], dtype=np.int32))
        write_series(self.dataset, baseline, headers={-2: {"displayWindow": window}})
        with self.assertRaisesRegex(ValueError, "(?i)window"):
            analyze(self.dataset, self.output, expected_size=2)
