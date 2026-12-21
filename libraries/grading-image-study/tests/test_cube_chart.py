"""Tests for stratified appearance chart sampling and the fit split."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import OpenEXR
import numpy as np

import generate_appearance_chart as chart
from color_tools.color_core import aces2, linear
from color_tools.grading_image_study.chart_io import fingerprint, read_rgb


class CubeChartTests(unittest.TestCase):
    def test_shadow_chart_uses_distinct_log_samples_and_holds_out_black(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, catalog = chart.generate(root, 256, "shadow-regions", fit_split=True)
            metadata = json.loads(catalog.read_text())
            _, repeat = chart.generate(root / "repeat", 256, "shadow-regions", fit_split=True)
            self.assertEqual(metadata, json.loads(repeat.read_text()))
            rgb, _ = read_rgb(image)
            pixels = np.stack(rgb, axis=-1).reshape(-1, 3)
            with np.load(root / "split.npz", allow_pickle=False) as split:
                region, holdout = split["region"], split["holdout"]
            self.assertEqual(fingerprint(pixels, region, holdout), metadata["fit_split"]["chart_sha256"])
            self.assertEqual(len(np.unique(pixels, axis=0)), 65536)
            self.assertEqual(pixels.dtype, np.float32)
            black = np.all(pixels == 0., axis=1)
            self.assertEqual(int(black.sum()), 1)
            self.assertTrue(holdout[black].item())
            for half in (holdout, ~holdout):
                np.testing.assert_array_equal(2 * np.bincount(region[half]),
                                              [16384, 13108, 3276, 24576, 7680, 512])
                for group in (3, 4, 5):
                    rows = pixels[half & (region == group) & ~black]
                    y = rows[:, 1]
                    self.assertTrue(np.all((y >= 2. ** -16) & (y <= 1.)))
                    self.assertTrue(np.all(np.histogram(np.log2(y), bins=16, range=(-16, 0))[0] > 0))
                    if group == 5:
                        np.testing.assert_allclose(rows, y[:, None] * linear.xyz(linear.D65), atol=1e-7)
                    if group == 4:
                        ap1 = chart._xyz_d65_to_ap1(rows)
                        self.assertTrue(np.all(ap1.max(axis=1) / ap1.min(axis=1) <= 1.08 / .92 + 1e-6))

    def test_fit_chart_preserves_samples_and_splits_each_sobol_region_before_shuffle(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain, _ = chart.generate(root / "plain", 256, "cube-regions")
            image, catalog = chart.generate(root / "split", 256, "cube-regions", fit_split=True)
            metadata = json.loads(catalog.read_text())
            with np.load(image.parent / "split.npz", allow_pickle=False) as split:
                region, holdout = split["region"], split["holdout"]
            rgb, _ = read_rgb(image)
            original, _ = read_rgb(plain)
            np.testing.assert_array_equal(rgb, original)
            pixels = np.stack(rgb, axis=-1).reshape(-1, 3)
            self.assertEqual(len(np.unique(pixels, axis=0)), 65536)
            self.assertEqual(fingerprint(pixels, region, holdout),
                             metadata["fit_split"]["chart_sha256"])
            self.assertEqual(holdout.dtype, np.dtype(bool))
            order = np.random.Generator(np.random.PCG64(chart.SHUFFLE_SEED)).permutation(65536)
            start = 0
            for i, count in enumerate([16384, 13107, 3277]):
                block = order[start:start + 2 * count]
                self.assertTrue(np.all(region[block] == i))
                self.assertFalse(np.any(holdout[block[:count]]))
                self.assertTrue(np.all(holdout[block[count:]]))
                start += 2 * count

    def test_1024_chart_region_counts_use_largest_remainder(self):
        self.assertEqual(
            chart._region_counts(1024 * 1024),
            [524288, 419430, 104858],
        )

    def test_samples_remain_inside_their_assigned_rgb_regions(self):
        ap1_to_ap0 = np.linalg.inv(aces2.AP0_TO_ACESCG)

        for region_index in range(3):
            with self.subTest(region=region_index):
                xyz, _ = chart._cube_region_samples(region_index, 64)
                ap1 = chart._xyz_d65_to_ap1(xyz.astype(np.float64))

                if region_index == 0:
                    self.assertTrue(np.all(chart._inside_cube(ap1, 1.0)))
                elif region_index == 1:
                    self.assertTrue(np.all(chart._inside_cube(ap1, 10.0)))
                    self.assertTrue(np.all(~chart._inside_cube(ap1, 1.0)))
                else:
                    ap0 = ap1 @ ap1_to_ap0.T
                    self.assertTrue(np.all(chart._inside_cube(ap0, 1024.0)))
                    self.assertTrue(np.all(~chart._inside_cube(ap1, 10.0)))

    def test_ap0_outer_samples_span_log1p_scale_and_exclude_ap1_inner_cube(self):
        xyz, _ = chart._cube_region_samples(2, 256)
        ap1 = chart._xyz_d65_to_ap1(xyz.astype(np.float64))
        ap0 = ap1 @ np.linalg.inv(aces2.AP0_TO_ACESCG).T
        radii = np.max(ap0, axis=1)
        log_levels = np.log1p(radii) / np.log1p(1024.0)

        self.assertTrue(np.all((log_levels >= 0.0) & (log_levels <= 1.0)))
        self.assertLess(float(np.quantile(log_levels, 0.1)), 0.4)
        self.assertGreater(float(np.quantile(log_levels, 0.9)), 0.6)
        self.assertTrue(np.all(~chart._inside_cube(ap1, 10.0)))

    def test_ap1_white_converts_to_d65_xyz_white(self):
        xyz = chart._ap1_to_xyz_d65(np.ones((1, 3), dtype=np.float64))
        expected = np.asarray(linear.xyz(linear.D65), dtype=np.float64)
        np.testing.assert_allclose(xyz[0], expected, rtol=1e-10, atol=1e-10)

    def test_small_cube_profile_is_deterministic_and_writes_xyz_zip_exr(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_dir = root / "first"
            second_dir = root / "second"

            first_image, first_catalog = chart.generate(
                first_dir, 32, sampling_profile="cube-regions"
            )
            second_image, second_catalog = chart.generate(
                second_dir, 32, sampling_profile="cube-regions"
            )

            first = json.loads(first_catalog.read_text(encoding="utf-8"))
            second = json.loads(second_catalog.read_text(encoding="utf-8"))
            self.assertEqual(first, second)
            self.assertEqual(
                first["sampling"]["region_counts"],
                chart._region_counts(32 * 32),
            )

            with OpenEXR.File(str(first_image), separate_channels=True) as image:
                self.assertEqual(len(image.parts), 1)
                part = image.parts[0]
                self.assertEqual(
                    part.header.get("colorSpace"), "Linear CIE XYZ D65"
                )
                self.assertEqual(
                    part.header.get("compression"), OpenEXR.ZIP_COMPRESSION
                )
                self.assertEqual(set(("R", "G", "B")) - set(part.channels), set())
                channels = [
                    np.asarray(part.channels[name].pixels)
                    for name in ("R", "G", "B")
                ]
                for channel in channels:
                    self.assertEqual(channel.shape, (32, 32))
                    self.assertEqual(channel.dtype, np.float32)

            with OpenEXR.File(str(second_image), separate_channels=True) as image:
                for index, name in enumerate(("R", "G", "B")):
                    np.testing.assert_array_equal(
                        image.parts[0].channels[name].pixels,
                        channels[index],
                    )


if __name__ == "__main__":
    unittest.main()
