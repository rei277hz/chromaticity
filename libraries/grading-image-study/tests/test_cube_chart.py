"""Tests for stratified appearance chart sampling and the fit split."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import OpenEXR
import numpy as np

import generate_appearance_chart as chart
from color_tools.color_core import aces2, linear, modcam16
from color_tools.grading_image_study.chart_io import fingerprint, read_rgb


class ValidationChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image, catalog = chart.generate(root, 512, "validation-regions", fit_split=True)
            cls.metadata = json.loads(catalog.read_text())
            cls.sampling = cls.metadata["sampling"]
            planes, cls.header = read_rgb(image)
            cls.image_shape = planes[0].shape
            cls.pixels = np.stack(planes, axis=-1).reshape(-1, 3)
            with np.load(root / "split.npz", allow_pickle=False) as split:
                cls.region, cls.holdout = split["region"], split["holdout"]
        seed = cls.sampling["pixel_shuffle"]["seed"]
        order = np.random.Generator(np.random.PCG64(seed)).permutation(len(cls.pixels))
        cls.chunks = np.split(order, np.cumsum(cls.sampling["region_counts"])[:-1])

    def test_profile_and_repeatability(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "512"):
                chart.generate(Path(tmp), 256, "validation-regions", fit_split=True)
            _, repeat = chart.generate(Path(tmp), 512, "validation-regions", fit_split=True)
            self.assertEqual(self.metadata, json.loads(repeat.read_text()))
        self.assertEqual(self.header["colorSpace"], "Linear CIE XYZ D65")
        self.assertEqual(self.header["compression"], OpenEXR.ZIP_COMPRESSION)
        self.assertEqual(self.image_shape, (512, 512))
        self.assertEqual(self.pixels.dtype, np.float32)
        self.assertEqual(fingerprint(self.pixels, self.region, self.holdout),
                         self.metadata["fit_split"]["chart_sha256"])

    def test_balanced_regions_and_seeds(self):
        sampling = self.sampling
        self.assertEqual(sampling["profile"], "validation-regions")
        regions = sampling["regions"]
        self.assertEqual([r["name"] for r in regions], [
            "ap1_reference_cube", "log_ap1", "near_neutral", "hdr_ap1", "signed_ap1",
            "neutral_ramp", "hue_transition_ramps", "rec709_edge_ramps", "ap1_edge_ramps",
        ])
        counts = [65536, 65536, 32768, 32768, 32768, 2048, 12288, 9216, 9216]
        self.assertEqual(sampling["region_counts"], counts)
        for half in (self.holdout, ~self.holdout):
            np.testing.assert_array_equal(2 * np.bincount(self.region[half]), counts)
        seeds = [r["sobol_seed"] for r in regions if "sobol_seed" in r]
        self.assertEqual(len(set(seeds)), 7)
        self.assertFalse(set(seeds).intersection(range(chart.SOBOL_SEED, chart.SOBOL_SEED + 5)))
        self.assertNotEqual(sampling["pixel_shuffle"]["seed"], chart.SHUFFLE_SEED)
        for i, indices in enumerate(self.chunks):
            self.assertTrue(np.all(self.region[indices] == i))
            np.testing.assert_array_equal(self.holdout[indices], np.arange(len(indices)) >= len(indices) // 2)

    def test_signed_and_hdr_coverage_in_both_halves(self):
        pixels, region, holdout = self.pixels, self.region, self.holdout
        for half in (holdout, ~holdout):
            ap1 = [chart._xyz_d65_to_ap1(pixels[half & (region == i)]) for i in range(5)]
            self.assertTrue(chart._inside_cube(ap1[0], 1.).all())
            for i in (1, 2):
                levels = np.log2(pixels[half & (region == i), 1])
                self.assertTrue(np.all(np.histogram(levels, bins=16, range=(-16., 0.))[0] > 0))
            self.assertTrue(np.all(ap1[2].max(axis=1) / ap1[2].min(axis=1) < 1.08 / .92 + 1.e-6))
            for i, low, high in ((3, 0, 6), (4, -12, 4)):
                levels = np.log2(np.max(np.abs(ap1[i]), axis=1))
                self.assertTrue(np.all((levels >= low) & (levels <= high)))
                self.assertTrue(np.all(np.histogram(levels, bins=high - low, range=(low, high))[0] > 0))
            self.assertTrue((ap1[3] > 0.).all())
            self.assertTrue((ap1[4].min(axis=1) < 0.).all() and (ap1[4].max(axis=1) > 0.).all())
            self.assertEqual(len(np.unique(ap1[4] < 0., axis=0)), 6)

    def ramps(self, i, samples=None):
        r = self.sampling["regions"][i]
        if samples is None:
            samples = self.pixels[self.chunks[i]]
        blocks = samples.reshape(2, r["ramp_count"], r["samples_per_ramp"] // 2, 3)
        result = np.empty((r["ramp_count"], r["samples_per_ramp"], 3))
        for block, parity in zip(blocks, [r["fit_parity"], 1 - r["fit_parity"]], strict=True):
            result[:, parity::2] = block
        return result

    def test_neutral_and_hue_ramps_in_appearance_coordinates(self):
        neutral = self.ramps(5)[0]
        self.assertTrue((np.diff(neutral[:, 1]) > 0.).all())
        np.testing.assert_allclose(neutral, neutral[:, 1:2] * linear.xyz(linear.D65), rtol=2.e-7)
        self.assertTrue(self.holdout[np.all(self.pixels == 0., axis=1)].item())
        cat16 = np.asarray(linear.CAT16)
        normalized = cat16 / (cat16 @ linear.xyz(linear.D65))[:, None]
        center = np.repeat(np.arange(30., 361., 30.), 8)
        expected = np.tile(np.linspace(-4., 4., 128), (96, 1))
        raw, _ = chart._validation_samples(6, 12288, normalized)
        # Around 91° a CAT16 component crosses zero. Its power of 0.42
        # amplifies float32 XYZ rounding, while the sweep must remain ordered.
        for xyz, tolerance in ((self.ramps(6, raw), 1.e-7), (self.ramps(6), .004)):
            cam = modcam16.encode_cones(xyz @ normalized.T, reference=self.metadata["viewing_reference_nits"])
            hue = np.rad2deg(np.arctan2(cam.q[..., 2], cam.q[..., 1]))
            offset = (hue - center[:, None] + 180.) % 360. - 180.
            self.assertTrue((np.diff(offset, axis=1) > 0.).all())
            np.testing.assert_allclose(offset, expected, atol=tolerance, rtol=0.)
            np.testing.assert_allclose(cam.ja[:, 0], np.tile(np.repeat([10., 40., 80., 140.], 2), 12), rtol=1.e-6)
            ratio = np.linalg.norm(cam.q[:, 0, 1:], axis=1) / cam.ja[:, 0]
            np.testing.assert_allclose(ratio, np.tile([.18, .75], 48), atol=1.e-5)

    def test_linear_rgb_ramps_cross_all_six_faces(self):
        for i in (7, 8):
            xyz = self.ramps(i)
            rgb = (xyz @ np.asarray(linear.xyz_to_rgb("Linear Rec.709")).T if i == 7
                   else chart._xyz_d65_to_ap1(xyz))
            for face, block in enumerate(rgb.reshape(6, 12, 128, 3)):
                axis, edge = divmod(face, 2)
                swept = block[:, :, axis]
                np.testing.assert_allclose(swept, np.tile(edge + np.linspace(-.08, .08, 128), (12, 1)), atol=5.e-7)
                fixed = np.delete(block, axis, axis=-1)
                self.assertTrue(((fixed > 0.) & (fixed < 1.)).all())
                self.assertLess(np.ptp(fixed, axis=1).max(), 1.e-6)

    def test_only_black_and_white_repeat(self):
        # The smaller cube and the first three shadow regions are prefixes
        # of these larger accepted Sobol streams. Compare the stored precision.
        def triples(xyz):
            dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
            return np.ascontiguousarray(xyz, dtype="<f4").view(dtype).ravel()

        rows = triples(self.pixels)
        self.assertEqual(np.unique(rows).size, len(rows))
        for i, count in enumerate(chart._region_counts(1024**2)):
            old, _ = chart._cube_region_samples(i, count)
            self.assertEqual(np.intersect1d(rows, triples(old), assume_unique=True).size, 0)
        for i in (3, 4, 5):
            old, _ = chart._shadow_samples(i, chart.SHADOW_COUNTS[i])
            shared = np.intersect1d(rows, triples(old), assume_unique=True)
            expected = triples([[0., 0., 0.], linear.xyz(linear.D65)]) if i == 5 else rows[:0]
            np.testing.assert_array_equal(shared, expected)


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
