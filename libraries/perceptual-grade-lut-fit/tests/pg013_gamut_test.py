"""Geometry, practical-domain Density and artifact regressions for the nine-gamut study."""
from hashlib import sha256
import json
import os
from pathlib import Path
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b16_cone as grid, linear, ok_jmh, pg013_spec as spec,
    pg013_gamut_atlas as atlas, pg013_gamut_bounds as integer, pg013_gamut_rays as rays,
)


class GamutStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(os.environ["STUDY"])
        cls.summary = json.loads((folder / "summary.json").read_text())
        cls.archive = folder / "tables.npz"
        with np.load(cls.archive, allow_pickle=False) as archive:
            cls.data = dict(archive)

    def table(self, name, key):
        prefix = self.summary["gamuts"][name]["candidates"][key]["prefix"]
        return atlas.decode({k[len(prefix):]: v for k, v in self.data.items() if k.startswith(prefix)})

    def test_immutable_reference_and_clipped_last_cell(self):
        reference = Path(os.environ["REFERENCE"])
        digest = sha256(reference.read_bytes()).hexdigest()
        self.assertEqual(digest, "b9b728e625bedb245f7c00f94eb389d57ea9d58abf5dcf6dd755bdf7fdd5c2d5")
        self.assertEqual(sha256(self.archive.read_bytes()).hexdigest(), self.summary["tables_sha256"])
        self.assertEqual(self.summary["gamut_order"][:3], list(grid.GAMUTS))
        self.assertAlmostEqual(spec.nits(rays.MAX_J), 10000., places=8)
        for name, original in zip(grid.GAMUTS, np.load(reference, allow_pickle=False), strict=True):
            table = self.table(name, "shipping")
            np.testing.assert_array_equal(table, original)
            clipped, positions = atlas.domain(table, True)
            self.assertEqual(positions[-1], rays.MAX_U)
            h = np.linspace(-180., 180., 361)
            # Repeating the partial last row isolates its angular interpolant.
            constant = np.broadcast_to(clipped[-1], table.shape)
            np.testing.assert_allclose(atlas.reciprocal(constant, h, np.array(rays.MAX_U)),
                                       1. / grid._ratio(table, h, np.array(rays.MAX_U), np), rtol=2.e-14)
            signed, inner, entries, _ = rays.trace(ok_jmh._matrix(name), h, positions[:, None])
            legacy = ok_jmh._direct(ok_jmh._matrix(name), h, positions[:, None])
            np.testing.assert_allclose(rays.GAIN / signed, legacy, rtol=2.e-6)
            np.testing.assert_array_equal(signed, inner)
            self.assertFalse(entries.any())

    def test_signed_chart_and_matrix_conventions(self):
        rgb = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [-2., .1, 2.], [.1, -2., -.25]])
        for name in rays.SPACES:
            matrix, info = rays.gamut(name)
            to_rgb = np.array(info["xyz_d65_to_rgb"]) @ linear.AP1_TO_XYZ_D65
            np.testing.assert_allclose(matrix.sum(axis=1), 1., atol=2.e-6)
            ap1 = rgb @ np.linalg.inv(to_rgb).T
            points = ok_jmh.enter(ap1)
            np.testing.assert_allclose(np.asarray(ok_jmh.leave(points)) @ to_rgb.T, rgb, atol=3.e-12)
            np.testing.assert_allclose(ok_jmh.enter(-ap1), -points, atol=1.e-12)
            h = np.arange(0., 360., 3.)
            r = spec.WHITE_RESPONSE
            inv = rays.trace(matrix, h, r / (r + .5))[0]
            angle = np.deg2rad(h)
            m = r * rays.GAIN / inv
            limit = np.column_stack((np.full_like(m, 100.), m * np.cos(angle), m * np.sin(angle)))
            actual = np.asarray(ok_jmh.leave(limit)) @ to_rgb.T
            np.testing.assert_allclose(actual.min(axis=1) / actual.max(axis=1), 0., atol=1.e-10)

    def test_reentry_and_infinite_ray_are_distinct(self):
        matrix = rays.gamut("dwg")[0]
        witness = self.summary["gamuts"]["dwg"]["geometry"]["reentry"]["witness"]
        h, u = witness["hue"], witness["u"]
        first, _, entries, _ = rays.trace(matrix, h, u)
        self.assertGreater(entries, 0)
        z = np.linspace(0., 1., 16385)
        values = rays._cones(z[:, None], rays.directions(h), u) @ matrix.T
        outside = values.min(axis=1) < 0.
        i = np.flatnonzero(outside)[0]
        self.assertTrue(z[i-1] <= 1. / (1. + first) <= z[i])
        self.assertTrue((~outside[i:]).any())
        # An artificial cone with a positive blue contribution throughout
        # tests the infinite-radius path entirely within the 10,000 nit domain.
        open_matrix = np.eye(3) + np.array([0., 0., 1.])
        first, inner, entries, _ = rays.trace(open_matrix, 270., .1)
        self.assertEqual(first, 0.)
        self.assertGreater(inner, 0.)
        self.assertEqual(entries, 0.)

    def test_interpolation_and_packing(self):
        for name in rays.SPACES:
            table = self.table(name, "true_packed")
            u = rays.ROWS[::4, None]
            angles = rays.angles(table[:, :3], 24)
            np.testing.assert_allclose(atlas.reciprocal(table, angles, u), table[:, 3:], rtol=2.e-12)
            np.testing.assert_allclose(atlas.reciprocal(table, angles + 360., u),
                                       atlas.reciprocal(table, angles - 360., u), rtol=2.e-12)
            np.testing.assert_allclose(atlas.reciprocal(table, angles + 1.e-9, u),
                                       atlas.reciprocal(table, angles - 1.e-9, u), rtol=1.e-7)
            np.testing.assert_array_equal(atlas.capacity(table, angles, np.array(0.)), 0.)
            np.testing.assert_array_equal(atlas.capacity(table, angles, rays.MAX_J),
                                          atlas.capacity(table, angles, -rays.MAX_J))
            stored = atlas.encode(table, "packed")
            self.assertEqual(sum(x.nbytes for x in stored.values()), 5152)
            self.assertTrue((atlas.decode(stored)[:, 3:] >= table[:, 3:]).all())

    def test_slope_signs_and_every_decoded_candidate(self):
        sample = self.table("ap1", "true_packed")
        for factor, d in ((.1, "-0.7"), (10., "1.0")):
            steep = sample.copy()
            steep[20, 3:] *= factor
            self.assertLess(integer.bounds(steep, False)["margins"][d], 0)
        for study in self.summary["gamuts"].values():
            g = study["geometry"]
            self.assertGreaterEqual(g["probes"], 96256)
            self.assertEqual(g["unbounded"]["count"], 0)
            if g["reentry"]["count"]:
                self.assertGreater(g["transition_probes"], 60000)
            for row in study["candidates"].values():
                check = row["integer_check"]
                self.assertEqual(check["cells"], row["cells"])
                for d, margin in check["margins"].items():
                    self.assertLessEqual(margin / check["scale"], row["margins"][d] + 1.e-12)
                    if margin >= 0:
                        self.assertLessEqual(row["response"]["max_rise"][d], 1.e-10)

    def test_recommended_layout_and_safety(self):
        self.assertEqual(self.summary["domain"]["nits"], [0., 10000.])
        self.assertTrue(self.summary["domain"]["both_lookups_required"])
        recommendation = self.summary["recommendation"]
        self.assertEqual(recommendation["gamuts"], [*grid.GAMUTS, "awg4", "sgamut3"])
        self.assertEqual(recommendation["layout"], "packed")
        self.assertEqual(recommendation["with_shipping_tables"]["recommended"], [-.7, 1.])
        for layout in atlas.LAYOUTS:
            group = self.summary["groups"]["all"][layout]
            self.assertEqual(len(group["members"]), 9)
            self.assertEqual(group["fits"], layout != "fp32")
            self.assertEqual(group["recommended"], [-.7, 1.])
            for name, key in group["choices"].items():
                row = self.summary["gamuts"][name]["candidates"][key]
                self.assertTrue(row["contained"])
                self.assertLessEqual(row["target"]["overestimate"], 1.e-10)
                self.assertGreater(row["response"]["outside"], 0)
                self.assertGreaterEqual(min(row["integer_check"]["margins"].values()), 50000000)
                if name in recommendation["gamuts"] and layout == "packed":
                    self.assertLess(row["rgb_loss"]["max_loss"], .005)

    def test_failed_raw_tables_cannot_pass_by_averaging(self):
        raw = self.summary["groups"]["raw"]["packed"]
        self.assertIn("dwg", raw["excluded"])
        self.assertIsNone(raw["recommended"])
        self.assertGreater(self.summary["gamuts"]["dwg"]["candidates"]["true_packed"]["target"]["overestimate"], 0.)
        for name in ("dwg", "ap0", "awg3"):
            failed = self.summary["gamuts"][name]["candidates"]["true_packed"]
            self.assertGreater(failed["response"]["max_rise"]["-0.6"], 0.)
            self.assertLess(failed["integer_check"]["margins"]["-0.6"], 0)
