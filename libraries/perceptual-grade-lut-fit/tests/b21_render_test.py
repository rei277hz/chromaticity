"""The B21 pool must include controlled questions and every finalist pairing."""
import json
from itertools import combinations
import os
from pathlib import Path
import unittest

import numpy as np
import OpenEXR

from color_tools.perceptual_grade_lut_fit import b21_render, b21_matrix, review_render


class MatrixTests(unittest.TestCase):
    def test_fairground_xyz_export(self):
        # Bypass XYZ from the pre-JPEG lamp trace, with top-left coordinates.
        with OpenEXR.File(os.environ["B21_RIDE_XYZ"], separate_channels=True) as exr:
            planes = [exr.channels()[name].pixels for name in "RGB"]
            for plane in planes:
                self.assertEqual(plane.shape, (1080, 1920))
                self.assertEqual(plane.dtype, np.float32)
            np.testing.assert_allclose(
                [plane[843, 679] for plane in planes],
                [2.29702234, -0.165475994, 17.48924255],
                rtol=1.e-6,
            )

    def test_direct_coverage_and_identity(self):
        settings, rows, _ = b21_matrix.configurations()
        self.assertEqual(len(rows), len({tuple(sorted(row["roles"])) for row in rows}))
        designs = {b21_matrix.design(s) for s in settings.values()} - {"off"}
        self.assertEqual(len(designs), 21)
        for density in (-.35, .35):
            direct = {tuple(sorted(r["designs"])) for r in rows if r["head_to_head"] and r["density"] == density}
            self.assertEqual(direct, set(combinations(sorted(designs), 2)))
        self.assertEqual({r["density"] for r in rows if r["comparison"].endswith("-density-lightness")}, {-.65, .65})
        for row in rows:
            a, b = (settings[role] for role in row["roles"])
            if row["comparison"].endswith("-geometry"):
                self.assertEqual((a["geometry"], b["geometry"]), ("ray", "chroma"))
                self.assertEqual(dict(a, geometry="chroma"), b)
                self.assertEqual(a["path"], "shared")
            if row["comparison"].endswith("-matched"):
                for u in (1., 2.):
                    def removal(s):
                        return s["strength"] * review_render.removed(
                            u, s.get("family", "original"), s["knee"], s.get("shape", 0.))
                    self.assertAlmostEqual(removal(a), removal(b), places=11)
        print(f"B21 settings {len(settings)}, comparisons per view {len(rows)}")

    def test_safe_ray_slices(self):
        report = json.loads(Path(os.environ["B21_GEOMETRY"]).read_text())
        self.assertEqual(b21_render.approved_densities(report), [-.35, .35])
        for row in report["slices"]:
            if row["density"] < 0:
                row["folded"] = 1
        self.assertEqual(b21_render.approved_densities(report), [.35])

    def test_sources_and_window(self):
        d65 = np.array([.95045593, 1., 1.08905775])
        for matrix in (b21_render.AP0_TO_XYZ, b21_render.b20_render.E_GAMUT_TO_XYZ):
            np.testing.assert_allclose(matrix @ np.ones(3), d65, atol=1.e-5)
        a = np.zeros((240, 360, 3))
        b = np.zeros_like(a)
        b[23:31, 67:83, 1] = .03
        fraction, maximum = b21_render.visibility(a, b)
        self.assertLess(fraction, .005)
        self.assertEqual(maximum, .5)
        self.assertEqual(b21_render.visibility(a, a), (0., 0.))
        self.assertEqual(b21_render.visibility(b, a), (fraction, maximum))
