"""Equal-scene evidence, signed native pixels and unaudited crop substitution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import jmh_six_scenes as scenes


class SceneTests(unittest.TestCase):
    def test_equal_scene_weight_before_projection(self):
        # One scene has coincident responses. In a second scene they are
        # opposite. Together there is no overlap, even with unequal resolutions.
        frames = []
        for length, sign in ((10, 1), (123, -1)):
            delta = np.zeros((4, length, 3))
            delta[0, :, 0], delta[1, :, 0], delta[2, :, 1], delta[3, :, 2] = 1., sign, 1., 1.
            matrix = scenes.gram(delta)
            self.assertAlmostEqual(scenes.probe.response(matrix)["overlap"][0], 1.)
            frames.append({"look": {"1": {"display": matrix.tolist()}}})
        combined = scenes.pooled(frames, "display")
        self.assertEqual(combined["matched"], 1)
        self.assertAlmostEqual(combined["summary"]["max_overlap"], 0.)
        self.assertAlmostEqual(combined["summary"]["min_unique"], 1.)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            scenes.pooled([frames[0], {"look": {}}], "display")
        with self.assertRaises(ValueError):
            scenes.gram(np.full((4, 8, 3), np.nan))

    def test_midtone_neighbor_can_explain_one_control(self):
        matrix = np.eye(4)
        matrix[2, 1] = matrix[1, 2] = 1.
        combined = scenes.pooled([{"look": {"-1:2": {"ap1": matrix}}}], "ap1")
        np.testing.assert_allclose(combined["looks"]["look"]["unique"], [1., 0.], atol=1.e-12)
        self.assertAlmostEqual(combined["summary"]["max_overlap"], 0.)
        self.assertIn("minimum independence", scenes.study.gates(combined["summary"]))

    def test_scan_signed_outlier_on_final_pixel(self):
        # Edge padding is an implementation detail. Never count repeated copies.
        image = np.zeros((257, 257, 3))
        image[-1, -1] = [-1., 0., 0.]
        image[0, 0] = [.5, 0., 0.]
        kernels = (lambda t, x: t * x, lambda t, x: 1.1 * x)
        single = scenes.scan(image, kernels, np.array([1.]), False)
        self.assertEqual(single["samples"], 257**2)
        self.assertEqual(single["thresholds"]["0.01"], 2)
        self.assertEqual(single["signed"]["0.01"], 1)
        self.assertEqual((single["worst"]["x"], single["worst"]["y"]), (256, 256))
        double = scenes.scan(image, kernels, np.array([1.]), True, np.array([2.]))
        self.assertEqual(double["thresholds"]["2e-08"], 2)
        self.assertAlmostEqual(double["toe"]["fraction"], .8)
        self.assertEqual(double["toe"]["source"], [-1., 0., 0.])
        self.assertAlmostEqual(double["worst"]["maximum"], .05)
        with self.assertRaisesRegex(ValueError, "Invalid materialized"):
            scenes.scan(image, (kernels[0], lambda t, x: x.astype(float)), np.array([1.]), False)

    def test_crop_boundary_and_hash(self):
        image = np.zeros((511, 512, 3))
        image[-1, -1] = [0., 0., 1.]
        peak = dict(x=511, y=510, frame="scene")
        with TemporaryDirectory(dir="/tmp") as root:
            path = Path(root) / "test.png"
            out = Path(root) / "output"
            out.mkdir()
            item = scenes.crop(image, peak, path, b"profile", lambda x: ((x, x), (x * 0., x * 0.)))
            self.assertEqual((item["x"], item["y"]), (256, 255))
            self.assertEqual(item["visible"], 1)
            self.assertEqual(item["delta"], 1.)
            with Image.open(path) as rgb:
                self.assertEqual(rgb.size, (768, 256))
                self.assertEqual(rgb.getpixel((255, 255)), (0, 0, 255))
                self.assertEqual(rgb.info["icc_profile"], b"profile")
            peak["crop"] = item
            saved = scenes._copy(peak, {"scene": Path(root)}, out)
            self.assertEqual(saved["crop"]["file"], "crops/test.png")
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                scenes._copy(peak, {"scene": Path(root)}, out)

    def test_real_reset_matched_settings(self):
        d = scenes.model.design(scenes.BASE)
        look = dict(controls={}, **scenes.probe.finite(d, {}, toe=True))
        rgb = np.geomspace(1.e-5, .5, 128)[:, None] * np.array([.9, .7, 1.])
        result = scenes.finite(d, look, rgb, False)
        self.assertEqual(set(result), {"+1:1", "+1:2"})
        for entry in result.values():
            self.assertFalse(np.allclose(entry["display"], entry["ap1"]))
            for matrix in entry.values():
                self.assertEqual(np.shape(matrix), (4, 4))
                self.assertTrue(np.all(np.diag(matrix) > 0.))
        look["edits"].append(look["edits"][0])
        with self.assertRaisesRegex(ValueError, "Invalid finite"):
            scenes.finite(d, look, rgb, False)


if __name__ == "__main__":
    unittest.main()
