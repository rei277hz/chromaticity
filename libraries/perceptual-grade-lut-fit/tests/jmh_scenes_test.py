"""Verify reserve-frame sampling, individual edits, and offline previews."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import jmh_scenes as scenes, jmh_shadow as sh


class ReserveSceneTests(unittest.TestCase):
    def test_signed_sample_and_source_crop(self):
        n = scenes.GRID
        xyz = np.full((2 * n, 2 * n, 3), .25)
        xyz[:n // 2, :n // 2, 1] = 2.**-7
        xyz[..., 0] = -.01
        sample = scenes.sample(xyz)
        np.testing.assert_array_equal(sample, scenes.sample(xyz))
        self.assertTrue(np.all(sample[..., 0] < 0.))
        scene, size, crop = scenes.inputs(xyz)
        self.assertEqual(crop, [0, 0, n // 2, n // 2])
        self.assertEqual(scene.shape, (n**2 + 2 * size[0] * size[1], 3))
        self.assertTrue(np.any(scene[:n**2] < 0.))

    def test_single_edit_layout_and_limits(self):
        for key in ("current", "d25+m7", "auto-tangent", "toe+disabled", "auto-position+s12"):
            d = sh.design(key)
            controls = sh.mixed(d)
            for name, delta, theta in scenes.changes(d, controls):
                self.assertIn(name, d.limits)
                self.assertEqual(abs(delta), 2. if name.startswith("toning_") else .5)
                edited = controls | {name: controls[name] + delta}
                np.testing.assert_array_equal(sh.parameters(d, edited), theta)
        d = sh.design("d25+m7")
        edits = {(k, v) for k, v, _ in scenes.changes(d, {"shadow_depth": 3.})}
        self.assertNotIn(("shadow_depth", .5), edits)
        self.assertIn(("shadow_depth", -.5), edits)
        self.assertIn(("toning_low_midtones_b", 2.), edits)

    def test_real_exr_raised_shadow(self):
        # The input and fitted controls are real. No new optimization or decision runs here.
        model = json.loads(Path(os.environ["SCENE_FITS"]).read_text())["model"]
        model["id"] = "s10"
        source = Path(os.environ["SCENE_EXR"])
        self.assertIn(source.name, scenes.reserved())
        checksum = scenes.digest(source)
        description = (2, source, checksum, "SRIC", "Shop")
        icc = (Path(os.environ["SCENE_COLOR"]) / "icc/srgb_rec709_display.icc").read_bytes()
        plans = list(scenes.probes(model))
        with TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "scenes").mkdir()
            item = scenes.frame(description, out, plans, icc)
            self.assertEqual(item["samples"], 16384)
            self.assertEqual([r["look"] for r in item["rows"]], [k for k, _, _ in scenes.LOOKS])
            self.assertEqual(len(item["rows"][0]["edits"]), 12)
            self.assertTrue(any(r["coverage"]["below_low"] > 0. for r in item["rows"]))
            for row in item["rows"]:
                self.assertGreater(len(row["edits"]), 0)
                for edit in row["edits"]:
                    self.assertGreaterEqual(edit["rms"], 0.)
                    self.assertGreaterEqual(edit["p95"], 0.)
                    self.assertLessEqual(edit["changed"], 1.)
                    self.assertTrue(0. <= edit["reach"] <= 1.)
                    with Image.open(out / edit["preview"]) as im:
                        self.assertEqual(im.info["icc_profile"], icc)
                        self.assertEqual(im.width, 3 * scenes.THUMB)
                        self.assertEqual(im.height % 2, 0)
                        im.load()
            json.dumps(item, allow_nan=False)

    def test_display_response_and_open_reach_are_separate(self):
        zeros = np.zeros((4, 3))
        before = scenes.View(zeros, zeros, None)
        after = scenes.View(np.array([[0., .02, 0.]] * 4),
                            np.array([[1., 0., 0.], [.01, 0., 0.], [0., 0., 0.], [.2, 0., 0.]]), None)
        shadow = np.array([True, True, False, False])
        stats = scenes.response(before, after, shadow)
        self.assertAlmostEqual(stats["rms"], 2.)
        self.assertEqual(stats["changed"], 1.)
        self.assertEqual(stats["reach"], .5)
        self.assertIsNone(scenes.response(before, after, np.zeros(4, bool))["reach"])
        self.assertEqual(scenes.response(before, before, shadow)["reach"], 0.)

    def test_merge_validates_reserve_and_previews(self):
        meta = scenes.header({"models": [{"id": "current", "name": "Reference"}], "selected": None}, "stamp")
        frames = []
        with TemporaryDirectory() as folder:
            part = Path(folder, "part")
            (part / "scenes").mkdir(parents=True)
            for number, source in enumerate(sorted(scenes.reserved())):
                rows = []
                for look, _, _ in scenes.LOOKS:
                    path = f"scenes/{number}-{look}.jpg"
                    (part / path).write_bytes(b"preview")
                    rows.append(dict(model="current", look=look, edits=[dict(preview=path)]))
                frames.append(dict(id=f"frame-{number}", source=source, rows=rows))
            (part / "scenes.json").write_text(json.dumps(dict(meta, frames=frames)))
            for attempt in ("valid", "missing"):
                dest = Path(folder, attempt)
                (dest / "scenes").mkdir(parents=True)
                if attempt == "valid":
                    self.assertEqual(scenes.merge([part], meta, dest), frames)
                else:
                    (part / "scenes/1-mixed.jpg").unlink()
                    with self.assertRaisesRegex(ValueError, "preview"):
                        scenes.merge([part], meta, dest)


if __name__ == "__main__":
    unittest.main()

