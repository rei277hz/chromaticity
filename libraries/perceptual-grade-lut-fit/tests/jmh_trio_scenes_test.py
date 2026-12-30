"""Screen movement in each shadow region against the correct starting image."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import jmh_trio_scenes as scenes


def data(control, direction):
    x = np.linspace(.01, 1.2, 48)[None, :].repeat(32, axis=0)
    light = np.stack((x * 30., x, np.ones_like(x)), axis=-1)
    labs = {}
    for side, level, shift in (("left", .1, .03), ("right", .2, .06)):
        region = {"contrast": np.where(x >= .4, 1., -1.) * (x < 1.),
                  "black": x < .2, "brightness": (x > .2) & (x < 1.)}[control]
        for size in range(3):
            labs[side + str(size)] = np.stack(
                (level + x / 2. + direction * shift * size * region, .2 * x, 0. * x), axis=-1)
    return labs, dict(left=light, right=light), dict.fromkeys(labs, 12.)


class SceneTests(unittest.TestCase):
    def test_target_and_direction(self):
        for name, sign in scenes.blind.GROUPS:
            labs, regions, pivots = data(name, sign)
            self.assertTrue(scenes.evidence(labs, regions, pivots, name, sign)["eligible"])
            self.assertFalse(scenes.evidence(labs, regions, pivots, name, -sign)["eligible"])
            # Same edit from two different baselines gives no information about the edit itself.
            same = {f"right{i}": labs["right0"] + (labs[f"left{i}"] - labs["left0"]) for i in (1, 2)}
            self.assertFalse(scenes.evidence(labs | same, regions, pivots, name, sign)["evident"])
            same["right2"][regions["right"][..., 1] >= 1., 1] += .15
            self.assertFalse(scenes.evidence(labs | same, regions, pivots, name, sign)["evident"])
            labs["left2"] = labs["left1"]
            self.assertFalse(scenes.evidence(labs, regions, pivots, name, sign)["eligible"])

    def test_missing_contrast_lobe_and_black_padding(self):
        labs, regions, pivots = data("contrast", 1)
        low = regions["left"][..., 0] < 12.
        labs["left2"][low] = labs["left0"][low]
        self.assertFalse(scenes.evidence(labs, regions, pivots, "contrast", 1)["eligible"])
        labs, regions, pivots = data("black", 1)
        regions["left"][..., 2] = 0.
        self.assertFalse(scenes.evidence(labs, regions, pivots, "black", 1)["eligible"])

    def test_render_replay(self):
        icc = (Path(os.environ["JMH_COLOR"]) / "icc/srgb_rec709_display.icc").read_bytes()
        scene = np.geomspace(1.e-6, .5, 128 * 81).reshape(81, 128, 1) * np.array([.9, .7, 1.])
        with TemporaryDirectory(dir="/tmp") as root:
            root = Path(root)
            for design in ("current", "knot-250-harmonic-compact"):
                d = scenes.model.design(design)
                output = scenes.render(scene, d, {}, False, root / "sample.jpg", icc, original=True)
                with Image.open(output["path"]) as image:
                    self.assertEqual(image.info["icc_profile"], icc)
                    self.assertEqual(image.size, (128, 81))
                    np.testing.assert_array_equal(scenes.b20_short.oklab(image.reduce(4)), output["jpeg"])
                self.assertEqual(output["regions"].shape, (21, 32, 3))
                self.assertEqual(output["floating"].shape, output["jpeg"].shape)
                self.assertGreater(float(np.max(np.abs(output["floating"] - output["jpeg"]))), 0.)
                self.assertEqual(output["sha256"], scenes.scenes.digest(output["path"]))

    def test_matched_render_uses_both_models(self):
        scene = np.geomspace(1.e-6, .5, 128 * 81).reshape(81, 128, 1) * np.ones(3)
        icc = (Path(os.environ["JMH_COLOR"]) / "icc/srgb_rec709_display.icc").read_bytes()
        models = {}
        for design in ("current", "knot-250-harmonic-compact"):
            edits = [dict(control="black", direction=1, size=i, amount=i, controls={"merged_black_level": i}) for i in (1, 2)]
            models[design] = dict(design=design, failures=[], looks={"reset": dict(controls={}, edits=edits)})
        with TemporaryDirectory(dir="/tmp") as root:
            rows = scenes.screen(dict(models=models, passing=list(models)), scene, "example.exr", Path(root), icc)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["eligible"], rows[0]["floating"]["eligible"] and rows[0]["jpeg"]["eligible"])
            self.assertEqual(rows[0]["amounts"], [[1, 2], [1, 2]])
