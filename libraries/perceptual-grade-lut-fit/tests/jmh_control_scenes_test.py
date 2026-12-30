"""Verify matched physical edits, preview eligibility and full-resolution JPEG replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import b20_render, b20_short, b21_render
from color_tools.perceptual_grade_lut_fit import jmh_control_scenes as study, jmh_controls as mc
from color_tools.perceptual_grade_lut_fit import jmh_scenes as scenes, jmh_shadow as sh


KEYS = ("current", "fixed-input-1", "crossing-6")


class ControlScenesTest(unittest.TestCase):
    def test_matched_slope_and_original_settings(self):
        d = sh.design("current")
        for key in KEYS:
            for _, _, values in scenes.settings(d, sh.frozen()["model"]):
                start = sh.parameters(d, values)
                base = float(sh.curve(d, start)[3][0])
                for name, step, theta in study.changes(key, values):
                    mask = np.ones_like(start, dtype=bool)
                    mask[[sh.INDEX[sh.LOW], sh.INDEX["shadow_contrast"]]] = False
                    np.testing.assert_array_equal(theta[mask], start[mask])
                    low = np.log2(theta[sh.INDEX[sh.LOW]] / d.reset[sh.INDEX[sh.LOW]])
                    edited = values | {sh.LOW: low, "shadow_contrast": theta[sh.INDEX["shadow_contrast"]]}
                    b, t = mc.encode(key, values)
                    new_b, new_t = mc.encode(key, edited)
                    if name == "Toe":
                        self.assertAlmostEqual(new_b, b)
                        self.assertAlmostEqual(np.log2(base / float(sh.curve(d, theta)[3][0])), step)
                    else:
                        (lo, hi), _ = mc.limits(key, values)
                        self.assertAlmostEqual(new_t, t)
                        self.assertAlmostEqual(new_b - b, step * (hi - lo))
        blocked = {name: step for name, step, _ in study.changes("current", {"shadow_contrast": 3.})}
        self.assertEqual(blocked["Brightness"], -.05)

    def test_require_complete_brackets_on_both_sides(self):
        rows = []
        for key in KEYS:
            for name, _, _ in scenes.LOOKS:
                # The last model can reach the small edit but cannot reach the large one.
                sizes = (-.5, -.25, .25, .5) if key != KEYS[-1] else (-.5, -.25, .25)
                edits = [dict(control="Toe", delta=d, preview=key) for d in sizes]
                rows.append(dict(look=name, edits=edits))
        frame = dict(rows=rows, source="fixture.exr", width=2048)
        with patch.object(scenes, "frame", return_value=frame), patch.object(
            study, "_preview", side_effect=lambda path: np.full((12, 24, 3), KEYS.index(path.name) * .1)
        ):
            item = study.first_pass((3,), KEYS, [], Path("."), b"")
        self.assertEqual(len(item["candidates"]), 4 * len(scenes.LOOKS))
        self.assertTrue(all(c["evident"] for c in item["candidates"]))
        self.assertTrue(all(c["right"] != KEYS[-1] for c in item["candidates"] if c["direction"] > 0))

    def test_full_size_replay_and_visibility(self):
        xyz = np.linspace(.001, .25, 173 * 129 * 3).reshape(129, 173, 3)
        xyz[::16, :, 0] *= -1.
        pair = next(study._contrasts(7, KEYS))
        icc = b"fixture-profile"
        with TemporaryDirectory() as folder, patch.object(b20_render, "read_xyz", return_value=xyz):
            output = Path(folder)
            source = output / next(iter(scenes.reserved()))
            source.write_bytes(b"synthetic scene")
            description = (7, source, scenes.digest(source), "SRIC", "Test")
            row = dict(pair, source=source.name)
            with self.assertRaisesRegex(ValueError, "differs"):
                study.replay(description, KEYS, [dict(row, left=KEYS[-1])], output, icc)
            result, = study.replay(description, KEYS, [row], output, icc)
            self.assertEqual(set(result["images"]), {"original", "left1", "left2", "right1", "right2"})
            labs = {}
            for role, filename in result["images"].items():
                with Image.open(output / filename) as image:
                    self.assertEqual(image.info["icc_profile"], icc)
                    self.assertEqual(image.size, (173, 129))
                    labs[role] = b20_short.oklab(image.reduce(b20_short.BLOCK))
            self.assertEqual((result["frame"], result["local"]), b21_render.visibility(labs["left2"], labs["right2"]))
            self.assertGreater(np.abs(labs["left1"] - labs["original"]).max(), 0.)


if __name__ == "__main__":
    unittest.main()
