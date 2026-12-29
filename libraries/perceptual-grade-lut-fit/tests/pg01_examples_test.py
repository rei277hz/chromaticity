"""Independent synthetic coverage for the Linear range review packet."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import b26_opendrt, linear, pg01_examples as examples


class ExampleTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.args = SimpleNamespace(report=root / "report.json", output_dir=root / "output",
                                    validation=None, profile=None, target=[("film", "xyz", "film.exr")],
                                    frame=[(k, k + ".exr") for k in ("a", "b", "c")])

    def render(self, case):
        self.args.report.write_text(json.dumps(dict(cases=[case])))
        examples.render(self.args)
        return json.loads((self.args.output_dir / "manifest.json").read_text())["cases"]

    def test_no_flag_no_assets(self):
        self.assertEqual(self.render(dict(flagged=False)), [])
        self.assertEqual([p.name for p in self.args.output_dir.iterdir()], ["manifest.json"])

    def test_display_is_encoded_once(self):
        light = np.array([[0., .18, 1.]])
        self.assertEqual(examples.srgb(light @ linear.REC709_TO_XYZ_D65.T, "aces").tolist(),
                         [[0, 118, 255]])
        scene = light @ linear.AP1_TO_XYZ_D65.T
        expected = np.asarray(b26_opendrt.display_linear(light)) @ linear.REC709_TO_XYZ_D65.T
        np.testing.assert_array_equal(examples.srgb(scene, "xyz"), examples.srgb(expected, "aces"))

    def test_flagged_pair_and_swatches(self):
        pixels = np.linspace(.02, .6, 16)[:, None] * linear.WHITE_XYZ
        chart = SimpleNamespace(size=4, pixels=pixels)
        mass = np.ones(16)
        mass[0] = 0.
        target = pixels.copy()
        target[:8] *= 2.
        theta = examples._DESIGN.reset.copy()
        theta[0] = 3.  # Only the supplied matrix controls Linear.
        rows = [dict(label=k, theta=theta.tolist(), matrix=(factor * np.eye(3)).tolist())
                for k, factor in (("baseline", 1.), ("candidate", 2.))]
        with patch.object(examples, "_BATCH", 8), \
                patch.object(examples.b20_render, "read_xyz", return_value=pixels.reshape(4, 4, 3)), \
                patch.object(examples.b22_fit, "inputs", return_value=(chart, target, mass, {})):
            pair, = self.render(dict(grade="film", mode="xyz", flagged=True, examples=rows))
        folder = self.args.output_dir / pair["directory"]
        self.assertEqual(pair["labels"], dict(current="baseline", widened="candidate"))
        self.assertEqual(set(pair["images"]), {"a", "b", "c"})
        self.assertEqual(len(list(folder.glob("*.png"))), 7)
        for key, values in (("current", pixels), ("widened", 2. * pixels)):
            with Image.open(folder / pair["images"]["a"][key]) as image:
                self.assertEqual(image.info["srgb"], 0)
                np.testing.assert_array_equal(np.asarray(image), examples.srgb(values, "xyz").reshape(4, 4, 3))
        strip = pair["swatches"]
        self.assertEqual(strip["rows"], ["target", "current", "widened"])
        self.assertGreater(strip["columns"][0]["weighted_loss_reduction"], 0.)
        self.assertLess(strip["columns"][-1]["weighted_loss_reduction"], 0.)
        indices = [c["y"] * 4 + c["x"] for c in strip["columns"]]
        self.assertNotIn(0, indices)
        self.assertEqual(len(set(indices)), 12)
        with Image.open(folder / strip["file"]) as image:
            expected = np.stack([v[indices] for v in (target, pixels, 2. * pixels)])
            np.testing.assert_array_equal(np.asarray(image)[::96, ::96], examples.srgb(expected, "xyz"))
