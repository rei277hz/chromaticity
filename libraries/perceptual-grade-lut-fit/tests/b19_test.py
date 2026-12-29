"""B19 blind packet integrity. No image preference metric."""
import csv
from itertools import product
import json
import os
from pathlib import Path
import unittest

from PIL import Image, JpegImagePlugin

from color_tools.perceptual_grade_lut_fit import b19_pack as pack, review_render as render


ROOT = Path(os.environ["B19_REVIEW"])
COLOR = Path(os.environ["B19_COLOR"])


class Packet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "reveal/manifest.json").read_text())
        cls.key = json.loads((ROOT / "reveal/key.json").read_text())

    def test_blinding_and_blank_scores(self):
        html = (ROOT / "index.html").read_text()
        self.assertIn(self.key["study_id"], html)
        self.assertEqual(self.key["study_id"], self.manifest["study_id"])
        for name in (*self.manifest["sources"], *render.VIEWS):
            self.assertNotIn(name, html)
        with (ROOT / "scores.csv").open(newline="") as scores:
            self.assertEqual(list(csv.reader(scores)), [["pair", "choice", "notes"]] +
                             [[f"{i:03d}", "", ""] for i in range(1, 49)])

    def test_frozen_review(self):
        # Includes every JPEG digest and its A/B assignment. Changed stimuli
        # require a new study ID so that old scores are never reused silently.
        self.assertEqual(self.manifest["study_id"],
                         "7b0ef0557fc72b53fbf84d0fa185cce3a42d45ed1e18fc9fde7966c3c48fb134")

    def test_deterministic_schedule_and_reveal(self):
        sources = self.manifest["sources"]
        assignments = list(pack.assignments(sources, render.VIEWS))
        self.assertEqual(assignments, list(pack.assignments(list(reversed(sources)), list(reversed(render.VIEWS)))))
        self.assertCountEqual([tuple(row[:3]) for row in assignments], product(sources, render.VIEWS, ("fixed", "matched")))
        self.assertEqual({r[3][0] == "shape" for r in assignments}, {True, False})
        settings = [r["settings"]["shape"] for r in sources.values()]
        self.assertCountEqual([(s["family"], s["shape"]) for s in settings],
                              product(("power", "pivot", "tail"), (-.75, .75)))
        self.assertEqual({s["saturation"] for s in settings}, {0., .5, 1., 1.5})
        images = {}
        for i, (row, entry) in enumerate(zip(assignments, self.key["pairs"], strict=True), 1):
            source, name, comparison, roles = row
            recipe = sources[source]
            self.assertEqual(entry["pair"], f"{i:03d}")
            self.assertEqual(entry["source"], source)
            self.assertEqual(entry["view"], render.VIEWS[name][3])
            self.assertEqual(entry["gamut"], render.VIEWS[name][0])
            self.assertEqual(entry["comparison"], comparison)
            if i > 1:
                self.assertNotEqual(source, assignments[i-2][0])
            for side, role in zip("AB", roles, strict=True):
                self.assertEqual(entry[side], recipe["settings"][role])
                key = source, name, role
                digest = self.manifest["jpeg_sha256"][f"{i:03d}-{side}.jpg"]
                if key in images:
                    prev, prior = images[key]
                    self.assertEqual(prior, digest)
                    self.assertGreaterEqual(i - prev, 19)
                images[key] = i, digest
        self.assertEqual(len(images), 72)

    def test_jpegs(self):
        expected = {f"{i:03d}-{side}.jpg" for i in range(1, 49) for side in "AB"}
        self.assertEqual({p.name for p in (ROOT / "pairs").iterdir()}, expected)
        self.assertEqual(set(self.manifest["jpeg_sha256"]), expected)
        profile = (COLOR / "icc/srgb_rec709_display.icc").read_bytes()
        for filename in sorted(expected):
            path = ROOT / "pairs" / filename
            self.assertEqual(pack.digest(path), self.manifest["jpeg_sha256"][filename])
            with Image.open(path) as image:
                image.load()
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (1152, 768))
                self.assertEqual(JpegImagePlugin.get_sampling(image), 0)
                self.assertEqual(image.info["icc_profile"], profile)
                self.assertTrue(all(set(q) == {1} for q in image.quantization.values()))
                self.assertFalse(image.getexif())
                self.assertNotIn("comment", image.info)
