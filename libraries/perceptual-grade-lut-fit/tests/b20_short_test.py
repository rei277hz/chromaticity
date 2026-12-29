"""Selection and continuity of the short B20 review."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import b20_pack, b20_short


class ShortReview(unittest.TestCase):
    def test_color_conversion_and_area(self):
        red = Image.new("RGB", (1, 1), "red")
        np.testing.assert_allclose(b20_short.oklab(red)[0, 0], [.627955, .224863, .125846], atol=1.e-6)
        # 20 × 20 blocks. One differing block is insufficient, two qualify.
        a = Image.new("RGB", (80, 80), "black")
        b = a.copy()
        b.paste("white", (0, 0, 4, 4))
        self.assertFalse(b20_short.evident(a, b))
        b.paste("white", (4, 0, 8, 4))
        self.assertTrue(b20_short.evident(a, b))
        self.assertTrue(b20_short.evident(b, a))
        self.assertFalse(b20_short.evident(b, b))

    def test_selected_review(self):
        root = Path(os.environ["B20_SHORT"])
        parent = json.loads(Path(os.environ["B20_KEY"]).read_text())
        manifest = json.loads((root / "reveal/manifest.json").read_text())
        key = json.loads((root / "reveal/key.json").read_text())
        rows = key["pairs"]
        ids = [p["pair"] for p in rows]
        self.assertEqual(len(rows), 30)
        self.assertEqual(rows, [p for p in parent["pairs"] if p["pair"] in ids])
        self.assertEqual(manifest["parent_study_id"], parent["study_id"])
        self.assertNotEqual(key["study_id"], parent["study_id"])
        self.assertEqual(key["study_id"], manifest.pop("study_id"))
        self.assertEqual(key["study_id"], sha256(json.dumps([manifest, rows], sort_keys=True).encode()).hexdigest())
        self.assertEqual(key["study_id"], "21872a7bc1c4114edad09d5fdeab68d0d0d1df58eec32c5f173e460d986aca40")

        html = (root / "index.html").read_text()
        self.assertIn(",".join(ids), html)
        self.assertIn("".join(p["first"] for p in rows), html)
        self.assertIn(key["study_id"], html)
        for name in (*manifest["sources"], *manifest["pipeline"]["views"]):
            self.assertNotIn(name, html)
        with (root / "scores.csv").open(newline="") as file:
            self.assertEqual(list(csv.reader(file)), [["pair", "choice", "notes"]] + [[i, "", ""] for i in ids])
        actual = {file.name: b20_pack.digest(file) for file in (root / "pairs").iterdir()}
        self.assertEqual(actual, manifest["jpeg_sha256"])
        self.assertEqual(set(actual), {f"{i}-{side}.jpg" for i in ids for side in "AB"})
