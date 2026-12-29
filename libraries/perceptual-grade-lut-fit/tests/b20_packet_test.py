"""Technical coverage, blinding and file integrity for the B20 review."""
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import unittest

from PIL import Image, JpegImagePlugin

from color_tools.perceptual_grade_lut_fit import b20_pack as pack


ROOT = Path(os.environ["B20_REVIEW"])
COLOR = Path(os.environ["B20_COLOR"])
SIZES = {
    "SRIC_arri.01012.exr": (2048, 857),
    **{f"SRIC_vwg_gamut-mapping.0{n}.exr": (2048, h) for n, h in (
        (1004, 1152), (1008, 1152), (1011, 1080), (1013, 1317),
        (1014, 1152), (1015, 1152), (1020, 1080),
    )},
}


class B20PacketTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "reveal/manifest.json").read_text())
        cls.key = json.loads((ROOT / "reveal/key.json").read_text())
        cls.pairs = cls.key["pairs"]
        cls.views = cls.manifest["pipeline"]["views"]

    def test_frozen_review(self):
        # One digest covers the EXRs, pipeline, controls, JPEGs, order, side
        # assignments and starting views. A changed stimulus needs a new review.
        self.assertEqual(self.manifest["study_id"],
                         "07b07d33495c4235c3e4fa09a2b40107efbae77e308d4902e1310f7be397e68b")

    def test_study_binding_and_blinding(self):
        manifest = self.manifest.copy()
        study = manifest.pop("study_id")
        self.assertEqual(study, self.key["study_id"])
        self.assertEqual(study, sha256(json.dumps([manifest, self.pairs], sort_keys=True).encode()).hexdigest())
        self.assertEqual(set(manifest["sources"]), set(SIZES))
        self.assertEqual(set(self.views), {"Khronos", "AgX", "ACES", "OpenDRT"})
        html = (ROOT / "index.html").read_text()
        self.assertIn(study, html)
        self.assertIn("".join(p["first"] for p in self.pairs), html)
        self.assertNotIn("__B20_", html)
        for identifier in (*SIZES, *self.views):
            self.assertNotIn(identifier, html)
        with (ROOT / "scores.csv").open(newline="") as scores:
            self.assertEqual(list(csv.reader(scores)), [["pair", "choice", "notes"]] +
                             [[f"{i:03d}", "", ""] for i in range(1, 385)])

    def test_balanced_complete_study(self):
        self.assertEqual(len(self.pairs), 384)
        views = [v[3] for v in self.views.values()]
        variants = list(product(("power", "pivot", "tail"), (-.75, .75)))
        observations = []
        for start in range(0, 384, 32):
            block = self.pairs[start:start+32]
            self.assertCountEqual([(p["source"], p["view"]) for p in block], product(SIZES, views))
            self.assertEqual(Counter(p["comparison"] for p in block), {"fixed": 16, "matched": 16})
            initials, shapes = Counter(), Counter()
            for p in block:
                self.assertEqual(sum(p[side]["family"] == "original" for side in "AB"), 1)
                side = "B" if p["A"]["family"] == "original" else "A"
                initials[side, p["first"]] += 1
                shaped = p[side]
                original = p["A" if side == "B" else "B"]
                self.assertEqual((shaped["strength"], shaped["knee"]), (.72, .55))
                self.assertEqual(original["shape"], 0.)
                self.assertEqual((original["strength"], original["knee"]) == (.72, .55),
                                 p["comparison"] == "fixed")
                for member in (shaped, original):
                    self.assertEqual((member["density"], member["saturation"]), (0., 0.))
                variant = shaped["family"], shaped["shape"]
                shapes[variant] += 1
                observations.append((p["source"], p["view"], variant, p["comparison"]))
            self.assertEqual(initials, {pair: 8 for pair in product("AB", repeat=2)})
            self.assertEqual(sorted(shapes.values()), [5, 5, 5, 5, 6, 6])
        self.assertCountEqual(observations, product(SIZES, views, variants, ("fixed", "matched")))

    def test_schedule_replay_and_repeat_spacing(self):
        sources = self.manifest["sources"]
        schedule = list(pack.assignments(sources, self.views))
        self.assertEqual(schedule, list(pack.assignments(reversed(sources), reversed(self.views))))
        last, images = {}, {}
        for i, (row, p) in enumerate(zip(schedule, self.pairs, strict=True), 1):
            source, name, comparison, roles, first = row
            self.assertEqual((p["pair"], p["source"], p["comparison"], p["first"]),
                             (f"{i:03d}", source, comparison, first))
            self.assertEqual((p["view"], p["gamut"]), (self.views[name][3], self.views[name][0]))
            if i > 1:
                self.assertNotEqual(schedule[i-2][0], source)
            if (source, name) in last:
                self.assertGreaterEqual(i - last[source, name], 25)
            last[source, name] = i
            for side, role in zip("AB", roles, strict=True):
                self.assertEqual(p[side], sources[source]["settings"][role])
                digest = self.manifest["jpeg_sha256"][f"{i:03d}-{side}.jpg"]
                key = source, name, role
                if key in images:
                    prev, prior = images[key]
                    self.assertEqual(prior, digest)
                    if role != "fixed":
                        self.assertGreaterEqual(i - prev, 185)
                images[key] = i, digest
        self.assertEqual(len(images), 8 * 4 * 13)

    def test_jpegs(self):
        expected = {f"{i:03d}-{side}.jpg" for i in range(1, 385) for side in "AB"}
        self.assertEqual({p.name for p in (ROOT / "pairs").iterdir()}, expected)
        self.assertEqual(set(self.manifest["jpeg_sha256"]), expected)
        profile = (COLOR / "icc/srgb_rec709_display.icc").read_bytes()
        decoded = set()
        for p in self.pairs:
            source = p["source"]
            recipe = self.manifest["sources"][source]
            self.assertEqual((recipe["width"], recipe["height"]), SIZES[source])
            for side in "AB":
                filename = f"{p['pair']}-{side}.jpg"
                path = ROOT / "pairs" / filename
                digest = pack.digest(path)
                self.assertEqual(digest, self.manifest["jpeg_sha256"][filename])
                if (source, digest) in decoded:
                    continue
                decoded.add((source, digest))
                with Image.open(path) as image:
                    image.load()
                    self.assertEqual((image.format, image.mode, image.size), ("JPEG", "RGB", SIZES[source]))
                    self.assertEqual(JpegImagePlugin.get_sampling(image), 0)
                    self.assertEqual(image.info["icc_profile"], profile)
                    self.assertTrue(all(set(q) == {1} for q in image.quantization.values()))
                    self.assertFalse(image.getexif())
                    self.assertNotIn("comment", image.info)
