"""Check blind B23 selection, delivered pixels and the score-driven follow-up."""
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

from color_tools.perceptual_grade_lut_fit import b20_pack, b21_pack, b23_followup, b23_pack


def fixture(delivery, choose):
    rows = [dict(pair=p["pair"], choice=choose(p), notes="test only") for p in delivery["pairs"]]
    return dict(study_id=delivery["study_id"], scores=rows[::-1])


class PacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review = Path(os.environ["B23_REVIEW"])
        cls.pool = b23_pack.read(Path(os.environ["B23_POOL"]))
        cls.delivery = b23_pack.read(Path(os.environ["B23_SELECTION"]))
        cls.summary = b23_pack.read(Path(os.environ["B23_SUMMARY"]))

    def test_balanced_paired_selection(self):
        again, summary = b23_pack.first_round(self.pool)
        self.assertEqual(again, self.delivery)
        self.assertEqual(summary, self.summary)
        self.assertEqual(summary["screened"]["pairs"], 800)
        self.assertEqual(summary["groups"]["random"]["pairs"], 8)
        self.assertEqual(summary["review"]["pairs"], 48)
        self.assertEqual(summary["review"]["evident"], 25)
        self.assertEqual(set(summary["views"].values()), {6})
        scenes = {}
        for i, p in enumerate(again["pairs"]):
            source = p["source"]
            scene = scenes.setdefault(source, [])
            if scene:
                previous, first = scene[0]
                self.assertEqual(i - previous, 24)
                self.assertEqual(p["view_id"], first["view_id"])
                self.assertNotEqual(p["comparison"], first["comparison"])
                self.assertEqual(p["group"], first["group"])
            scene.append((i, p))
            keys = set(p["roles"].values())
            self.assertIn("reference", keys)
            self.assertEqual(len(keys & {"firm", "soft"}), 1)
            for field in ("strength", "knee", "density"):
                self.assertEqual(p["A"][field], p["B"][field])
            if p["group"] != "random":
                evidence = self.pool["sources"][source]["evidence"][p["view_id"]]
                self.assertEqual(any(r["evident"] for r in evidence.values()), p["group"] == "screened")
        self.assertEqual(len(scenes), 24)
        for role in ("firm", "soft"):
            cases = [p for p in again["pairs"] if role in p["roles"].values()]
            self.assertEqual(Counter(p["first"] for p in cases), {"A": 12, "B": 12})
            self.assertEqual(sum(p["roles"]["A"] == role for p in cases), 12)

    def test_delivered_full_frames(self):
        key = b23_pack.read(self.review / "reveal/key.json")
        manifest = b23_pack.read(self.review / "reveal/manifest.json")
        self.assertEqual(manifest.pop("study_id"), self.delivery["study_id"])
        self.assertEqual(manifest, self.delivery["manifest"])
        self.assertEqual(key["study_id"], b21_pack.fingerprint([manifest, key["pairs"]]))
        self.assertEqual(key["pairs"], self.delivery["pairs"])
        self.assertEqual(len(list((self.review / "pairs").iterdir())), 96)
        self.assertFalse(list(self.review.rglob("*.exr")))
        for item in key["pairs"]:
            scene = self.pool["sources"][item["source"]]
            for side, role in item["roles"].items():
                name = f"{item['pair']}-{side}.jpg"
                photo = self.review / "pairs" / name
                self.assertEqual(b20_pack.digest(photo), manifest["jpeg_sha256"][name])
                self.assertEqual(scene["jpeg_sha256"][item["view_id"] + "-" + role], manifest["jpeg_sha256"][name])
                with Image.open(photo) as image:
                    self.assertEqual(image.size, (scene["width"], scene["height"]))
                    self.assertEqual((image.format, image.mode), ("JPEG", "RGB"))
                    self.assertEqual(sha256(image.info["icc_profile"]).hexdigest(), manifest["pipeline"]["icc_sha256"])
                    image.verify()

    def test_no_preferences_and_invalid_scores(self):
        data = fixture(self.delivery, lambda p: ("Same", "Tie", "Neither")[int(p["pair"]) % 3])
        judgments = b23_pack.resolve(self.delivery, data)
        self.assertEqual(b23_pack.requests(judgments), {})
        empty, fits = b23_pack.second_round(self.pool, {}, [])
        self.assertFalse(empty["pairs"])
        report = b23_pack.report(judgments, fits, {})
        self.assertEqual(report["confirmed_scenes"], 0)
        self.assertEqual(report["counts"]["fixed-firm"].keys(), {"Same", "Tie", "Neither"})
        rows = data["scores"]
        for invalid in (dict(data, study_id="wrong"), dict(data, scores=rows[1:]),
                        dict(data, scores=rows + rows[:1]), dict(data, scores=[dict(rows[0], choice="")] + rows[1:])):
            with self.assertRaises(ValueError):
                b23_pack.resolve(self.delivery, invalid)

    def test_two_winners_on_real_scene(self):
        # Exercise a complete follow-up in a private test directory. These
        # synthetic choices never enter the study's score history.
        source = Path(os.environ["B23_SCENE"])

        def choose(p):
            if p["source"] != source.name:
                return "Same"
            return "B" if p["roles"]["A"] == "reference" else "A"

        votes = b23_pack.resolve(self.delivery, fixture(self.delivery, choose))
        jobs = b23_pack.requests(votes)
        self.assertEqual(set(jobs), {source.name})
        self.assertEqual(jobs[source.name]["winners"], ["firm", "soft"])
        with self.assertRaises(ValueError):
            b23_pack.second_round(self.pool, jobs, [])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(source=source, output_dir=root, cohort=self.pool["sources"][source.name]["cohort"],
                                   host=os.environ["B23_HOST"], opendrt=os.environ["B23_OPENDRT"],
                                   color=Path(os.environ["B23_COLOR"]))
            recipe = b23_followup.followup(args, jobs[source.name])
            second, fits = b23_pack.second_round(self.pool, jobs, [recipe])
            self.assertEqual(Counter(p["kind"] for p in second["pairs"]), {"direct": 1, "matched": 2, "repeat": 2})
            self.assertNotEqual(second["study_id"], self.delivery["study_id"])
            b21_pack.package(second, Path(os.environ["B23_STATIC"]), [root], root / "packet")
            self.assertTrue((root / "packet/index.html").is_file())
            self.assertIsNone(b23_pack.report(votes, fits, {})["confirmed_scenes"])

            def confirm(p):
                if p["comparison"] == "matched-soft":
                    return "Tie"
                return next(side for side, role in p["roles"].items() if role in ("firm", "soft"))

            followup = b23_pack.resolve(second, fixture(second, confirm))
            report = b23_pack.report(votes, fits, followup)
            self.assertEqual(report["scenes"][source.name]["confirmed"], ["firm"])
            self.assertEqual(report["confirmed_scenes"], 1)
            self.assertEqual(report["counts"]["matched-soft"], {"Tie": 1})
            recipe["jpeg_sha256"][recipe["view"] + "-firm"] = "invalid replay"
            with self.assertRaises(ValueError):
                b23_pack.second_round(self.pool, jobs, [recipe])
