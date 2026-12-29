"""Verify the reviewed bytes and the feedback loop against the frozen B21 pool."""
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from color_tools.perceptual_grade_lut_fit import b20_pack, b21_pack, b21_selection


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = Path(os.environ["B21_REVIEW"])
        cls.key = json.loads((cls.site / "reveal/key.json").read_text())
        cls.manifest = json.loads((cls.site / "reveal/manifest.json").read_text())
        cls.delivery = json.loads(Path(os.environ["B21_SELECTION"]).read_text())
        cls.pool = json.loads(Path(os.environ["B21_POOL"]).read_text())
        cls.rows = list(b21_pack.candidates(cls.pool))

    def test_study_and_split(self):
        m = dict(self.manifest)
        identifier = m.pop("study_id")
        self.assertEqual(identifier, self.delivery["study_id"])
        self.assertEqual(identifier, self.key["study_id"])
        self.assertEqual(identifier, b21_pack.fingerprint([m, self.key["pairs"]]))
        self.assertEqual(m, self.delivery["manifest"])
        self.assertEqual(len(self.pool["reserved"]), 18)
        self.assertEqual(b21_selection.holdout(self.pool["sources"]), self.pool["reserved"])
        self.assertEqual(self.pool["pool_id"], m["pool_id"])
        pool = dict(self.pool)
        digest = pool.pop("pool_id")
        self.assertEqual(digest, b21_pack.fingerprint(pool))
        pairs = self.key["pairs"]
        self.assertEqual(len(pairs), len({r["candidate"] for r in pairs}))
        images = m["jpeg_sha256"]
        self.assertEqual(len({tuple(sorted(images[f"{p['pair']}-{side}.jpg"] for side in "AB"))
                              for p in pairs}), len(pairs))
        self.assertTrue(1 <= len(pairs) <= 96)
        if m["round"] == 1:
            self.assertEqual(len(pairs), 96)
            self.assertEqual(len({(r["source"], r["comparison"]) for r in pairs}), len(pairs))
            directions = {}
            for row in self.rows:
                name = row["comparison"]
                if name.endswith("-geometry") or "-density-" in name:
                    directions.setdefault(name, Counter())
            self.assertEqual(len(directions), 13)
            lookup = {row["candidate"]: row for row in self.rows}
            for pair in pairs:
                if pair["comparison"] in directions:
                    directions[pair["comparison"]][lookup[pair["candidate"]]["density"]] += 1
            for name, counts in directions.items():
                limit = .35 if name.endswith("-geometry") else .65
                self.assertEqual(set(counts), {-limit, limit}, name)
                self.assertLessEqual(abs(counts[-limit] - counts[limit]), 1, name)
            self.assertEqual({r["view_id"] for r in pairs}, set(m["pipeline"]["views"]))
        self.assertLessEqual(max(Counter(p["source"] for p in pairs).values()), 6 if m["final"] else 3)
        for p in pairs:
            self.assertEqual(p["source"] in self.pool["reserved"], m["final"])
        for field in ("first", "variant_side"):
            sides = Counter(row[field] for row in pairs)
            self.assertLessEqual(abs(sides["A"] - sides["B"]), 1)

    def test_images(self):
        m = self.manifest
        directory = self.site / "pairs"
        self.assertEqual({p.name for p in directory.iterdir()}, set(m["jpeg_sha256"]))
        self.assertFalse(list(self.site.rglob("*.exr")))
        lookup = {r["candidate"]: r for r in self.rows}
        for item in self.key["pairs"]:
            row = lookup[item["candidate"]]
            scene = self.pool["sources"][item["source"]]
            self.assertTrue(row["frame_fraction"] >= m["screen"]["minimum"] or
                            row["local_fraction"] >= m["screen"]["local_minimum"])
            for label in "AB":
                name = f"{item['pair']}-{label}.jpg"
                role = row["roles"][0 if label == item["variant_side"] else 1]
                self.assertEqual(self.pool["settings"][role], item[label])
                digest = b20_pack.digest(directory / name)
                self.assertEqual(digest, m["jpeg_sha256"][name])
                self.assertEqual(digest, scene["jpeg_sha256"][f"{row['view']}-{role}"])
                with Image.open(directory / name) as image:
                    self.assertEqual(image.size, (scene["width"], scene["height"]))
                    self.assertEqual((image.format, image.mode), ("JPEG", "RGB"))
                    self.assertEqual(sha256(image.info["icc_profile"]).hexdigest(), m["pipeline"]["icc_sha256"])
                    image.verify()

    def test_exported_sources(self):
        catalog = Path(os.environ["B21_CATALOG"])
        with catalog.open(newline="") as stream:
            frames = list(csv.DictReader(stream))
        self.assertEqual(len(frames), len(self.pool["sources"]))
        for row in frames:
            source = self.pool["sources"][row["source"]]
            for field in ("cohort", "source_space", "url", "sha256"):
                self.assertEqual(row[field], source[field])
        self.assertEqual(len({row["sha256"] for row in frames}), len(frames))

    def test_round_trip_synthetic_scores_only(self):
        # Exercise multiple rounds without publishing votes or evaluating a design.
        reserved = self.pool["reserved"]
        chosen = b21_selection.select(self.rows, reserved, [])
        packet = b21_pack.packet(self.pool, chosen, 1, False)
        # Keep the inventory, first-round stimulus and assignment stable
        # even when the current packet is a subsequent adaptive round.
        self.assertEqual(packet["study_id"],
                         "a27f86881fd0636d6900ebef17896958c92b86f35610eea3793e318fe4e028b7")
        scores = [dict(pair=p["pair"], choice=p["variant_side"], notes="technical fixture")
                  for p in packet["pairs"]]
        data = dict(study_id=packet["study_id"], scores=scores)
        resolved = b21_pack.resolve(data, chosen, packet)
        self.assertTrue(all(row["choice"] == "left" for row in resolved))
        for invalid in (dict(data, study_id="another"), dict(data, scores=scores[1:]),
                        dict(data, scores=scores + scores[:1]),
                        dict(data, scores=[dict(scores[0], choice="")] + scores[1:])):
            with self.assertRaises(ValueError):
                b21_pack.resolve(invalid, chosen, packet)
        with TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "B21-round-001-scores.json"
            b20_pack.write_json(path, data)
            b21_pack.plan(self.pool, [path], None, folder)
            feedback = json.loads((folder / "feedback.json").read_text())
            self.assertEqual(len(feedback), len(scores))
            for comment, pair in zip(feedback, packet["pairs"], strict=True):
                self.assertEqual(comment["choice"], pair["variant_side"])
                self.assertEqual(comment["notes"], "technical fixture")
                for side in "AB":
                    self.assertEqual(comment[side], pair[side])
            second = json.loads((folder / "selection.json").read_text())
            self.assertEqual(second["manifest"]["round"], 2)
            self.assertTrue(second["pairs"])
            self.assertNotEqual(second["study_id"], packet["study_id"])
            self.assertFalse(set(second["renders"]) & set(reserved))
            self.assertFalse({r["candidate"] for r in resolved} & {p["candidate"] for p in second["pairs"]})

    def test_final_confirmation_and_no_evident_pairs(self):
        # Keep only one direct matchup in a small fixture. Same votes on
        # reserved scenes must not change the development shortlist.
        pool = dict(self.pool)
        row = next(r for r in self.rows if r["head_to_head"])
        index = int(row["candidate"].split("/")[-1])
        source = pool["sources"][row["source"]]
        view = row["view"]
        pool["sources"] = {
            name: dict(source, evidence=[[view, index, 1., 1.]], jpeg_sha256={
                f"{view}-{role}": b21_pack.fingerprint([name, role]) for role in row["roles"]
            }) for name in ("seen", "fresh")
        }
        pool["reserved"] = ["fresh"]
        with TemporaryDirectory() as root:
            folder = Path(root)

            def select(scores, final=None):
                b21_pack.plan(pool, scores, final, folder)
                return (json.loads((folder / "selection.json").read_text()),
                        json.loads((folder / "analysis.json").read_text()))

            def score(delivery, choice):
                path = folder / (delivery["manifest"]["label"] + "-scores.json")
                b20_pack.write_json(path, dict(study_id=delivery["study_id"], scores=[
                    dict(pair=p["pair"], choice=choice, notes="") for p in delivery["pairs"]
                ]))
                return path

            first, _ = select([])
            self.assertEqual(list(first["renders"]), ["seen"])
            initial = score(first, "A")
            final, before = select([initial], 2)
            self.assertTrue(final["manifest"]["final"])
            self.assertEqual(list(final["renders"]), ["fresh"])
            feedback = score(final, "Same")
            done, after = select([initial, feedback], 2)
            self.assertEqual(before["finalists"], after["finalists"])
            self.assertEqual(after["final_verdict"]["status"], "tie")
            self.assertFalse(done["pairs"])
            pool["sources"]["fresh"]["evidence"] = []
            unavailable, analysis = select([initial], 2)
            self.assertFalse(unavailable["pairs"])
            self.assertEqual(analysis["final_verdict"]["status"], "tie")
