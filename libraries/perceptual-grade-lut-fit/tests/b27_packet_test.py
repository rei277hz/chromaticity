"""Verify the B27 screen, blind offline site and scene-weighted human judgments."""
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
import unittest

from PIL import Image

from color_tools.perceptual_grade_lut_fit import b20_pack, b21_pack, b27_pack


class PacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review = Path(os.environ["B27_REVIEW"])
        cls.pool = b27_pack.read(Path(os.environ["B27_POOL"]))
        cls.delivery = b27_pack.read(Path(os.environ["B27_SELECTION"]))
        cls.summary = b27_pack.read(Path(os.environ["B27_SUMMARY"]))

    def test_complete_screen_and_balanced_selection(self):
        delivery, summary = b27_pack.review(self.pool)
        self.assertEqual(delivery, self.delivery)
        self.assertEqual(summary, self.summary)
        self.assertEqual((summary["sources"], summary["screened"]), (100, 1600))
        self.assertEqual(self.pool["screen"], dict(block=4, distance=.025, minimum=.005,
                                                  local_blocks=16, local_minimum=.5))
        pairs = delivery["pairs"]
        self.assertTrue(0 < len(pairs) <= min(64, summary["distinct_pairs"]))
        self.assertEqual(len(pairs), summary["review_pairs"])
        seen, groups = defaultdict(list), defaultdict(list)
        images = set()
        for i, p in enumerate(pairs):
            name, view, d = p["source"], p["view_id"], p["density"]
            self.assertEqual(p["pair"], f"{i + 1:03d}")
            self.assertIn(d, (-.4, -.2, .2, .4))
            self.assertEqual({p[side]["law"] for side in "AB"}, {"relative", "absolute"})
            for side in "AB":
                self.assertEqual((p[side]["strength"], p[side]["knee"], p[side]["density"]), (.72, .55, d))
            evidence = self.pool["sources"][name]["evidence"][view][str(d)]
            self.assertEqual(p["screen"], evidence)
            self.assertTrue(evidence["frame"] >= .005 or evidence["local"] >= .5)
            jpeg = frozenset(delivery["manifest"]["jpeg_sha256"][f"{p['pair']}-{side}.jpg"] for side in "AB")
            self.assertEqual(len(jpeg), 2)
            self.assertNotIn(jpeg, images)
            images.add(jpeg)
            if seen[name]:
                self.assertEqual(len(seen[name]), 1)
                previous, first = seen[name][0]
                self.assertGreaterEqual(i - previous, len(pairs) // 2)
                self.assertTrue(first["view_id"] != view or first["density"] * d < 0)
            seen[name].append((i, p))
            groups[view, d].append(p)
        self.assertEqual(len(seen), summary["review_scenes"])
        shown_first = Counter(p[p["first"]]["law"] for p in pairs)
        self.assertLessEqual(abs(shown_first["relative"] - shown_first["absolute"]), 1, shown_first)
        for group in [pairs, *groups.values()]:
            for count in (sum(p["A"]["law"] == "relative" for p in group), sum(p["first"] == "A" for p in group)):
                self.assertLessEqual(abs(len(group) - 2 * count), 1)

    def test_quota_and_shortage(self):
        def case(name, view, d, stimulus):
            return dict(source=name, view=view, density=d, stimulus=stimulus, comparison=f"{view}/{d}")

        rows = [case(i, view, d, (i, view, d)) for i in range(100)
                for view in b27_pack.VIEWS for d in b27_pack.DENSITIES]
        chosen = b27_pack.select(rows)
        self.assertEqual(len({r["source"] for r in chosen}), 64)
        self.assertEqual(set(Counter(r["comparison"] for r in chosen).values()), {4})
        # A shortage in every other group can be filled from this one.
        self.assertEqual(len(b27_pack.select(rows[::16])), 64)
        self.assertEqual(b27_pack.select([]), [])
        same = [case("photo", "AgX", d, d) for d in (.2, .4)]
        self.assertEqual(len(b27_pack.select(same)), 1)
        opposite = case("photo", "AgX", -.2, -.2)
        other = case("photo", "ACES", .4, "other")
        self.assertEqual(len(b27_pack.select(same + [opposite, other])), 2)
        self.assertEqual(len(b27_pack.select([other, dict(other, source="duplicate")])), 1)

    def test_full_frames_and_private_key(self):
        key = b27_pack.read(Path(os.environ["B27_KEY"]))
        manifest = b27_pack.read(Path(os.environ["B27_MANIFEST"]))
        self.assertEqual(manifest.pop("study_id"), self.delivery["study_id"])
        self.assertEqual(manifest, self.delivery["manifest"])
        self.assertEqual(key["study_id"], b21_pack.fingerprint([manifest, key["pairs"]]))
        self.assertEqual(key["pairs"], self.delivery["pairs"])
        self.assertEqual({p.name for p in self.review.iterdir()}, {"index.html", "README.md", "scores.csv", "pairs"})
        self.assertEqual({p.name for p in (self.review / "pairs").iterdir()}, manifest["jpeg_sha256"].keys())
        for item in key["pairs"]:
            name = item["source"]
            scene = self.pool["sources"][name]
            for side in "AB":
                role, = [k for k, v in self.pool["settings"].items() if v == item[side]]
                request = item["view_id"] + "-" + role
                digest = scene["jpeg_sha256"][request]
                filename = f"{item['pair']}-{side}.jpg"
                photo = self.review / "pairs" / filename
                self.assertEqual(self.delivery["renders"][name][request], digest)
                self.assertEqual(manifest["jpeg_sha256"][filename], digest)
                self.assertEqual(b20_pack.digest(photo), digest)
                with Image.open(photo) as image:
                    self.assertEqual(image.size, (scene["width"], scene["height"]))
                    self.assertEqual((image.format, image.mode), ("JPEG", "RGB"))
                    self.assertEqual(sha256(image.info["icc_profile"]).hexdigest(), manifest["pipeline"]["icc_sha256"])
                    image.verify()

    def test_scoring_and_invalid_sheets(self):
        rows = [dict(pair=p["pair"], choice="A" if p["A"]["law"] == "relative" else "B", notes="✓")
                for p in self.delivery["pairs"]]
        data = dict(study_id=self.delivery["study_id"], scores=rows[::-1])
        votes = b27_pack.resolve(self.delivery, data)
        self.assertTrue(all(v["result"] == "relative" and v["notes"] == "✓" for v in votes))
        total = b27_pack.report(votes)["overall"]
        self.assertEqual(total["judgments"]["relative"], len(rows))
        self.assertEqual(total["scene_weighted"]["relative"], self.summary["review_scenes"])
        for bad in (dict(data, study_id="other"), dict(data, scores=rows[1:]), dict(data, scores=rows + rows[:1]),
                    dict(data, scores=[dict(rows[0], choice="")] + rows[1:])):
            with self.assertRaises(ValueError):
                b27_pack.resolve(self.delivery, bad)

    def test_scene_weighted_outcomes(self):
        judgments = [dict(source=i // 2, density=(-.2, .4)[i % 2], view_id=("ACES", "AgX")[i % 2], result=choice)
                     for i, choice in enumerate(("relative", "Neither", "Same", "Tie", "absolute"))]
        report = b27_pack.report(judgments)
        self.assertEqual(report["overall"]["scene_weighted"],
                         dict(relative=.5, absolute=1, Same=.5, Tie=.5, Neither=.5))
        self.assertEqual(report["overall"]["scenes"], 3)
        self.assertEqual(report["by_direction"]["negative"], report["by_density"]["-0.2"])
        self.assertEqual(report["by_magnitude"]["0.4"], report["by_view"]["AgX"])
        self.assertEqual(report["by_view_density"]["ACES/-0.2"]["scene_weighted"]["relative"], 1)
