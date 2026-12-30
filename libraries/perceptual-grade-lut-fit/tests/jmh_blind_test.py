"""Selection, full JPEG recheck, public isolation and equal-scene preference summaries."""
from collections import Counter
from itertools import combinations, product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from color_tools.perceptual_grade_lut_fit import jmh_blind as blind


def inventory():
    groups = product(range(18), combinations(["current", "fixed-input-1", "crossing-6"], 2), [-1, 1])
    return [dict(id=f"pair-{i}", left=a, right=b, source=f"{frame}.exr", look=f"look-{i % 5}",
                 frame=.01, local=.1, evident=True, direction=sign) for i, (frame, (a, b), sign) in enumerate(groups)]


class JMhBlindTest(unittest.TestCase):
    def test_balanced_repeated_selection(self):
        rows = inventory()
        plan = blind.select(dict(candidates=rows))
        self.assertEqual(blind.select(dict(candidates=rows[::-1])), plan)
        self.assertEqual(len(plan["candidates"]), blind.TARGET + blind.RESERVE)
        chosen = blind.choose(plan["candidates"], 36)
        self.assertEqual(len(chosen), 36)
        self.assertEqual(set(Counter(blind.group(r) for r in chosen).values()), {6})
        self.assertEqual(len({r["source"] for r in chosen}), 18)
        self.assertEqual(len(blind.choose([dict(r, stimulus="duplicate") for r in rows], 36)), 1)
        for bad in (dict(rows[0], frame=0.), dict(rows[0], direction=0), dict(rows[0], left=rows[0]["right"])):
            with self.assertRaises(ValueError):
                blind.select(dict(candidates=[bad]))
        with self.assertRaises(ValueError):
            blind.select(dict(candidates=rows + rows[:1]))

    def test_full_size_screen_overrides_preview(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rows = inventory()[:2]
            plan = blind.select(dict(candidates=rows))
            images = {}
            for i, role in enumerate(blind.ROLES):
                name = role + ".jpg"
                images[role] = name
                Image.new("RGB", (88, 80), (i * 50,) * 3).save(root / name, icc_profile=b"test profile")
            a = dict(rows[0], images=images, frame=1., local=1.)
            b = dict(rows[1], images=dict(images, left2=images["right2"]), frame=0., local=0., evident=False)
            recipe = root / "replay.json"
            recipe.write_text(json.dumps(dict(candidates=[a, b])))
            key, summary = blind.finalize(plan, [root])
            self.assertEqual(summary["shortfall"], 35)
            self.assertEqual(summary["review_pairs"], 1)
            self.assertEqual(key["pairs"][0]["id"], a["id"])
            blind.check_key(key)
            recipe.write_text(json.dumps(dict(candidates=[a, dict(b, frame=.01, evident=True)])))
            with self.assertRaisesRegex(ValueError, "evidence"):
                blind.finalize(plan, [root])
            recipe.write_text(json.dumps(dict(candidates=[a, dict(b, images=dict(images, original="../image.jpg"))])))
            with self.assertRaisesRegex(ValueError, "image path"):
                blind.finalize(plan, [root])

    def test_results(self):
        pairs = [dict(pair=f"{i:03d}", source=f"{i // 3}.exr", comparison="a vs b", look="reset",
                      direction="deeper", A="a" if i % 2 else "b", B="b" if i % 2 else "a") for i in range(1, 6)]
        study = blind.fingerprint([blind.LABEL, pairs])
        key = dict(label=blind.LABEL, study_id=study, pairs=pairs)
        votes = [dict(pair=r["pair"], choice=c, notes='A, "fine"\n记录') for r, c in
                 zip(pairs, ["A", "B", "Same", "Tie", "Neither"], strict=True)]
        def resolve(rows):
            return blind.resolve(key, dict(study_id=study, scores=rows))
        actual = resolve(votes[::-1])
        self.assertEqual([r["result"] for r in actual], ["a", "a", "Same", "Tie", "Neither"])
        self.assertEqual(actual[0]["notes"], votes[0]["notes"])
        totals = blind.report(actual)["by_comparison"]["a vs b"]
        self.assertEqual(totals["votes"]["a"], 2)
        self.assertEqual(totals["scene_weighted"]["a"], 1.)
        self.assertAlmostEqual(sum(totals["scene_weighted"].values()), 2.)
        for invalid in (votes[1:], votes + votes[:1], [dict(votes[0], choice="")] + votes[1:]):
            with self.assertRaises(ValueError):
                resolve(invalid)
        with self.assertRaises(ValueError):
            blind.resolve(key, dict(study_id="another run", scores=votes))


@unittest.skipUnless("JMH_REVIEW" in os.environ, "Run the packet target for the actual study")
class JMhBlindPacketTest(unittest.TestCase):
    def test_public_directory(self):
        root = Path(os.environ["JMH_REVIEW"])
        key = blind.read(Path(os.environ["JMH_KEY"]))
        blind.check_key(key)
        self.assertLessEqual(len(key["pairs"]), blind.TARGET)
        self.assertEqual({p.name for p in root.iterdir()}, {"index.html", "scores.csv", "pairs"})
        html = (root / "index.html").read_text()
        self.assertNotRegex(html, r"__\w+__|\.exr|fixed-(input|tangent)|linear-(input|tangent)|crossing-|key\.json")
        self.assertIn(key["study_id"], html)
        names, stimuli = set(), set()
        for pair in key["pairs"]:
            paths = {name: root / "pairs" / (pair["pair"] + "-" + name + ".jpg") for name in blind.VIEWS}
            names.update(p.name for p in paths.values())
            self.assertEqual({name: blind.digest(p) for name, p in paths.items()}, pair["hashes"])
            strong = tuple(sorted(pair["hashes"][view] for view in ("A2", "B2")))
            self.assertNotIn(strong, stimuli)
            self.assertNotEqual(*strong)
            stimuli.add(strong)
            self.assertTrue(pair["frame"] >= .005 or pair["local"] >= .5)
            self.assertIn(json.dumps({k: pair[k] for k in ("pair", "direction", "first")}), html)
            for path in paths.values():
                with Image.open(path) as frame:
                    self.assertTrue(frame.info.get("icc_profile"))
                    frame.verify()
        self.assertEqual(names, {p.name for p in (root / "pairs").iterdir()})
