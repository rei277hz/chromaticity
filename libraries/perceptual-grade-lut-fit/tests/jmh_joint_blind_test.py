"""Audit the visibility gates, matched design, private votes and anonymous public packet."""
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import jmh_joint_blind as blind, jmh_joint_evidence as measurement


def bracket(sign=1):
    return {role: np.full((32, 32, 3), .5 + sign * delta)
            for role, delta in zip(blind.base.ROLES, (0., .02, .05, .05, .10), strict=True)}


def inventory():
    rows = []
    for i, (control, sign, scene, look) in enumerate(product(("brightness", "toe"), (1, -1), range(18), ("xyz", "print"))):
        effect = measurement.evidence(bracket(blind.orientation(control, sign)), control, sign, 128)
        rows.append(dict(id=f"test-{i}", source=f"{scene}.exr", left="a", right="b", look=look,
                         control=control, direction=sign, **effect))
    return rows


class BlindTests(unittest.TestCase):
    def test_visibility_is_checked_against_original(self):
        labs = bracket()
        for name, sign in (("toe", -1), ("brightness", 1)):
            self.assertTrue(measurement.evidence(labs, name, sign, 128)["eligible"])
            self.assertFalse(measurement.evidence(labs, name, -sign, 128)["eligible"])
            for changes in (dict(left1=labs["original"]), dict(left2=labs["left1"]),
                            dict(right2=labs["left2"]), dict(left1=labs["right2"]),
                            dict(right1=bracket(-1)["left1"])):
                self.assertFalse(measurement.evidence(labs | changes, name, sign, 128)["eligible"])
        with self.assertRaises(ValueError):
            measurement.evidence(labs | {"left2": labs["left2"][:4]}, "brightness", 1, 128)
        with self.assertRaises(ValueError):
            measurement.evidence(labs, "shadow", 1, 128)

    def test_coverage_and_shortfalls(self):
        rows = inventory()
        chosen = blind.choose(rows)
        self.assertEqual(chosen, blind.choose(rows[::-1]))
        self.assertEqual(Counter(map(blind.group, chosen)), dict.fromkeys(blind.GROUPS, 9))
        self.assertEqual({r["look"] for r in chosen}, {"xyz", "print"})
        self.assertEqual(len(blind.choose([dict(r, stimulus="duplicate") for r in rows])), 1)
        self.assertEqual(len(blind.choose(rows[:30])), 9)
        with self.assertRaises(ValueError):
            blind.finalize(dict(candidates=rows + rows[:1]), [], {})
        key, summary = blind.finalize(dict(candidates=[], decision_sha256="test"), [], {})
        self.assertEqual(summary["shortfall"], 36)
        with self.assertRaises(ValueError):
            blind.check_key(key)

    def test_delivered_jpegs_are_authoritative(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rows = inventory()[:2]
            images = {}
            for i, role in enumerate(blind.base.ROLES):
                name = role + ".jpg"
                images[role] = name
                Image.new("RGB", (88, 80), (i * 50,) * 3).save(root / name, icc_profile=b"test profile")
            replay = []
            for row, names in zip(rows, [images, dict(images, left1=images["original"])], strict=True):
                _, evidence = blind.inspect({k: root / v for k, v in names.items()}, row)
                replay.append(dict(row, images=names, **evidence))
            plan = dict(candidates=replay, decision_sha256="test")
            recipe = root / "replay.json"
            recipe.write_text(json.dumps(dict(candidates=replay[:1])))
            case = rows[0]["id"]
            with self.assertRaisesRegex(ValueError, "Missing"):
                blind.finalize(plan, [root], {})
            rejected, _ = blind.finalize(plan, [root], {case: measurement.evidence(bracket(-1), "brightness", 1, 128)})
            self.assertEqual(rejected["pairs"], [])
            passing = {case: measurement.evidence(bracket(), "brightness", 1, 128)}
            key, summary = blind.finalize(plan, [root], passing)
            self.assertEqual(summary["decision_sha256"], plan["decision_sha256"])
            self.assertEqual(summary["by_control_direction"]["brightness / lighter"],
                             dict(replayed=2, jpeg=1, eligible=1, selected=1))
            self.assertEqual(summary["shortfall"], 35)
            self.assertEqual(summary["delivered"]["failures"]["small_ineffective"], 1)
            self.assertEqual(key["pairs"][0]["id"], rows[0]["id"])
            blind.check_key(key)
            replay[0]["local"] = .9
            with self.assertRaisesRegex(ValueError, "evidence"):
                blind.finalize(plan, [root], passing)

    def test_effectiveness_is_separate_from_preference(self):
        pairs = [dict(pair=f"{i:03d}", source=f"{i // 3}.exr", comparison="a vs b", look="reset",
                      direction="deeper", control="toe", A="a" if i % 2 else "b", B="b" if i % 2 else "a")
                 for i in range(1, 6)]
        study = blind.base.fingerprint([blind.LABEL, pairs])
        key = dict(label=blind.LABEL, study_id=study, pairs=pairs)
        votes = [dict(pair=r["pair"], choice=c, small="B", large="Both", notes='A, "fine"\n记录') for r, c in
                 zip(pairs, ["A", "B", "Same", "Tie", "Neither"], strict=True)]

        def resolve(rows):
            return blind.resolve(key, dict(study_id=study, scores=rows))

        actual = resolve(votes[::-1])
        self.assertEqual([r["result"] for r in actual], ["a", "a", "Same", "Tie", "Neither"])
        self.assertEqual(actual[0]["effective"]["small"], ["b"])
        self.assertEqual(actual[0]["notes"], votes[0]["notes"])
        totals = blind.report(actual)["by_comparison"]["toe / a vs b"]
        self.assertEqual(totals["votes"]["a"], 2)
        self.assertEqual(totals["scene_weighted"]["a"], 1.)
        self.assertAlmostEqual(sum(totals["scene_weighted"].values()), 2.)
        self.assertEqual(totals["effectiveness"]["small"]["a"]["effective"], 2)
        self.assertEqual(totals["effectiveness"]["large"]["b"]["effective"], 5)
        for invalid in (votes[1:], votes + votes[:1], [dict(votes[0], small="")] + votes[1:]):
            with self.assertRaises(ValueError):
                resolve(invalid)
        with self.assertRaises(ValueError):
            blind.resolve(key, dict(study_id="another run", scores=votes))


@unittest.skipUnless("JMH_REVIEW" in os.environ, "Run the packet target for the actual study")
class PacketTests(unittest.TestCase):
    def test_public_directory(self):
        root = Path(os.environ["JMH_REVIEW"])
        key = blind.base.read(Path(os.environ["JMH_KEY"]))
        blind.check_key(key)
        self.assertLessEqual(len(key["pairs"]), blind.TARGET)
        self.assertEqual({p.name for p in root.iterdir()}, {"index.html", "scores.csv", "pairs"})
        html = (root / "index.html").read_text()
        self.assertNotRegex(html, r"__\w+__|\.exr|key\.json|crossing-|secant-|bounded-")
        self.assertIn(key["study_id"], html)
        names, stimuli = set(), set()
        for pair in key["pairs"]:
            paths = {name: root / "pairs" / (pair["pair"] + "-" + name + ".jpg") for name in blind.base.VIEWS}
            names.update(p.name for p in paths.values())
            self.assertEqual({name: blind.base.digest(p) for name, p in paths.items()}, pair["hashes"])
            strong = tuple(sorted(pair["hashes"][view] for view in ("A2", "B2")))
            self.assertNotIn(strong, stimuli)
            self.assertNotEqual(*strong)
            stimuli.add(strong)
            self.assertTrue(pair["frame"] >= .005 or pair["local"] >= .5)
            self.assertTrue(all(e["visible"] for e in pair["effect"].values()))
            self.assertIn(json.dumps({k: pair[k] for k in ("pair", "control", "direction", "first")}), html)
            for path in paths.values():
                with Image.open(path) as frame:
                    self.assertTrue(frame.info.get("icc_profile"))
                    frame.verify()
        self.assertEqual(names, {p.name for p in (root / "pairs").iterdir()})
