"""Inspect every published Warp matching case, including the reference."""
from collections import Counter
import json
import os
from pathlib import Path
import unittest

from color_tools.perceptual_grade_lut_fit import jmh_density_review as review
from color_tools.perceptual_grade_lut_fit import b21_render, jmh_blind as blind, jmh_control_scenes as scenes


class DensityReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["JMH_REVIEW"])
        cls.key = blind.read(Path(os.environ["JMH_KEY"]))
        blind.check_key(cls.key, review.LABEL)

    def test_public_files_and_visibility(self):
        pairs = self.key["pairs"]
        self.assertEqual(len(pairs), review.TARGET)
        self.assertEqual(len({r["source"] for r in pairs}), 18)
        self.assertEqual(Counter(r["look"] for r in pairs), {"ACES": 18, "OpenDRT": 18})
        self.assertEqual(sorted(Counter(r["comparison"] for r in pairs).values()), [18, 18])
        self.assertEqual(sum(r["key"] == review.scenes.RED and r["direction"] == "increase"
                             for r in pairs), 12)
        self.assertEqual({p.name for p in self.root.iterdir()}, {"index.html", "scores.csv", "pairs"})
        html = (self.root / "index.html").read_text()
        self.assertNotRegex(html, r'__\w+__|\.exr|key\.json|"(?:current|linear|combined|quadratic)"')
        self.assertIn(self.key["study_id"], html)
        self.assertIn(json.dumps([{k: row[k] for k in ("pair", "instruction", "first")}
                                  for row in pairs], ensure_ascii=False), html)
        folder = self.root / "pairs"
        files, stimuli = set(), set()
        for row in pairs:
            self.assertEqual(row["first"], "R")
            names = review.assignment(row["left"])
            self.assertEqual(set(names.values()), {"O", "R1", "R2", "A1", "A2", "B1", "B2"})
            paths = {role: folder / f"{row['pair']}-{name}.jpg" for role, name in names.items()}
            files.update(paths.values())
            hashes, fractions = blind.inspect(paths)
            self.assertEqual({names[k]: v for k, v in hashes.items()}, row["hashes"])
            self.assertEqual(fractions, (row["frame"], row["local"]))
            self.assertTrue(scenes._evidence(*fractions)["evident"])
            stimulus = tuple(sorted([hashes["left2"], hashes["right2"]]))
            self.assertNotIn(stimulus, stimuli)
            stimuli.add(stimulus)
            ref = [scenes._reduced(paths[k]) for k in ("original", "reference2")]
            self.assertTrue(scenes._evidence(*b21_render.visibility(*ref))["evident"])
        self.assertEqual(set(folder.iterdir()), files)

    def test_scores_and_study_identity(self):
        choices = ("A", "B", "Same", "Tie", "Neither")
        votes = [dict(pair=r["pair"], choice=choices[i % len(choices)], notes="red")
                 for i, r in enumerate(self.key["pairs"])]
        scores = dict(study_id=self.key["study_id"], scores=votes[::-1])
        report, rows = review.analyze(self.key, scores)
        self.assertEqual(report["choices"], Counter(r["choice"] for r in votes))
        for vote, row in zip(votes, rows, strict=True):
            self.assertEqual(row["result"], row.get(vote["choice"], vote["choice"]))
            self.assertEqual(row["notes"], "red")
        for record in report["by_comparison"].values():
            self.assertAlmostEqual(sum(record["scene_weighted"].values()), record["scenes"])
        for bad in (dict(scores, study_id="other"), dict(scores, scores=votes + votes[:1]),
                    dict(scores, scores=[dict(votes[0], choice="")] + votes[1:])):
            with self.assertRaises(ValueError):
                review.analyze(self.key, bad)
        with self.assertRaises(ValueError):
            review.analyze(dict(self.key, pairs=self.key["pairs"][::-1]), scores)
