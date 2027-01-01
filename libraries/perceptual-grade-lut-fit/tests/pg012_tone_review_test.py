"""Check the actual published Tone images, coverage, anonymity and vote decoding."""
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import unittest

from color_tools.perceptual_grade_lut_fit import (
    b21_render, jmh_blind as blind, jmh_control_scenes as screen, pg012_tone as tone,
    pg012_tone_review as review,
)


class ToneReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["JMH_REVIEW"])
        cls.key = blind.read(Path(os.environ["JMH_KEY"]))
        cls.previous = {}
        if "PREVIOUS_TONE_KEY" in os.environ:
            previous = blind.read(Path(os.environ["PREVIOUS_TONE_KEY"]))
            blind.check_key(previous, review.LABEL)
            cls.previous = {r["id"]: r for r in previous["pairs"]}
        cls.label = review.HK_LABEL if cls.previous else review.LABEL
        cls.models = ("jmh", tone.HK_VARIANT) if cls.previous else tone.CHARTS
        blind.check_key(cls.key, cls.label)
        cls.pairs = cls.key["pairs"]

    def test_balanced_anonymous_cases(self):
        self.assertEqual(len(self.pairs), 40)
        self.assertEqual(len({r["source"] for r in self.pairs}), 18)
        edits = {e["instruction"]: e for e in tone.edits()}
        self.assertEqual(Counter((r["instruction"], r["look"], r["donor"]) for r in self.pairs),
                         Counter(product(edits, ("ACES", "OpenDRT"), tone.CHARTS)))
        for r in self.pairs:
            self.assertEqual({k: r[k] for k in edits[r["instruction"]]}, edits[r["instruction"]])
            self.assertEqual({r["A"], r["B"]}, set(self.models))
        self.assertEqual(Counter((r["instruction"], r["first"], r[r["first"]]) for r in self.pairs),
                         Counter(product(edits, "AB", self.models)))
        if self.previous:
            self.assertEqual({r["id"] for r in self.pairs}, set(self.previous))
            self.assertNotEqual([r["id"] for r in self.pairs], list(self.previous))
        self.assertEqual({p.name for p in self.root.iterdir()}, {"index.html", "scores.csv", "pairs"})
        html = (self.root / "index.html").read_text()
        self.assertNotRegex(html, r'(?i)__\w+__|\.exr|key\.json|modcam16|jmh|hk55|"cam"|donor')
        self.assertIn(self.key["study_id"], html)
        self.assertIn(json.dumps([{k: r[k] for k in ("pair", "instruction", "first")}
                                  for r in self.pairs]), html)
        self.assertEqual((self.root / "scores.csv").read_text().splitlines(),
                         ["pair,choice,notes,study_id"] + [f"{r['pair']},,,{self.key['study_id']}"
                                                           for r in self.pairs])

    def test_screen_published_images(self):
        def baseline(r):
            side = "A" if r["A"] == "jmh" else "B"
            return [r["hashes"][name] for name in ("O", side + "1", side + "2")]

        folder = self.root / "pairs"
        files, stimuli = set(), set()
        for row in self.pairs:
            names = blind.assignment(row["left"])
            paths = {role: folder / f"{row['pair']}-{name}.jpg" for role, name in names.items()}
            files.update(paths.values())
            hashes, fractions = blind.inspect(paths)
            self.assertEqual({names[k]: v for k, v in hashes.items()}, row["hashes"])
            self.assertEqual(fractions, (row["frame"], row["local"]))
            if self.previous:
                previous = self.previous[row["id"]]
                self.assertEqual([row[k] for k in review.TRIAL], [previous[k] for k in review.TRIAL])
                self.assertEqual(baseline(row), baseline(previous))
            else:
                self.assertTrue(screen._evidence(*fractions)["evident"])
            stimulus = tuple(sorted((hashes["left2"], hashes["right2"])))
            self.assertNotIn(stimulus, stimuli)
            stimuli.add(stimulus)
            original = screen._reduced(paths["original"])
            for side in (("left2",) if self.previous else ("left2", "right2")):
                diff = b21_render.visibility(original, screen._reduced(paths[side]))
                self.assertTrue(screen._evidence(*diff)["evident"])
        self.assertEqual(len(files), 200)
        self.assertEqual(set(folder.iterdir()), files)

    def test_decode_complete_review(self):
        choices = ("A", "B", "Same", "Tie", "Neither")
        votes = [dict(pair=r["pair"], choice=choices[i % len(choices)], notes="contrast")
                 for i, r in enumerate(self.pairs)]
        scores = dict(study_id=self.key["study_id"], scores=votes[::-1])
        report, rows = review.analyze(self.key, scores, self.label)
        self.assertEqual(report["choices"], Counter(v["choice"] for v in votes))
        for vote, row in zip(votes, rows, strict=True):
            self.assertEqual(row["result"], row.get(vote["choice"], vote["choice"]))
            self.assertEqual(row["notes"], "contrast")
        self.assertAlmostEqual(sum(report["overall"]["scene_weighted"].values()), 18)
        for group in ("key", "donor", "instruction", "comparison_look", "first"):
            records = report["by_" + group].values()
            self.assertEqual(sum(r["pairs"] for r in records), 40)
            for r in records:
                self.assertAlmostEqual(sum(r["scene_weighted"].values()), r["scenes"])
        for bad in (dict(scores, study_id="other"), dict(scores, scores=votes + votes[:1]),
                    dict(scores, scores=votes[1:]), dict(scores, scores=[dict(votes[0], choice="")] + votes[1:])):
            with self.assertRaises(ValueError):
                review.analyze(self.key, bad, self.label)
        if self.previous:
            with self.assertRaises(ValueError):
                review.analyze(self.key, scores, review.LABEL)
