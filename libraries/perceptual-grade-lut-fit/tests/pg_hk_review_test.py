"""Contracts for preselection, blinding, native delivery and analysis of three-way reviews."""
from collections import Counter, defaultdict
from itertools import product
import json
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import (
    b20_short, b21_render, b22_weights, jmh_blind as blind, pg_hk_edits,
    pg_hk_report as report, pg_hk_review as review, pg_hk_select as selection,
)


design = selection.STUDIES[blind.read(Path(os.environ["JMH_KEY"]))["label"]]
MATCHUPS = tuple("/".join(pair) for pair in design.PAIRS)


class ThreeWayReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = blind.read(Path(os.environ["JMH_KEY"]))
        cls.site = Path(os.environ["JMH_REVIEW"])
        cls.evidence = blind.read(Path(os.environ["HK_EVIDENCE"]))
        cls.rows = cls.key["pairs"]

    def test_preselection_and_balance(self):
        pins = b22_weights.corpus()
        self.assertEqual(len(pins["frames"]), 100)
        self.assertEqual(len(self.evidence), 24)
        self.assertTrue(self.evidence.keys() <= pins["frames"].keys())
        self.assertFalse(self.evidence.keys() & pins["excluded"].keys())
        self.assertEqual(sorted((e["edit"] for e in self.evidence.values()), key=lambda r: r["slot"]),
                         list(design.edits()))
        self.assertTrue(all(e["levels"]["2"]["baseline"]["evident"] for e in self.evidence.values()))
        # Swapping the entire alternative ranking must never affect typical selection.
        def items(sign):
            return {str(i): [dict(baseline=dict(evident=True, frame=.005), differences=dict(
                        synthetic=dict(evident=False, frame=0., local=0., rms=.01*(100+sign*i), p995=0.)))
                        for _ in design.edits()] for i in range(100)}
        def typical(data):
            edits = list(design.edits())
            return {k: r for k, r in selection.select(data, design)["selected"].items()
                    if edits[r["slot"]]["cohort"] == "typical"}
        self.assertEqual(typical(items(1)), typical(items(-1)))
        self.assertEqual(len(typical(items(1))), 24)
        if design is not pg_hk_edits:
            confident = items(1)
            for scene in confident.values():
                for edit in scene:
                    edit["baseline"]["frame"] = .02
            self.assertEqual(len(typical(confident)), 12)

    def test_order_and_controls(self):
        blind.check_key(self.key, design.LABEL)
        self.assertEqual(len(self.rows), 96)
        for actual, expected in zip(self.rows, review.schedule(design), strict=True):
            self.assertEqual({k: actual[k] for k in expected}, expected)
        primary = [r for r in self.rows if r["kind"] == "primary"]
        identical = [r for r in self.rows if r["kind"] == "identical"]
        repeated = [r for r in self.rows if r["kind"] == "repeat"]
        self.assertEqual([len(primary), len(identical), len(repeated)], [72, 12, 12])
        self.assertEqual(Counter(r["A"] for r in identical), {k: 4 for k in design.LAWS})
        self.assertEqual(Counter(r["comparison"] for r in repeated), {k: 4 for k in MATCHUPS})
        for r in identical:
            self.assertEqual(r["A"], r["B"])
            for level in ("1", "2"):
                self.assertEqual(r["hashes"]["A"+level], r["hashes"]["B"+level])
        for r in repeated:
            original, = [p for p in primary if (p["comparison"], p["source"]) == (r["comparison"], r["source"])]
            self.assertNotEqual(original["block"], r["block"])
            self.assertGreaterEqual(abs(int(original["pair"]) - int(r["pair"])), 18)
            self.assertEqual((original["A"], original["B"], original["first"]), (r["B"], r["A"], r["first"]))
            for level in ("1", "2"):
                for side, other in ("AB", "BA"):
                    self.assertEqual(original["hashes"][side+level], r["hashes"][other+level])
        for source in self.evidence:
            ids = [int(r["pair"]) for r in self.rows if r["source"] == source]
            self.assertEqual(len(ids), 4)
            self.assertGreaterEqual(min(np.diff(ids)), 9)
            self.assertCountEqual([r["comparison"] for r in primary if r["source"] == source], MATCHUPS)
        for block in (1, 2, 3):
            part = [r for r in self.rows if r["block"] == block]
            self.assertEqual(Counter(r["kind"] for r in part), dict(primary=24, repeat=4, identical=4))
            self.assertEqual(Counter(r["first"] for r in part), dict(A=16, B=16))
            self.assertCountEqual([r["source"] for r in part if r["kind"] == "primary"], list(self.evidence))
            for a, b in design.PAIRS:
                matching = [r for r in part if r["kind"] == "primary" and r["comparison"] == a+"/"+b]
                self.assertEqual(Counter((r["A"], r["first"]) for r in matching),
                                 {k: 2 for k in product((a,b), "AB")})
        for group, cohort, (a, b) in product(design.GROUPS, design.COHORTS, design.PAIRS):
            part = [r for r in primary if (r["group"], r["cohort"], r["comparison"]) == (group, cohort, a+"/"+b)]
            self.assertCountEqual([(r["A"], r["first"]) for r in part], product((a,b), "AB"))
            self.assertCountEqual([(r["look"], r["direction"]) for r in part],
                                  product(design.VIEWS, ("increase", "decrease")))

    def test_published_images(self):
        self.assertEqual({p.name for p in self.site.iterdir()}, {"index.html", "pairs", "scores.csv"})
        html = (self.site / "index.html").read_text()
        tasks = json.loads(html.split("const tasks = ")[1].split(";\n")[0])
        self.assertEqual(tasks, [{k: r[k] for k in ("pair", "instruction", "first")} for r in self.rows])
        for private in (*design.LAWS, *self.evidence):
            self.assertNotIn(private, html)
        self.assertEqual((self.site / "scores.csv").read_text().splitlines(), ["pair,choice,notes,study_id"] +
                         [r["pair"] + ",,," + self.key["study_id"] for r in self.rows])
        folder = self.site / "pairs"
        photos = defaultdict(dict)
        self.assertEqual(len(list(folder.iterdir())), 96*5)
        for row in self.rows:
            for role in blind.VIEWS:
                path = folder / (row["pair"] + "-" + role + ".jpg")
                digest = blind.digest(path)
                self.assertEqual(digest, row["hashes"][role])
                name = "original" if role == "O" else row[role[0]] + role[1]
                known = photos[row["source"]].setdefault(name, (path, digest))
                self.assertEqual(digest, known[1])
        for source, images in photos.items():
            item = self.evidence[source]
            self.assertEqual(len(images), 7)
            labs = {}
            for name, (path, _) in images.items():
                with Image.open(path) as jpeg:
                    self.assertEqual((jpeg.format, jpeg.mode, jpeg.size), ("JPEG", "RGB", (item["width"], item["height"])))
                    self.assertEqual(jpeg.info["icc_profile"], Path(os.environ["HK_ICC"]).read_bytes())
                    self.assertFalse({"exif", "comment", "xmp"} & jpeg.info.keys())
                    labs[name] = b20_short.oklab(jpeg.reduce(b20_short.BLOCK))
            for n in ("1", "2"):
                level = item["levels"][n]
                for a, b in (("original", design.BASELINE), *design.PAIRS):
                    expected = level["baseline"] if a == "original" else level["differences"][a+"/"+b]
                    self.assertEqual(b21_render.visibility(labs["original" if a == "original" else a+n], labs[b+n]),
                                     (expected["frame"], expected["local"]))
                if design is pg_hk_edits:
                    self.assertTrue(all(np.isfinite(list(v.values())).all() for v in level["delta_j"].values()))
                else:
                    self.assertNotIn("delta_j", level)
                    self.assertTrue(all(d["rms"] > 0 for d in level["differences"].values()))

    def scores(self, choice):
        return dict(study_id=self.key["study_id"],
                    scores=[dict(pair=r["pair"], choice=choice(r), notes="note") for r in self.rows])

    def test_score_contract(self):
        def choose(r):
            if r["kind"] == "identical":
                return "Tie"
            return "A" if r["A"] == r["comparison"].split("/")[0] else "B"
        data, rows = report.analyze(self.key, self.scores(choose))
        self.assertEqual(data["overall"]["pairs"], 72)
        self.assertEqual(data["overall"]["detected"], 72)
        self.assertEqual(data["overall"]["votes"]["Tie"], 0)
        self.assertEqual(data["checks"]["identical"]["false_alarms"], 12)
        self.assertEqual(data["checks"]["repeats"]["same_winner"], 12)
        self.assertEqual(data["overall"]["first"], 36)
        self.assertEqual(data["overall"]["second"], 36)
        for item in data["typical"]["matchups"].values():
            self.assertEqual(item["p"], 2/2**12)
            self.assertEqual(item["p_holm"], 6/2**12)
            self.assertEqual(item["net_preference"]["ci95"], [1., 1.])
        self.assertNotIn("p", data["strong"]["matchups"][MATCHUPS[0]])
        self.assertTrue(all(r["notes"] == "note" for r in rows))
        self.assertIn("Holm", report.summary(data))
        self.assertIn(design.LABEL, report.summary(data))
        for matchup in MATCHUPS:
            self.assertIn(matchup.replace("/", " vs "), report.summary(data))
        if design is not pg_hk_edits:
            self.assertNotIn("flat compensation", report.summary(data))
            self.assertIn("Toning Shadows EV", report.summary(data))
        json.dumps(data, allow_nan=False)
        data, _ = report.analyze(self.key, self.scores(lambda r: "Same"))
        self.assertEqual(data["typical"]["overall"]["detected"], 0)
        self.assertEqual(data["checks"]["repeats"]["both_decisive"], 0)
        self.assertEqual(data["checks"]["repeats"]["same_outcome"], 12)
        for item in data["typical"]["matchups"].values():
            self.assertEqual(item["p_holm"], 1.)
            self.assertEqual(item["net_preference"]["ci95"], [0., 0.])
        self.assertEqual(report.holm({"a": .001, "b": .03, "c": .04}), {"a": .003, "b": .06, "c": .06})
        self.assertFalse(report.detected(dict(choice="Neither")))
        self.assertEqual(report.sign_test(2, 5), 58/128)
        for fault in ("missing", "duplicate", "wrong_study", "empty"):
            scores = self.scores(choose)
            if fault == "missing":
                scores["scores"].pop()
            elif fault == "duplicate":
                scores["scores"].append(scores["scores"][0])
            elif fault == "wrong_study":
                scores["study_id"] = "other"
            else:
                scores["scores"][0]["choice"] = ""
            with self.assertRaises(ValueError):
                report.analyze(self.key, scores)
