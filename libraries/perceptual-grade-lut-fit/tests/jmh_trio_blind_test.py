"""Matched grades, blind assignment, and independent responses for JMh Shadows 003."""
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from color_tools.perceptual_grade_lut_fit import jmh_trio_blind as blind


def decision():
    edits = [dict(control=control, direction=sign, size=size, amount=size, controls={})
             for control, sign in blind.GROUPS for size in range(1, 3)]
    return dict(passing=["one", "two"], models={
        k: dict(failures=[], looks={"reset": dict(edits=[dict(e) for e in edits])}) for k in ("one", "two")
    })


def inventory(root, data):
    dirs = []
    for i in range(18):
        folder = root / str(i)
        folder.mkdir()
        source = f"test-{i}.exr"
        rows = []
        for j, (row, _) in enumerate(blind.schedule(data)):
            ident = f"{source}/{j}"
            row.update(id=ident, source=source, eligible=True, originals="different" if i % 2 else "same",
                       hashes={k: f"{ident}-{k}" for k in blind.ROLES}, images={k: k + ".jpg" for k in blind.ROLES},
                       floating=dict(eligible=True, frame=.02, local=.5), jpeg=dict(eligible=True, frame=.04, local=.5))
            rows.append(row)
        (folder / "replay.json").write_text(json.dumps(dict(source=source, cases=rows, decision_sha256="study")))
        dirs.append(folder)
    return dirs


class BlindTests(unittest.TestCase):
    def test_require_matched_effect_and_complete_bracket(self):
        data = decision()
        edits = data["models"]["one"]["looks"]["reset"]["edits"]
        self.assertEqual(len(list(blind.schedule(data))), 6)
        edits.pop()
        edits[0]["amount"] = 1.06
        edits[4]["amount"] = .96
        edits[2]["amount"] = 0.
        self.assertEqual(len(list(blind.schedule(data))), 3)
        edits.append(edits[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(blind.schedule(data))

    def test_no_fallback_to_failed_candidates(self):
        data = decision()
        data["models"]["two"]["failures"] = ["mean overlap"]
        with self.assertRaisesRegex(ValueError, "disqualified"):
            list(blind.schedule(data))
        data["passing"].pop()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dirs = inventory(root, data)
            result = blind.finalize(data, "study", dirs)
            self.assertEqual(result["summary"]["shortfall"], 36)
            self.assertEqual(result["key"]["pairs"], [])
            blind.package(result["key"], None, dirs, root)
            self.assertTrue((root / "unavailable.txt").exists())
            self.assertFalse((root / "index.html").exists())
            with self.assertRaises(ValueError):
                blind.finalize(data, "study", dirs[1:])
            with self.assertRaises(ValueError):
                blind.finalize(data, "changed", dirs)

    def test_balancing_and_scores(self):
        data = decision()
        with TemporaryDirectory() as directory:
            dirs = inventory(Path(directory), data)
            packet = blind.finalize(data, "study", dirs)
            key = packet["key"]
            self.assertEqual(key, blind.finalize(data, "study", dirs[::-1])["key"])
            self.assertEqual(packet["summary"]["shortfall"], 0)
            rows = key["pairs"]
            self.assertEqual(Counter(map(blind.group, rows)), dict.fromkeys(blind.GROUPS, 6))
            for group in blind.GROUPS:
                chosen = [p for p in rows if blind.group(p) == group]
                self.assertEqual(sum(p["left"] == "A" for p in chosen), 3)
                self.assertEqual(sum(p["first"] == "A" for p in chosen), 3)
            scores = [dict(pair=p["pair"], A1="Yes", A2="No", B1="Yes", B2="Yes", choice="B", notes="ok")
                      for p in rows]
            parsed = blind.resolve(key, dict(study_id=key["study_id"], scores=scores))
            self.assertEqual(parsed[0]["effective"]["large"], [rows[0]["B"]])
            self.assertEqual(set(parsed[0]["effective"]["small"]), set(data["passing"]))
            analysis = blind.report(parsed)
            self.assertEqual(analysis["choices"], {"B": 36})
            self.assertEqual(set(analysis["by_originals"]), {"same", "different"})
            self.assertEqual(len(analysis["by_comparison_direction"]), 6)
            for invalid in (scores[:-1], scores + scores[:1], [dict(scores[0], B1="")] + scores[1:]):
                with self.assertRaises(ValueError):
                    blind.resolve(key, dict(study_id=key["study_id"], scores=invalid))


@unittest.skipUnless("JMH_REVIEW" in os.environ, "Use the packet target for the actual study")
class PacketTests(unittest.TestCase):
    def test_public_output(self):
        site = Path(os.environ["JMH_REVIEW"])
        key = blind.base.read(Path(os.environ["JMH_KEY"]))
        blind.check_key(key)
        if not key["pairs"]:
            self.assertEqual({p.name for p in site.iterdir()}, {"unavailable.txt"})
            return
        html = (site / "index.html").read_text()
        self.assertIn(key["study_id"], html)
        self.assertNotRegex(html, r"__\w+__|\.exr|key\.json|pivot-|shear-|knot-")
        self.assertEqual({p.name for p in site.iterdir()}, {"index.html", "pairs", "scores.csv"})
        names = set()
        for row in key["pairs"]:
            for view, checksum in row["hashes"].items():
                name = row["pair"] + "-" + view + ".jpg"
                names.add(name)
                self.assertEqual(blind.base.digest(site / "pairs" / name), checksum)
        self.assertEqual({p.name for p in (site / "pairs").iterdir()}, names)
        self.assertEqual(len(names), 6 * len(key["pairs"]))
