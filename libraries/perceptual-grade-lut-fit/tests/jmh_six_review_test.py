"""Study 006 qualification, early visibility rejection and anonymous score round trip."""
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from color_tools.perceptual_grade_lut_fit import jmh_six_review as review

blind = review.blind


def decision(count):
    qualified = ["repair", "combined", "alternate"][:count]
    keys = [*qualified, review.ORIGINAL]
    models = {}
    for key in keys:
        edits = [dict(control=control, direction=sign, size=i, amount=i, controls={"size": i})
                 for control, sign in review.GROUPS for i in (1, 2)]
        models[key] = dict(probe=dict(looks={"reset": dict(controls={}, edits=edits)}))
    return dict(passing=qualified, review=keys[:2] if count else [], models=models)


def replays(root, data):
    paths = []
    for index in range(18):
        output = root / str(index)
        paths.append(output)
        output.mkdir()
        source = f"scene{index}.exr"
        rows = []
        for j, (row, _) in enumerate(blind.schedule(review.comparison(data))):
            files, digests = {}, {}
            for i, role in enumerate(blind.ROLES):
                path = output / f"{j}-{role}.jpg"
                shade = 40 * i + index * 2 + j
                Image.new("RGB", (8, 8), (shade,) * 3).save(path, icc_profile=b"synthetic", quality=100)
                files[role], digests[role] = path.name, blind.base.digest(path)
            evidence = dict(frame=.02, local=.25, eligible=True)
            rows.append(dict(row, source=source, id=f"{source}/{j}", images=files, hashes=digests,
                             eligible=True, floating=evidence, jpeg=evidence, originals="different"))
        (output / "replay.json").write_text(json.dumps(dict(decision_sha256="digest", source=source, cases=rows)))
    return paths


def check_site(test, site, key):
    blind.check_key(key, label=review.LABEL)
    if not key["pairs"]:
        test.assertEqual({p.name for p in site.iterdir()}, {"unavailable.txt"})
        return
    test.assertEqual({p.name for p in site.iterdir()}, {"pairs", "index.html", "scores.csv"})
    html = (site / "index.html").read_text()
    test.assertIn("Round 006", html)
    test.assertIn(key["study_id"], html)
    test.assertNotRegex(html, r"__\w+__|\.exr|key\.json|toe-lift-36")
    names = set()
    for row in key["pairs"]:
        for role, expected in row["hashes"].items():
            name = row["pair"] + "-" + role + ".jpg"
            names.add(name)
            test.assertEqual(blind.base.digest(site / "pairs" / name), expected)
    test.assertEqual(len(names), 6 * len(key["pairs"]))
    test.assertEqual(names, {p.name for p in (site / "pairs").iterdir()})


@unittest.skipUnless("JMH_TEMPLATE" in os.environ, "Use unit test target")
class Matching(unittest.TestCase):
    def test_authorized_comparison(self):
        for n in range(4):
            data = decision(n)
            self.assertEqual(review.comparison(data)["passing"], data["review"])
        data["review"] = ["repair", review.ORIGINAL]
        with self.assertRaisesRegex(ValueError, "review pair"):
            review.comparison(data)

    def test_native_large_screen_saves_only_definite_rejections(self):
        data = review.comparison(decision(1))
        rendered = []

        def render(scene, design, controls, display, path, icc, *, original=False):
            rendered.append(controls.get("size", 0))
            values = np.ones((20, 20, 3)) * (.1 * controls.get("size", 0))
            return dict(floating=values, jpeg=values, regions=values)

        with TemporaryDirectory() as tmp, patch.object(review.renderer, "render", side_effect=render):
            rows = review.renderer.screen(data, None, "test.exr", Path(tmp), b"", design_for=str, large_first=True)
        self.assertEqual(Counter(rendered), {0: 2, 2: 8})
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["large_only"] and not r["eligible"] for r in rows))

    def test_visible_pair_renders_both_sizes_from_their_originals(self):
        data = review.comparison(decision(1))
        for record in data["models"].values():
            look = record["looks"]["reset"]
            look["edits"] = [e for e in look["edits"] if (e["control"], e["direction"]) == ("brightness", 1)]
        rendered = []

        def render(scene, design, controls, display, path, icc, *, original=False):
            size = controls.get("size", 0)
            rendered.append(size)
            delta = .05 if design == review.ORIGINAL else .02
            lab = np.broadcast_to([.2 + size * delta, 0., 0.], (32, 32, 3))
            bands = np.broadcast_to([8., .5, 1.], lab.shape)
            return dict(floating=lab, jpeg=lab, regions=bands, path=path, sha256=path.name)

        with TemporaryDirectory() as tmp, patch.object(review.renderer, "render", side_effect=render):
            rows = review.renderer.screen(data, None, "test.exr", Path(tmp), b"", design_for=str, large_first=True)
        self.assertEqual(rendered, [0, 2, 0, 2, 1, 1])
        self.assertTrue(rows[0]["eligible"])
        self.assertEqual(set(rows[0]["images"]), set(blind.ROLES))

    def test_no_pairs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = decision(0)
            paths = replays(root, data)
            site = root / "site"
            site.mkdir()
            key = review.inventory(data, "digest", paths)["key"]
            blind.package(key, None, paths, site, label=review.LABEL)
            check_site(self, site, key)

    def test_complete_packet_and_scores(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = decision(1)
            paths = replays(root, data)
            result = review.inventory(data, "digest", paths)
            key = result["key"]
            self.assertEqual(Counter(map(blind.group, key["pairs"])), dict.fromkeys(review.GROUPS, 6))
            self.assertEqual(result["summary"]["shortfall"], 0)
            self.assertEqual(review.inventory(data, "digest", paths[::-1])["key"], key)
            site = root / "site"
            site.mkdir()
            blind.package(key, Path(os.environ["JMH_TEMPLATE"]), paths, site, label=review.LABEL)
            check_site(self, site, key)
            votes = [dict(pair=r["pair"], A1="No", A2="Yes", B1="Yes", B2="No", choice="B", notes="ok")
                     for r in key["pairs"]]
            scores = dict(study_id=key["study_id"], scores=votes)
            rows = blind.resolve(key, scores, label=review.LABEL)
            self.assertEqual(blind.report(rows)["choices"], {"B": 24})
            self.assertEqual(rows[0]["effective"]["large"], [key["pairs"][0]["A"]])
            with self.assertRaisesRegex(ValueError, "one score"):
                blind.resolve(key, dict(scores, scores=votes[:-1]), label=review.LABEL)
            with self.assertRaisesRegex(ValueError, "key"):
                blind.resolve(key, scores)


@unittest.skipUnless("JMH_REVIEW" in os.environ, "Use packet target")
class Packet(unittest.TestCase):
    def test_actual_review(self):
        check_site(self, Path(os.environ["JMH_REVIEW"]), blind.base.read(Path(os.environ["JMH_KEY"])))
