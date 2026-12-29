"""Validate the shared SDR and HDR packet without revealing either assignment in the site."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
from http.client import HTTPConnection
from http.server import HTTPServer, SimpleHTTPRequestHandler
import os
from pathlib import Path
from threading import Thread
import unittest

from color_tools.perceptual_grade_lut_fit import b20_pack, b21_pack, b27_combined, b27_hdr, b27_pack


class CombinedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review = Path(os.environ["B27_REVIEW"])
        cls.sdr = Path(os.environ["B27_SDR"])
        cls.original = b27_pack.read(Path(os.environ["B27_ORIGINAL"]))
        cls.pool = b27_pack.read(Path(os.environ["B27_POOL"]))
        cls.delivery = b27_pack.read(Path(os.environ["B27_SELECTION"]))
        cls.summary = b27_pack.read(Path(os.environ["B27_SUMMARY"]))

    def test_reproduce_and_extend_original(self):
        delivery, summary = b27_combined.review(self.pool, self.original)
        self.assertEqual(delivery, self.delivery)
        self.assertEqual(summary, self.summary)
        manifest = delivery["manifest"]
        self.assertEqual(manifest["original_study_id"], self.original["study_id"])
        self.assertEqual(manifest["original_study_id"],
                         "e3aabf5895d5c5edc70257be2dadc6655b5a05670505e122de3e7cb4b75c2ce6")
        self.assertNotEqual(delivery["study_id"], self.original["study_id"])
        self.assertEqual(manifest["sdr_pairs"], 45)
        self.assertEqual(delivery["pairs"][:45], self.original["pairs"])
        self.assertEqual(manifest["jpeg_sha256"], self.original["manifest"]["jpeg_sha256"])
        self.assertEqual((summary["sources"], summary["screened"]), (100, 800))
        self.assertEqual(summary["hdr_pairs"], min(51, summary["distinct_pairs"]))
        self.assertEqual(len(delivery["pairs"]), summary["hdr_pairs"] + 45)
        self.assertEqual(manifest["hdr_screen"], b27_hdr.SCREEN)
        self.assertEqual(manifest["pipeline"]["views"].keys(), set(b27_pack.VIEWS + b27_combined.VIEWS))
        self.assertEqual(manifest["pipeline"]["hdr"]["cicp"], [9, 16, 0, 1])
        self.assertEqual(manifest["pipeline"]["hdr"]["peak_nits"], 1000)
        self.assertEqual({p["source"] for p in delivery["pairs"][45:]}, delivery["renders"].keys())
        self.assertEqual(summary["hdr_scenes"], min(summary["eligible_scenes"], summary["hdr_pairs"]))
        self.assertTrue(all(key.split("-")[0] in b27_combined.VIEWS
                            for requests in delivery["renders"].values() for key in requests))
        with self.assertRaises(ValueError):
            b27_combined.review(self.pool, dict(self.original, study_id="wrong"))

    def test_balanced_presentations(self):
        pairs = self.delivery["pairs"]
        groups = defaultdict(list)
        previous = {p["source"]: i for i, p in enumerate(pairs[:45])}
        seen = set()
        for i, p in enumerate(pairs[45:], 45):
            source, view, d = p["source"], p["view_id"], p["density"]
            self.assertIn(view, ("ACES_HDR", "OpenDRT_HDR"))
            self.assertIn(d, (-.4, -.2, .2, .4))
            self.assertNotIn((source, view, d), seen)
            seen.add((source, view, d))
            self.assertGreater(i - previous.get(source, -100), 1)
            previous[source] = i
            groups[view, d].append(p)
            self.assertEqual({p[side]["law"] for side in "AB"}, {"relative", "absolute"})
            for side in "AB":
                self.assertEqual((p[side]["strength"], p[side]["knee"], p[side]["density"]), (.72, .55, d))
        for group in [pairs[45:], *groups.values()]:
            for count in (sum(p["A"]["law"] == "relative" for p in group), sum(p["first"] == "A" for p in group)):
                self.assertLessEqual(abs(len(group) - 2 * count), 1)
        positions = Counter((p["A"]["law"], p["first"]) for p in pairs)
        self.assertLessEqual(max(positions.values()) - min(positions.values()), 1)
        if len(pairs) == 96:
            self.assertEqual(set(positions.values()), {24})

    def test_unique_pairs_before_repeats(self):
        rows = [dict(source=i, view=v, density=d, comparison=f"{v}/{d}", stimulus=(i, v, d))
                for i in range(20) for v in b27_combined.VIEWS for d in b27_pack.DENSITIES]
        sdr = self.original["pairs"]
        chosen = b27_combined.select(rows, sdr)
        self.assertEqual(len(chosen), 51)
        self.assertEqual({r["source"] for r in chosen[:20]}, set(range(20)))
        self.assertEqual(set(Counter(r["source"] for r in chosen).values()), {2, 3})
        short = b27_combined.select(rows[:10] + rows[:5], sdr)
        self.assertEqual(len(short), 10)
        self.assertEqual(len({r["stimulus"] for r in short}), 10)
        self.assertEqual(b27_combined.select([], sdr), [])

    def test_private_key_and_unchanged_sdr(self):
        key = b27_pack.read(Path(os.environ["B27_KEY"]))
        manifest = b27_pack.read(Path(os.environ["B27_MANIFEST"]))
        self.assertEqual(manifest.pop("study_id"), self.delivery["study_id"])
        self.assertEqual(manifest, self.delivery["manifest"])
        self.assertEqual(key["study_id"], b21_pack.fingerprint([manifest, key["pairs"]]))
        self.assertEqual(key["pairs"], self.delivery["pairs"])
        self.assertEqual({p.name for p in self.review.iterdir()}, {"index.html", "README.md", "scores.csv", "pairs"})
        self.assertEqual({p.name for p in (self.review / "pairs").iterdir()},
                         manifest["jpeg_sha256"].keys() | manifest["png_sha256"].keys())
        for name, digest in manifest["jpeg_sha256"].items():
            self.assertEqual(b20_pack.digest(self.sdr / "pairs" / name), digest)
            self.assertEqual(b20_pack.digest(self.review / "pairs" / name), digest)

    def test_offline_site_over_http(self):
        handler = partial(SimpleHTTPRequestHandler, directory=self.review)
        with HTTPServer(("127.0.0.1", 0), handler) as server:
            worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
            worker.start()
            client = HTTPConnection(*server.server_address, timeout=10)
            try:
                for path, mime in (("/", "text/html"), ("/pairs/001-A.jpg", "image/jpeg"),
                                   ("/pairs/046-A.png", "image/png")):
                    client.request("GET", path)
                    with client.getresponse() as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.headers.get_content_type(), mime)
                        file = self.review / (path.lstrip("/") or "index.html")
                        self.assertEqual(sha256(response.read()).hexdigest(), b20_pack.digest(file))
                for path in ("/reveal/", "/reveal/key.json", "/reveal/manifest.json"):
                    client.request("GET", path)
                    with client.getresponse() as response:
                        self.assertEqual(response.status, 404)
            finally:
                client.close()
                server.shutdown()
                worker.join()

    def test_delivered_hdr_visibility(self):
        manifest = self.delivery["manifest"]
        images = set()
        for p in self.delivery["pairs"][45:]:
            source, view = p["source"], p["view_id"]
            scene = self.pool["sources"][source]
            reduced, hashes = [], set()
            for side in "AB":
                role, = [k for k, state in self.pool["settings"].items() if state == p[side]]
                request = f"{view}-{role}"
                filename = f"{p['pair']}-{side}.png"
                data = (self.review / "pairs" / filename).read_bytes()
                digest = sha256(data).hexdigest()
                self.assertEqual(digest, self.delivery["renders"][source][request])
                self.assertEqual(digest, scene["png_sha256"][request])
                self.assertEqual(digest, manifest["png_sha256"][filename])
                hashes.add(digest)
                pixels = b27_hdr.decode(data)
                self.assertEqual(pixels.shape, (scene["height"], scene["width"], 3))
                self.assertLessEqual(int(pixels.max()), round(b27_hdr.pq(1000.) * 65535))
                reduced.append(b27_hdr.reduced(pixels))
            self.assertEqual(len(hashes), 2)
            self.assertNotIn(frozenset(hashes), images)
            images.add(frozenset(hashes))
            frame, local = b27_hdr.visibility(*reduced)
            self.assertTrue(frame >= .005 or local >= .5)
            self.assertEqual(p["screen"], dict(frame=frame, local=local, evident=True))

    def test_score_resolution(self):
        scores = []
        for p in self.delivery["pairs"]:
            target = "relative" if p["view_id"] in b27_pack.VIEWS else "absolute"
            side = "A" if p["A"]["law"] == target else "B"
            scores.append(dict(pair=p["pair"], choice=side, notes="test"))
        sheet = dict(study_id=self.delivery["study_id"], scores=scores[::-1])
        report = b27_combined.report(b27_pack.resolve(self.delivery, sheet))
        self.assertEqual(report["SDR"]["overall"]["judgments"]["relative"], 45)
        self.assertEqual(report["HDR"]["overall"]["judgments"]["absolute"], len(scores) - 45)
        self.assertEqual(report["overall"]["scenes"], self.summary["review_scenes"])
        self.assertEqual(set(report["by_view"]), set(report["SDR"]["by_view"]) | set(report["HDR"]["by_view"]))
        with self.assertRaises(ValueError):
            b27_pack.resolve(self.delivery, dict(sheet, study_id=self.original["study_id"]))
        with self.assertRaises(ValueError):
            b27_pack.resolve(self.delivery, dict(sheet, scores=scores[:45]))
