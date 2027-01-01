"""Check the native screen, blind packet, reliability controls and round-trip scores."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b20_short, b21_render, b27_hdr as pq
from color_tools.perceptual_grade_lut_fit.pg013_hue import pixels, render
from color_tools.perceptual_grade_lut_fit.pg013_repair import frames, replay, review, select, study, votes


class ScreeningTest(unittest.TestCase):
    def test_visible_hdr_regions(self):
        # The common black region cannot dilute the single changed edge block.
        with TemporaryDirectory() as directory:
            site = Path(directory)
            (site / "repair").mkdir()
            for side, nits in (("A", 50.), ("B", 150.)):
                light = np.zeros((7, 9, 3))
                light[4:, 8:, 0] = nits
                (site / "repair" / f"001-{side}.png").write_bytes(pq.encode(pq.quantize(pq.pq(light))))
            data = votes.hdr_differences(site, dict(pair="001", frame=1./6.))
        self.assertEqual(data["blocks"], 1)
        np.testing.assert_allclose(data["median_nits"], np.array([50., 150.]) * .2627, rtol=.001)
        self.assertEqual(data["a_dimmer"], 1.)
        self.assertIn("Median Y", votes.markdown(dict(
            primary=dict(pairs=1, scenes=1, neither=0, roles={}, choices={}),
            neither_preferences={}, groups={}, side={}, first=0, repeats=[], identical=[],
            matched=[], rows=[], hdr={"001": data})))

    def test_sparse_native_equivalence(self):
        # Odd dimensions exercise all edge block cases in both encodings.
        rgb = np.random.default_rng(1).integers(0, 49000, (85, 113, 3), dtype=np.uint16)
        active = np.zeros(rgb.shape[:2], bool)
        active[::11, ::19] = True
        active[-1, -1] = True
        blocks, valid, ix, shape = frames.sparse(rgb, active)
        for hdr in (False, True):
            result = frames.reduce_blocks(blocks, valid, hdr)
            expected = pq.reduced(rgb) if hdr else replay.sdr_reduced(rgb)
            self.assertEqual(expected.shape[:2], shape)
            np.testing.assert_allclose(expected[ix], result, atol=1.e-12)
        self.assertEqual((pq.DISTANCE, b20_short.DISTANCE), (5., .025))
        self.assertEqual((b20_short.BLOCK, b21_render.LOCAL_TILE), (4, 16))
        self.assertTrue(study.eligible(.005, 0.) and study.eligible(0., .5))
        self.assertFalse(study.eligible(.0049, .49))

    def test_direct_sdr(self):
        # Check an entire chart without the sparse-screen optimization. Round
        # trip through physical RGB16, rederive both metrics on the full grid.
        name = "wide"
        display = render.Display(Path(os.environ["COLOR"]), Path(os.environ["OPENDRT"]))
        scene = frames.source(name, Path(os.environ["WIDE"]))
        _, sources = select.collect(Path(os.environ["SCREEN"]))
        screen = sources[name]["eligible"]
        for view in ("ACES", "OpenDRT"):
            colors = {}
            for role in study.ROLES:
                rgb = frames.output(scene, "ap1", 0., role)
                codes = render.quantize(display.codes(view, "ap1", rgb), False)
                data = render.encode_sdr(codes, display.profile)
                colors[role] = replay.sdr_reduced(pixels.decode_sdr(data, display.profile))
            for match, (a, b, _) in enumerate(study.MATCHES):
                frame, local = b21_render.visibility(colors[a], colors[b])
                hits = [r for r in screen if r["gamut"] == "ap1" and r["view"] == view and
                        r["density"] == 0. and r["match"] == match]
                self.assertEqual(bool(hits), study.eligible(frame, local))
                if hits:
                    self.assertEqual((hits[0]["frame"], hits[0]["local"]), (frame, local))


class PacketTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = json.loads(Path(os.environ["KEY"]).read_text())
        cls.site = Path(os.environ["SITE"])
        cls.pairs = cls.key["pairs"]

    def test_visibility_and_coverage(self):
        common, sources = select.collect(Path(os.environ["SCREEN"]))
        self.assertEqual(common["atlas"], self.key["atlas"])
        selected, coverage = select.select(sources)
        self.assertEqual(coverage, self.key["coverage"])
        self.assertEqual(len(selected), sum(bool(r["available"]) for r in coverage))
        self.assertEqual(len(selected), len(self.key["trials"]))
        self.assertEqual(len(coverage), 40)
        self.assertLessEqual(len(self.pairs), 48)
        self.assertEqual(set(r["gamut"] for r in selected), set(study.GAMUTS))
        self.assertEqual(set(r["density"] for r in selected), set(study.DENSITIES))
        self.assertEqual(set(r["arm"] for r in selected), {"matched", "preset", "shared"})
        for r in selected:
            t = self.key["trials"][r["id"]]
            self.assertEqual(t["size"], sources[r["source"]]["size"])
            self.assertEqual(t["negative_j"], sources[r["source"]]["counts"]["negative_j"])
            self.assertTrue(study.eligible(t["frame"], t["local"]))
            self.assertEqual((r["frame"],r["local"]), (t["frame"],t["local"]))
            self.assertNotEqual(t["transitions"]["peer"], r["view"])
            self.assertGreater(t["transitions"]["probes"], 0)
        for dr in ("SDR", "HDR"):
            group = [r for r in self.pairs if r["range"] == dr]
            self.assertEqual(review.schedule(selected, dr),
                             [{k:v for k,v in r.items() if k != "pair"} for r in group])
            if not group:
                continue
            totals = Counter(r["kind"] for r in group)
            self.assertEqual((totals["repeat"], totals["identical"]), (2, 2))
            self.assertEqual(Counter(r["first"] for r in group), dict(A=len(group)//2, B=len(group)//2))
            for i,(a,b,_) in enumerate(study.MATCHES):
                match = [r for r in group if r["kind"] == "primary" and r["match"] == i]
                self.assertLessEqual(abs(sum(1 if r["A"] == a else -1 for r in match)), 1)
                if len(match) == 4:
                    self.assertEqual(Counter(r[r["first"]] for r in match), {a: 2, b: 2})

    def test_blind_packet(self):
        expected = {"index.html", "NOTICES.txt"}
        originals = {r["id"]:r for r in self.pairs if r["kind"] == "primary"}
        self.assertEqual(len(originals), len(self.key["trials"]))
        profile = (Path(os.environ["COLOR"])/"icc/srgb_rec709_display.icc").read_bytes()
        for i,r in enumerate(self.pairs, 1):
            self.assertEqual(r["pair"], f"{i:03d}")
            orig = originals[r["id"]]
            if r["kind"] == "repeat":
                self.assertEqual((orig["A"],orig["B"]), (r["B"],r["A"]))
            if r["kind"] != "primary":
                self.assertGreaterEqual(i-int(orig["pair"]), 5)
            self.assertEqual(r["A"]==r["B"], r["kind"]=="identical")
            t = self.key["trials"][r["id"]]
            images = []
            for side in "AB":
                file = f"repair/{i:03d}-{side}.png"
                expected.add(file)
                data = (self.site / file).read_bytes()
                self.assertEqual(sha256(data).hexdigest(), t["images"][r[side]]["png"])
                if r["kind"]=="primary":
                    images.append(pq.reduced(pq.decode(data)) if r["range"]=="HDR"
                                  else replay.sdr_reduced(pixels.decode_sdr(data, profile)))
            if images:
                check = pq.visibility if r["range"]=="HDR" else b21_render.visibility
                self.assertEqual(check(*images), (r["frame"],r["local"]))
        self.assertEqual(expected, {str(p.relative_to(self.site)) for p in self.site.rglob("*") if p.is_file()})
        page = (self.site / "index.html").read_text()
        self.assertIn(self.key["study_id"], page)
        for secret in ("OpenDRT","ACES","rec709","p12","matched","key.json","__STARTS__","Original"):
            self.assertNotIn(secret, page)
        for file in ("desktop.png","phone.png"):
            self.assertTrue((Path(os.environ["PREVIEW"])/file).read_bytes().startswith(pq._SIGNATURE))

    def test_independent_scores(self):
        header = "pair,usability,preference,notes,study_id\r\n"
        data = votes.read_export(header + "".join(
            f'{r["pair"]},Neither,{"B" if r["kind"]=="repeat" else "A"},"a,""b""\nc",{self.key["study_id"]}\r\n'
            for r in self.pairs))
        self.assertEqual(votes.read_export(json.dumps(data)), data)
        summary = votes.analyze(self.key, data)
        p = summary["primary"]
        self.assertEqual(p["neither"], len(self.key["trials"]))
        self.assertEqual(sum(v["usable"] for v in p["roles"].values()), 0)
        self.assertEqual(p["choices"], summary["neither_preferences"])
        self.assertEqual(sum(p["choices"].values()), p["pairs"])
        self.assertEqual(sum(v["pairs"] for v in summary["groups"]["arm"].values()), p["pairs"])
        self.assertTrue(all(r["usability"] and r["preference"] for r in summary["repeats"]))
        self.assertTrue(all(r["symmetric"] and not r["indistinguishable"] for r in summary["identical"]))
        self.assertIn('a,&quot;b&quot; c', votes.markdown(summary))
        rows = data["scores"]
        for invalid in (dict(data, study_id="wrong"), dict(data,scores=rows[:-1]),
                        dict(data,scores=list(reversed(rows))),
                        dict(data,scores=[dict(rows[0],preference="Neither"),*rows[1:]]),
                        dict(data,scores=[dict(rows[0],usability="Tie"),*rows[1:]])):
            with self.assertRaises(ValueError):
                votes.analyze(self.key, invalid)
