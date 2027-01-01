"""PG-Hue-001 checks on the same charts, key and browser packet that get published."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import unittest
from xml.etree import ElementTree

import numpy as np

from color_tools.perceptual_grade_lut_fit import pg013_model as model
from color_tools.perceptual_grade_lut_fit.pg013_hue import charts as c, display_audit, geometry, metrics
from color_tools.perceptual_grade_lut_fit.pg013_hue import pixels, render, review, votes


class ChartTests(unittest.TestCase):
    def test_panels_and_extent(self):
        occupied = np.zeros((c.HEIGHT, c.WIDTH), dtype=bool)
        for panel in c.PANELS:
            self.assertFalse(occupied[panel.rect].any())
            occupied[panel.rect] = True
            j, m = panel.levels()
            self.assertTrue(np.all(np.diff(panel.hue) > 0.))
            self.assertLess(panel.hue[-1], panel.stop)
            if panel.nits is None:
                self.assertTrue(np.all(np.diff(j) < 0.))
                np.testing.assert_allclose(m / c.envelope(j), 32.)
            else:
                self.assertTrue(np.all(np.diff(m) < 0.))
                self.assertEqual(m[-1], 0.)
                self.assertTrue(np.all(j == j[0]))
            q = panel.rows(0, 2)
            np.testing.assert_allclose(np.hypot(q[..., 1], q[..., 2]), np.broadcast_to(m[:2, None], q.shape[:2]))
        for space in c.SPACES:
            for nits in metrics.NITS:
                j = c.spec.neutral(nits)
                h = np.r_[metrics.HUES, geometry.knots(space, j)]
                b = c.capacity(space, j, h)
                self.assertTrue(np.all((b > 0.) & (b <= c.envelope(j) * (1. + 1.e-12))))
                np.testing.assert_allclose(c.capacity(space, j, h + 360.), b, rtol=1.e-11)
                np.testing.assert_allclose(model.capacity(h, j, space), b, rtol=1.e-11)
        self.assertLess(c.spec.neutral(1000.) * 2.**1.2, c.spec.neutral(10000.))

    def test_native_output(self):
        j = c.spec.neutral(36.54)
        h = np.arange(0., 360., 4.)
        source = c.points(j, 32. * c.envelope(j), h)
        self.assertLess(c.decode(source, "ap1").min(), 0.)
        np.testing.assert_allclose(model.enter(c.decode(source, "ap1")), source, rtol=1.e-9, atol=1.e-8)
        self.assertEqual(len(geometry.settings()), 76)
        for space in c.SPACES:
            np.testing.assert_array_equal(c.compress(source, c.LOOKS["off"], space), source)
            for s in c.LOOKS.values():
                q = c.compress(source, s, space)
                d = s.compression_density
                expected = model.compress(source, s.compression_knee, d, s.compression_strength, space)
                np.testing.assert_allclose(q, expected, atol=1.e-10, rtol=1.e-11)
                if not s.compression_strength:
                    continue
                self.assertGreaterEqual(c.decode(q, space).min(), -1.e-10)
                self.assertTrue(np.all((q[:, 0] - j) * d <= 0.))
                np.testing.assert_allclose((np.rad2deg(np.arctan2(q[:, 2], q[:, 1])) - h + 180.) % 360. - 180.,
                                           0., atol=1.e-10)
                far = c.compress(c.points(j, 1.e14 * c.envelope(j), h), s, space)
                np.testing.assert_allclose(np.column_stack([far[:, 0], metrics.lengths(far[:, 1:])]),
                                           geometry.limit(space, j, d, h), rtol=1.e-6)

    def test_cyclic_metrics_and_refinement(self):
        a = np.deg2rad(metrics.HUES)
        first, second = metrics.differences(np.stack((np.cos(a), np.sin(a)), axis=-1))
        np.testing.assert_allclose(first, 2.*np.sin(np.deg2rad(metrics.STEP)/2.), rtol=1.e-10)
        np.testing.assert_allclose(second, first**2, rtol=1.e-8)
        for name, func in (("slope break candidate", np.abs),
                           ("smooth at measured scales", np.square),
                           ("persistent step candidate", lambda x: (x > 0.).astype(float))):
            result = metrics.refine(lambda h: func(h[:, None]-100.), 100.)
            self.assertEqual(result["kind"], name)
        blank = display_audit.summarize(np.zeros((len(a), 3)))
        self.assertEqual((blank["valid_hues"], blank["reversals"], blank["plateau"]), (0, 0, 1.))

    def test_profiles_and_distances(self):
        profile = (Path(os.environ["COLOR"]) / "icc/srgb_rec709_display.icc").read_bytes()
        colors = np.array([[[0, 1, 65535], [32768, 511, 42]], [[2, 3, 5], [7, 11, 13]]], np.uint16)
        png = render.encode_sdr(colors, profile)
        np.testing.assert_array_equal(pixels.decode_sdr(png, profile), colors)
        with self.assertRaises(ValueError):
            pixels.decode_sdr(png, b"wrong")
        peak = render.pq.pq(1000.)
        hdr = render.quantize(np.full((3, 2, 3), peak), True)
        self.assertEqual(int(hdr[0, 0, 0]), 49271)
        np.testing.assert_array_equal(render.pq.decode(render.pq.encode(hdr)), hdr)
        white = np.ones((1,3))
        np.testing.assert_allclose(display_audit.perceptual(white, False), [[100.,0.,0.]], atol=5.e-6)
        np.testing.assert_allclose(display_audit.perceptual(white*peak, True), [[720.*peak,0.,0.]], atol=1.e-7)
        for hdr in (True, False):
            with self.assertRaises(ValueError):
                render.quantize(np.array([np.nan]), hdr)


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = Path(os.environ["SITE"])
        cls.key = json.loads(Path(os.environ["KEY"]).read_text())
        cls.pairs = cls.key["pairs"]
        cls.study = cls.key["study_id"]

    def test_packet(self):
        key = self.key
        self.assertEqual(self.study, review.fingerprint([key[k] for k in ("chart", "atlas", "pairs", "sources")]))
        self.assertEqual(key["chart"], c.contract())
        self.assertEqual(key["atlas"], sha256(c.TABLE.tobytes()).hexdigest())
        self.assertEqual(model.calibration_sha256(), json.loads(Path(os.environ["MODEL"]).read_text())["cone_sha256"])
        self.assertEqual(set(key["sources"]), {"/".join(r) for r in c.renditions()})
        self.assertEqual(len(key["sources"]), 46)
        expected = {"index.html"}
        for i, r in enumerate(self.pairs, 1):
            self.assertEqual(r["pair"], f"{i:03d}")
            self.assertEqual(r["range"], "SDR" if i <= 36 else "HDR")
            for side in "AB":
                path = f"pairs/{i:03d}-{side}.png"
                expected.add(path)
                self.assertEqual(sha256((self.site / path).read_bytes()).hexdigest(), key["sources"][r[side]]["png"])
            self.assertEqual(r["kind"] == "identical", key["sources"][r["A"]]["png"] == key["sources"][r["B"]]["png"])
        self.assertEqual({str(p.relative_to(self.site)) for p in self.site.rglob("*") if p.is_file()}, expected)
        page = (self.site / "index.html").read_text()
        self.assertIn(self.study, page)
        for secret in ["key.json", "summary.json", "OpenDRT", "ACES", "AgX", "Khronos", "rec709", "__STARTS__"]:
            self.assertNotIn(secret, page)
        for image in ("desktop.png", "phone.png"):
            self.assertTrue((Path(os.environ["PREVIEW"]) / image).read_bytes().startswith(render.pq._SIGNATURE))

    def test_assignment(self):
        self.assertEqual([r["first"] for r in self.pairs],
                         [r["first"] for hdr in (False,True) for r in review._schedule(hdr)])
        for i in range(0,48,12):
            self.assertEqual(Counter(r["first"] for r in self.pairs[i:i+12]), dict(A=6, B=6))
        for hdr, group in ((False, self.pairs[:36]), (True, self.pairs[36:])):
            checks = 1 if hdr else 2
            items = list(c.comparisons(hdr))
            self.assertEqual(Counter(r["kind"] for r in group),
                             dict(primary=len(items), repeat=checks, identical=checks))
            primary = {r["source"]:r for r in group if r["kind"] == "primary"}
            self.assertEqual(len(primary), len(items))
            for r in group:
                original = primary[r["source"]]
                if r["kind"] != "primary":
                    self.assertGreaterEqual(abs(int(original["pair"])-int(r["pair"])), 6 if hdr else 12)
                    if r["kind"] == "repeat":
                        self.assertEqual((r["B"],r["A"]),(original["A"],original["B"]))
                    continue
                factor, a, b = items[r["source"]]
                self.assertEqual(r["factor"], factor)
                self.assertEqual({r["A"],r["B"]}, {"/".join(a),"/".join(b)})
                if factor.startswith("view_"):
                    self.assertEqual(self.key["sources"][r["A"]]["signal"], self.key["sources"][r["B"]]["signal"])
                else:
                    self.assertEqual(a[2], b[2])
            for a,b in zip(group,group[1:]):
                self.assertFalse({a["A"],a["B"]} & {b["A"],b["B"]})

    def test_score_exports(self):
        header = "pair,smoothness,preference,notes,study_id\r\n"
        body = "".join(f'{r["pair"]},Neither,A,"a,""b""\nc",{self.study}\r\n' for r in self.pairs)
        data = votes.read_export(header + body)
        self.assertEqual(data["scores"][0]["notes"], 'a,"b"\nc')
        self.assertEqual(votes.read_export(json.dumps(data)), data)
        self.assertEqual(votes.analyze(self.key, data)["questions"]["smoothness"]["primary"], {"Neither":42})
        for exported in (body, header + body.replace(self.study, "other", 1),
                         header + body.replace("Neither", ",Neither", 1)):
            with self.assertRaises(ValueError):
                votes.read_export(exported)
        with self.assertRaises(ValueError):
            votes.analyze(self.key, votes.read_export(header + body.replace("Neither", "", 1)))

    def test_analysis(self):
        rows = [dict(pair=r["pair"], smoothness="B" if r["kind"]=="repeat" else "A",
                     preference="Tie", notes="a|\nb") for r in self.pairs]
        data = dict(study_id=self.study, scores=rows)
        result = votes.analyze(self.key, data)
        self.assertEqual(result["primary"],42)
        self.assertEqual(result["questions"]["smoothness"]["repeat_matches"],3)
        self.assertEqual(result["questions"]["smoothness"]["primary"], {"A":42})
        self.assertEqual(result["questions"]["preference"]["primary"], {"Tie":42})
        self.assertIn("a&#124; b", votes.markdown(result))
        for invalid in (dict(data, study_id="stale"), dict(data, scores=rows[:-1]),
                        dict(data, scores=[dict(rows[0], smoothness=""), *rows[1:]]),
                        dict(data, scores=[rows[1], *rows[1:]])):
            with self.assertRaises(ValueError):
                votes.analyze(self.key, invalid)

    def test_coverage(self):
        folder = Path(os.environ["AUDIT"])
        result = json.loads((folder / "summary.json").read_text())
        self.assertEqual(result["study_id"], self.study)
        self.assertEqual(len(result["comparisons"]),42)
        self.assertTrue(all(cmp["rings"] == 42 for cmp in result["comparisons"]))
        self.assertEqual(set(result["spaces"]),set(c.SPACES))
        for data in result["spaces"].values():
            self.assertEqual(data["rings"] + data["excluded"], 76*8*7)
            self.assertEqual(data["rays"], (7200+7*96)*8)
            self.assertLess(data["max_hue_drift"],1.e-10)
            self.assertLessEqual(data["max_gain"],1.+1.e-10)
        self.assertEqual(set(result["panels"]),set(self.key["sources"]))
        for panels in result["panels"].values():
            self.assertEqual(set(panels),{p.name for p in c.PANELS})
            for panel in c.PANELS:
                r = panels[panel.name]
                self.assertEqual(r["samples"], panel.height * (panel.width-1))
                self.assertGreaterEqual(r["peak"], r["p99"])
                self.assertLess(r["x"]+1, panel.left+panel.width)
                self.assertLess(r["y"], panel.top+panel.height)
        for plot in [*c.NATIVE, *c.SPACES, "matched"]:
            self.assertTrue(ElementTree.parse(folder / (plot+".svg")).getroot().tag.endswith("svg"))
