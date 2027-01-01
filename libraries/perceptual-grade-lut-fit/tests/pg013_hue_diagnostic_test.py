"""Post-review checks. Only these diagnostics require the five pinned EXRs."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit.pg013_hue import charts, pixels, render, repair


class Diagnostics(unittest.TestCase):
    def test_compression_parameters(self):
        ratios = np.linspace(0., 4., 4001)
        for k in (0., .4, .8, .9, .99):
            previous = ratios
            for reach in (1., 1.05, 1.2, 2., np.inf):
                a = repair.coefficient(k, reach)
                out = repair.compress(ratios, k, a)
                np.testing.assert_array_equal(out[ratios <= k], ratios[ratios <= k])
                self.assertTrue(np.all(out <= previous + 1.e-14))
                self.assertTrue(np.all(np.diff(out) > 0.))
                if np.isfinite(reach):
                    self.assertAlmostEqual(repair.compress(reach, k, a), 1.)
                else:
                    self.assertLess(out.max(), 1.)
                previous = out

    def test_compression_baseline_and_cones(self):
        metrics = json.loads(Path(os.environ["REPAIR"]).read_text())
        ratios = np.linspace(0., 2., 720)
        hue = np.arange(len(ratios)) * .5
        for gamut in charts.SPACES:
            b = charts.capacity(gamut, 100., hue)
            q = charts.points(100., b * ratios, hue)
            for name in ("PG 0.1.3", "PG matched edge"):
                k, a, p = metrics["curves"][name]
                pg = charts.compress(q, charts.OutputSettings(1., k, 0.), gamut)
                np.testing.assert_allclose(np.hypot(pg[:, 1], pg[:, 2]) / b,
                                           repair.compress(ratios, k, a, p), atol=1.e-11)
            for source in metrics["sources"].values():
                for label in ("Radial p = 2", "Radial p = 1.2"):
                    result = source[gamut]["cases"][label]
                    self.assertEqual((result["remaining"], result["introduced"]), (0, 0))
            wide = metrics["sources"]["wide"][gamut]
            self.assertGreater(wide["cases"]["Radial p = 2, through 120%"]["remaining"], 0)

    def test_sources_and_scene_controls(self):
        folder = Path(os.environ["INPUTS"])
        rows = json.loads((folder / "inputs.json").read_text())
        ap0 = [.7347, .2653, 0., 1., .0001, -.077, .32168, .33767]
        for frame in ("aces-0062", "aces-0063", "aces-0070"):
            np.testing.assert_allclose(rows[frame]["chromaticities"], ap0, atol=1.e-6)
        np.testing.assert_allclose(rows["wide"]["chromaticities"],
                                   [.64, .33, .30, .60, .15, .06, .3127, .3290], atol=1.e-6)
        self.assertIsNone(rows["xy"]["chromaticities"])
        self.assertEqual(rows["aces-0062"]["outside_ap1"], 0.)
        self.assertGreater(rows["aces-0062"]["outside_709"], .95)
        self.assertGreater(rows["PG-Hue-001"]["above_twice"], .70)
        self.assertEqual(rows["lightness"]["negative_xyz"], 1.)
        self.assertEqual(rows["wide"]["negative_xyz"], 0.)
        emitters = rows["aces-0070"]
        self.assertAlmostEqual(emitters["negative_xyz"] * emitters["nonblack"], 45.)
        self.assertAlmostEqual(emitters["above_twice"] * emitters["measured"], 13.)
        for name in ("wide", "aces-0070"):
            self.assertGreater(rows[name]["outside_ap1"], .04)
            self.assertLess(rows[name]["p99"], 1.3)
            treatments = rows[name]["treatments"]
            self.assertEqual(treatments["off"]["outside"], treatments["off"]["remaining"])
            self.assertEqual(treatments["full"]["remaining"], 0)
            self.assertGreater(treatments["full"]["retained"], treatments["early"]["retained"])

    def test_unscaled_previews(self):
        folder = Path(os.environ["INPUTS"])
        rows = json.loads((folder / "inputs.json").read_text())
        profile = (Path(os.environ["COLOR"]) / "icc/srgb_rec709_display.icc").read_bytes()
        for name in ("aces-0062", "aces-0063", "aces-0070", "wide", "xy"):
            width, height = rows[name]["size"]
            for look in ("off", "RGC", "full", "early"):
                path = folder / "images" / f"{name}-{look}.png"
                rgb = pixels.decode_sdr(path.read_bytes(), profile)
                self.assertEqual(rgb.shape, (height, width, 3))

    def test_positive_ap1_ramp(self):
        folder = Path(os.environ["TRACE"])
        data = json.loads((folder / "aces.json").read_text())
        pair = data["traces"]["full / lightness"]
        rgb = data["control"]
        ramp = np.linspace(rgb["first"], rgb["last"], rgb["samples"])
        self.assertGreater(ramp.min(), 0.)
        np.testing.assert_allclose(ramp[511:513], pair["scene"], atol=1.e-10)
        # Guard the diagnostic agreement, without requiring OCIO to retain a discontinuity.
        self.assertLess(pair["max_code_error"], .01)
        self.assertAlmostEqual(pair["original_step"], pair["split_step"], places=2)
        codes = render.pq.decode((folder / "blue-hdr.png").read_bytes())
        self.assertEqual(codes.shape, (312, len(ramp), 3))
        np.testing.assert_array_equal(codes[0, 511:513], render.pq.quantize(np.array(pair["original"])))
        self.assertLessEqual(codes.max(), render.pq.quantize(render.pq.pq(1000.)))
