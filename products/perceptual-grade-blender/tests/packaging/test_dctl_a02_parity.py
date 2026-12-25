"""Check the numerical behavior of the DCTLs shipped alongside the extension."""

from importlib.resources import files
import json
import unittest

import numpy as np

from color_tools.kernel import ToneSettings, prepare_tone
from tests.support import dctl, oracle


RESOURCES = files("tests.perceptual_grade_blender")


class ReleaseDCTLParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((RESOURCES / "precision.json").read_text(encoding="utf-8"))

    def test_both_editions_use_the_measured_transform(self):
        # The host compiles the English edition. The release bundle test checks
        # both archived files byte for byte against these generated sources.
        sources = RESOURCES / "dctl"
        english = (sources / dctl.filename("en")).read_text(encoding="utf-8")
        chinese = (sources / dctl.filename("zh_HANS")).read_text(encoding="utf-8")
        self.assertEqual(dctl.body(chinese), dctl.body(english))
        self.assertEqual(dctl.entry(chinese), dctl.entry(english))
        controls = dctl.controls(english)
        # The mixed AP1 grade exercises the open controls and the output limiter.
        self.assertEqual({item["name"] for item in controls}, set(self.report["controls"]["ap1"]))
        for en, zh in zip(controls, dctl.controls(chinese), strict=True):
            # Labels and translated option text are the only localized fields.
            with self.subTest(control=en["name"]):
                for control in (en, zh):
                    del control["label"]
                    if "options" in control:
                        control["options"] = control["options"][0]
                self.assertEqual(zh, en)

    def test_a02_1000_parity_and_open_round_trips(self):
        report = self.report
        self.assertEqual(report["model"], "A02-1000")
        self.assertGreaterEqual(report["samples"], 2190)
        self.assertEqual(report["xyz_relative_limit"], .001)
        self.assertEqual(report["xyz_absolute_floor"], 1.e-7)
        self.assertEqual(set(report["results"]), {
            "open", "inverse", "ap1", "rec2020", "rec709", "open_round_trip", "inverse_round_trip",
        })
        for case, result in report["results"].items():
            with self.subTest(case=case):
                self.assertEqual(result["failed_pixels"], 0, result["worst"])
                self.assertLessEqual(result["maximum_tolerance_fraction"], 1., result["worst"])
        self.assertTrue(report["passed"])
        reference = report["fp64_reference_round_trip"]
        self.assertEqual(reference["space"], "AP1")
        self.assertEqual(reference["tolerance"], 2.e-8)
        self.assertEqual(reference["failed_pixels"], 0)
        self.assertLessEqual(reference["maximum_normalized_error"], reference["tolerance"])

    def test_tone_plot_tracks_blender_spline_in_every_placement(self):
        tone = ToneSettings(input_ev=(-1., 1., .5), tone_tangent_stops=1.5, shadow_contrast=.5)
        curve = prepare_tone(tone)
        settings = {
            "ui_plot_mode": 1,
            "ui_input_shadows_ev": tone.input_ev[0],
            "ui_input_midtones_ev": tone.input_ev[1],
            "ui_input_highlights_ev": tone.input_ev[2],
            "ui_tone_tangent_stops": tone.tone_tangent_stops,
            "ui_shadow_contrast": tone.shadow_contrast,
        }
        # Graph bounds in a 1000 x 820 frame. Sample columns between the
        # landmark glyphs and compare the orange stroke to Blender's curve.
        frame_width, frame_height = 1000, 820
        corner_scale = min(.30 * frame_width, .52 * frame_height) / 300.
        margin = .02 * min(frame_width, frame_height)
        bounds = []
        for placement in range(4):
            panel_left = (margin if placement in (0, 2)
                          else frame_width - margin - 354. * corner_scale)
            panel_top = (margin if placement in (0, 1)
                         else frame_height - margin - 405. * corner_scale)
            bounds.append((panel_left + 39. * corner_scale,
                           panel_top + 52. * corner_scale, corner_scale))
        full_scale = min(frame_width / 380., frame_height / 410.)
        bounds.append(((frame_width - 300. * full_scale) / 2.,
                       (frame_height - 300. * full_scale) / 2., full_scale))
        for placement, (left, top, scale) in enumerate(bounds):
            with self.subTest(placement=placement):
                side = 300. * scale
                pixels_per_j = side / (100. * curve.target[-1])
                columns = np.floor(left + np.array([20., 36., 48., 86., 116., 145., 165.])
                                   * pixels_per_j).astype(int)
                input_j = (columns + .5 - left) / pixels_per_j
                expected = top + side - curve.remap(input_j) * pixels_per_j
                x, y = np.meshgrid(columns, np.arange(int(top), int(np.ceil(top + side))))
                xyz = oracle.run(np.zeros((x.size, 3)), settings | {"ui_plot_placement": placement},
                                 width=frame_width, height=frame_height, x=x.ravel(), y=y.ravel())
                orange = (xyz[:, 0] - xyz[:, 2] > .2).reshape(x.shape)
                self.assertTrue(orange.any(axis=0).all())
                centers = np.average(y + .5, axis=0, weights=orange)
                np.testing.assert_allclose(centers, expected, atol=1., rtol=0.)
