"""Compare the shared open Grade with Blender and the full DCTL with PG 0.1.4."""

from importlib.resources import files
import json
import unittest

import numpy as np

from color_tools.kernel import (
    AppearanceSettings, LinearSettings, Settings, ToneSettings, ToningSettings, Warp6Settings, pg013_spec, prepare,
)
from tests.support import dctl, oracle


RESOURCES = files("tests.perceptual_grade_blender")


class StandardDCTLParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((RESOURCES / "precision.json").read_text(encoding="utf-8"))

    def test_both_editions_use_the_measured_transform(self):
        # The fixture host compiles the English edition.
        sources = RESOURCES / "dctl"
        english = (sources / dctl.filename("en")).read_text(encoding="utf-8")
        chinese = (sources / dctl.filename("zh_HANS")).read_text(encoding="utf-8")
        self.assertEqual(dctl.body(chinese), dctl.body(english))
        self.assertEqual(dctl.entry(chinese), dctl.entry(english))
        controls = dctl.controls(english)
        # Blender retains PG 0.1.3 Output. Only the 60 open controls are shared.
        opened = {"ui_" + name for name in pg013_spec.GRADE_NAMES}
        output = {"ui_protection", "ui_repair_through", "ui_compression_density"}
        self.assertEqual({item["name"] for item in controls},
                         opened | output | {"ui_clip_negative", "ui_mode", "ui_tone_curve_overlay"})
        for gamut in ("ap1", "rec2020", "rec709"):
            self.assertEqual(set(self.report["controls"][gamut]), opened | output | {"ui_mode"})
        for en, zh in zip(controls, dctl.controls(chinese), strict=True):
            # Labels and translated option text are the only localized fields.
            with self.subTest(control=en["name"]):
                for control in (en, zh):
                    del control["label"]
                    if "options" in control:
                        control["options"] = control["options"][0]
                self.assertEqual(zh, en)

    def test_pg01_parity_and_open_round_trips(self):
        report = self.report
        self.assertEqual(report["model"], "PG 0.1.4")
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

    def test_open_grade_pixels_match_blender(self):
        tone = ToneSettings(input_ev=(-1., 1., .5), midtone_contrast=1.5, white_contrast=-1.)
        warp = Warp6Settings(
            radial_hue_offset=(20., 0., 0., 0., 0., 0.),
            radial_density=(40., 0., 0., 0., -50., 0.),
            midpoint_hue=(0., 0., -60., 0., 0., 0.),
            midpoint_density=(0., 0., 0., 0., 0., -.7),
        )
        axis = np.array([0., .001, 2.**-9.5, .04, .18, 1., 5.])
        rgb = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
        appearance = AppearanceSettings(shadow_saturation=-2., highlight_saturation=2.,
                                        saturation_contrast=1.3, saturation_stops=-.4)
        linear = LinearSettings(balance=(.4, -.2), spread=(-35., 125.), heading=(18., -9.))
        toning = ToningSettings(((1.5, -.75), (-.5, 1.), (0., 0.), (0., 0.), (0., 0.)))
        for settings in (Settings(linear=linear), Settings(tone=tone), Settings(warp=warp),
                         Settings(toning=toning),
                         Settings(tone=tone, warp=warp),
                         Settings(appearance=appearance), Settings(tone=tone, appearance=appearance)):
            grade = prepare(settings)
            values = settings.pg013_controls()
            controls = {"ui_" + key: values[key] for key in pg013_spec.GRADE_NAMES}
            xyz = (rgb @ grade.linear.rgb_to_xyz.T).astype(np.float32)
            rgba = np.column_stack((xyz @ grade.linear.xyz_to_rgb.T, np.ones(len(xyz))))
            for mode, apply in enumerate((grade.forward_rgb, grade.inverse_rgb)):
                with self.subTest(settings=settings, mode=mode):
                    expected = apply(rgba)[:, :3] @ grade.linear.rgb_to_xyz.T
                    actual = oracle.run(xyz, controls | {"ui_mode": mode})
                    limit = np.maximum(1.e-7, .001 * np.max(abs(expected), axis=1))
                    error = np.max(abs(actual - expected), axis=1)
                    self.assertLessEqual(np.max(error / limit), 1.)
