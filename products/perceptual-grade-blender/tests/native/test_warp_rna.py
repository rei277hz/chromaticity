"""Warp projection round-trips through Blender RNA and animation values."""

import importlib
import math
import zipfile
from importlib.resources import files
from pathlib import Path
import sys
import tempfile
import unittest

import bpy
from bpy.props import PointerProperty


class WarpRnaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="grade-warp-rna-")
        root = Path(cls.directory.name)
        package = root / "grade_warp_rna_test"
        package.mkdir()
        with zipfile.ZipFile(files("tests.perceptual_grade_blender") / "extension.zip") as archive:
            archive.extractall(package)
        sys.path.insert(0, str(root))
        cls.kernel = importlib.import_module("grade_warp_rna_test.kernel.warp6")
        cls.host = importlib.import_module("grade_warp_rna_test.features.grade.host")
        cls.settings_class = type(
            "PGTestWarpSettings",
            (bpy.types.PropertyGroup,),
            {"__annotations__": {
                **cls.host._grade_setting_properties(animatable=True),
                **cls.host._tone_setting_properties(animatable=True),
            }},
        )
        bpy.utils.register_class(cls.settings_class)
        bpy.types.Scene.pg_test_warp = PointerProperty(type=cls.settings_class)

    @classmethod
    def tearDownClass(cls):
        del bpy.types.Scene.pg_test_warp
        bpy.utils.unregister_class(cls.settings_class)
        sys.path.remove(cls.directory.name)
        for name in tuple(sys.modules):
            if name == "grade_warp_rna_test" or name.startswith("grade_warp_rna_test."):
                del sys.modules[name]
        cls.directory.cleanup()

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = bpy.context.scene
        self.settings = self.scene.pg_test_warp

    def tearDown(self):
        del self.settings
        self.scene = None

    def test_neutral_protection_round_trips_through_rna(self):
        name = "warp_neutral_protection"
        settings = self.settings
        self.assertFalse(settings.is_property_set(name))
        self.assertEqual(self.host._warp_settings(settings).neutral_protection, .25)
        for value in (.008, .5, 1.5):
            setattr(settings, name, value)
            warp, toning, _ = self.host._nonlinear_settings(settings)
            self.assertEqual(warp.neutral_protection, value)
            self.assertFalse(warp.active)
            self.assertEqual(toning.targets, ((0., 0.),) * 5)
        settings.property_unset(name)
        self.assertEqual(self.host._warp_settings(settings).neutral_protection, .25)

    def test_tone_landmark_rna_minima_match_the_supported_ordered_ranges(self):
        expected = {
            "toe_lift_ev": (.00125, 50., 203. * 2.**-12.5),
            "input_midtones_ev": (.1, 202.4, 36.54),
            "input_highlights_ev": (203.6, 10000., 1000.),
        }
        for field, (lo, hi, dest) in expected.items():
            bounds = (math.log2(lo / dest), math.log2(hi / dest))
            if field == "toe_lift_ev":
                bounds = -bounds[1], -bounds[0]
            prop = self.settings.bl_rna.properties[field]
            with self.subTest(field=field):
                self.assertAlmostEqual(prop.hard_min, bounds[0], places=4)
                self.assertAlmostEqual(prop.hard_max, bounds[1], places=4)
                setattr(self.settings, field, bounds[1 if field == "toe_lift_ev" else 0])
        for value, nits in zip(self.host._tone_settings(self.settings).input_nits, (.00125, .1, 203.6)):
            self.assertAlmostEqual(value, nits)

    def test_exposure_stops_are_independent_at_the_endpoints(self):
        for index, value in enumerate((-2., 2., -.125)):
            name = f"warp_exposure_stops_{index}"
            prop = self.settings.bl_rna.properties[name]
            self.assertEqual((prop.hard_min, prop.hard_max), (-2., 2.))
            setattr(self.settings, name, value)
        actual = self.host._warp_settings(self.settings)
        self.assertEqual(actual.exposure_stops, (-2., 2., -.125, 0., 0., 0.))

    def test_authored_spread_ranges_at_all_six_anchors(self):
        expected = {
            "radial_density": (-95., 150.),
            "midpoint_density": (-1., 1.),
            "midpoint_hue": (-90., 90.),
        }
        for field, bounds in expected.items():
            for anchor in range(6):
                prop = self.settings.bl_rna.properties[f"warp_{field}_{anchor}"]
                self.assertEqual((prop.hard_min, prop.hard_max), bounds)

    def test_midpoint_setter_changes_only_selected_midpoint_controls(self):
        settings = self.settings
        initial = self.host._warp_settings(settings)
        settings.warp_midpoint_hue_0 = 90.
        actual = self.host._warp_settings(settings)
        self.assertTrue(self.kernel.certificate(actual))
        self.assertEqual(actual.radial_hue_offset, initial.radial_hue_offset)
        self.assertEqual(actual.radial_density, initial.radial_density)
        self.assertEqual(actual.midpoint_hue[1:], initial.midpoint_hue[1:])
        self.assertEqual(actual.midpoint_density[1:], initial.midpoint_density[1:])
        self.assertGreater(actual.midpoint_hue[0], 0.)
        self.assertLessEqual(actual.midpoint_hue[0], 90.)

        settings.property_unset("warp_midpoint_hue_0")
        reset = self.host._warp_settings(settings)
        self.assertFalse(settings.is_property_set("warp_midpoint_hue_0"))
        self.assertEqual(reset.midpoint_hue[0], 0.)

    def test_direct_radial_assignment_limits_singular_request_with_fixed_tangents(self):
        self.settings.warp_radial_hue_offset_4 = 180.
        warp = self.host._warp_settings(self.settings)
        self.assertTrue(self.kernel.certificate(warp))
        self.assertGreater(warp.radial_hue_offset[4], 0.)
        self.assertLess(warp.radial_hue_offset[4], 90.)
        self.assertEqual(warp.midpoint_hue, (0.,) * 6)
        self.assertEqual(warp.radial_density, (0.,) * 6)

    def test_animated_invalid_frame_is_rejected_without_changing_keys(self):
        settings = self.settings
        path = "pg_test_warp.warp_radial_hue_offset_0"
        self.scene.frame_set(1)
        settings.warp_radial_hue_offset_0 = 0.
        self.scene.keyframe_insert(data_path=path)
        self.scene.frame_set(3)
        self.scene.keyframe_insert(data_path=path)
        animation = self.scene.animation_data
        curve, = (curve for layer in animation.action.layers for strip in layer.strips
                  if (bag := strip.channelbag(animation.action_slot)) is not None
                  for curve in bag.fcurves)
        # A graph-editor edit can fold an intermediate frame without ever
        # invoking the interactive slider callback. These are native F-curves.
        curve.keyframe_points[1].co.y = 180.
        curve.keyframe_points[0].interpolation = "LINEAR"
        curve.update()
        keys = tuple(tuple(point.co) for point in curve.keyframe_points)
        self.host._frame_evaluations[self.scene.as_pointer()] = 1
        try:
            self.scene.frame_set(2)
        finally:
            self.host._frame_evaluations.clear()
        self.assertEqual(curve.evaluate(2.), 90.)
        self.assertEqual(settings.warp_radial_hue_offset_0, 90.)
        self.assertFalse(self.kernel.certificate(self.host._warp_settings(settings)))
        settings.warp_exposure_stops_0 = -.5
        settings.warp_neutral_protection = .75
        with self.assertRaisesRegex(ValueError, "positive winding"):
            self.host._nonlinear_settings(settings)
        self.assertFalse(self.kernel.certificate(self.host._warp_settings(settings)))
        self.assertEqual(settings.warp_radial_hue_offset_0, 90.)
        self.assertEqual(tuple(tuple(point.co) for point in curve.keyframe_points), keys)


if __name__ == "__main__":
    unittest.main()
