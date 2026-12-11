"""Warp projection round-trips through Blender RNA and animation values."""

import importlib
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

    def test_half_influence_saturation_round_trips_through_rna(self):
        name = "warp_half_influence_saturation"
        settings = self.settings
        self.assertFalse(settings.is_property_set(name))
        self.assertEqual(self.host._warp_settings(settings).half_influence_saturation, .25)
        for value in (.05, .5, 1.):
            setattr(settings, name, value)
            warp, adaptance, _, _ = self.host._stage2_settings(settings)
            self.assertEqual(warp.half_influence_saturation, value)
            self.assertFalse(warp.active)
            self.assertEqual(adaptance.half_influence_saturation, .25)
        settings.property_unset(name)
        self.assertEqual(self.host._warp_settings(settings).half_influence_saturation, .25)

    def test_tone_landmark_rna_minima_match_the_supported_ordered_ranges(self):
        expected = {
            "input_shadows": (.01, 50.),
            "input_midtones": (.1, 250.),
            "input_white": (1., 1000.),
            "input_highlights": (10., 10000.),
        }
        for field, bounds in expected.items():
            prop = self.settings.bl_rna.properties[field]
            with self.subTest(field=field):
                self.assertAlmostEqual(prop.hard_min, bounds[0])
                self.assertEqual(prop.hard_max, bounds[1])
                setattr(self.settings, field, bounds[0])
        self.assertEqual(self.host._tone_settings(self.settings).input_nits, (.01, .1, 1., 10.))

    def test_legacy_exposure_stops_are_bounded_in_snapshot(self):
        for index, value in enumerate((-.8, .8, -.125)):
            name = f"warp_exposure_stops_{index}"
            prop = self.settings.bl_rna.properties[name]
            self.assertEqual((prop.hard_min, prop.hard_max), (-.5, .5))
            self.settings[name] = value
        actual = self.host._warp_settings(self.settings)
        self.assertEqual(actual.exposure_stops, (-.5, .5, -.125, 0., 0., 0.))
        self.assertAlmostEqual(self.settings["warp_exposure_stops_0"], -.8)

    def test_authored_spread_ranges_at_all_six_anchors(self):
        expected = {
            "radial_spread": (-100., 150.),
            "perpendicular_spread": (-95., 150.),
            "perpendicular_hue_offset": (-90., 90.),
        }
        for field, bounds in expected.items():
            for anchor in range(6):
                prop = self.settings.bl_rna.properties[f"warp_{field}_{anchor}"]
                self.assertEqual((prop.hard_min, prop.hard_max), bounds)

    def test_perpendicular_setter_changes_only_selected_perpendicular_controls(self):
        settings = self.settings
        initial = self.host._warp_settings(settings)
        settings.warp_perpendicular_hue_offset_0 = 90.
        actual = self.host._warp_settings(settings)
        self.assertTrue(self.kernel.certificate(actual))
        self.assertEqual(actual.radial_hue_offset, initial.radial_hue_offset)
        self.assertEqual(actual.radial_spread, initial.radial_spread)
        self.assertEqual(actual.perpendicular_hue_offset[1:], initial.perpendicular_hue_offset[1:])
        self.assertEqual(actual.perpendicular_spread[1:], initial.perpendicular_spread[1:])
        self.assertGreater(actual.perpendicular_hue_offset[0], 0.)
        self.assertLessEqual(actual.perpendicular_hue_offset[0], 90.)

        settings.property_unset("warp_perpendicular_hue_offset_0")
        reset = self.host._warp_settings(settings)
        self.assertFalse(settings.is_property_set("warp_perpendicular_hue_offset_0"))
        self.assertEqual(reset.perpendicular_hue_offset[0], 0.)

    def test_direct_radial_assignment_limits_singular_request_with_fixed_tangents(self):
        self.settings.warp_radial_hue_offset_4 = 180.
        warp = self.host._warp_settings(self.settings)
        self.assertTrue(self.kernel.certificate(warp))
        self.assertGreater(warp.radial_hue_offset[4], 0.)
        self.assertLess(warp.radial_hue_offset[4], 90.)
        self.assertEqual(warp.perpendicular_hue_offset, (0.,) * 6)
        self.assertEqual(warp.radial_spread, (0.,) * 6)

    def test_animated_invalid_frame_is_projected_without_changing_keys(self):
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
        self.host._frame_change_active = True
        try:
            self.scene.frame_set(2)
        finally:
            self.host._frame_change_active = False
        self.assertEqual(curve.evaluate(2.), 90.)
        self.assertEqual(settings.warp_radial_hue_offset_0, 90.)
        self.assertFalse(self.kernel.certificate(self.host._warp_settings(settings)))
        settings.warp_exposure_stops_0 = -.5
        settings.warp_half_influence_saturation = .75
        projected = self.host._stage2_settings(settings)[0]
        self.assertTrue(self.kernel.certificate(projected))
        self.assertEqual(projected.exposure_stops, (-.5, 0., 0., 0., 0., 0.))
        self.assertEqual(projected.half_influence_saturation, .75)
        self.assertFalse(self.kernel.certificate(self.host._warp_settings(settings)))
        self.assertEqual(settings.warp_radial_hue_offset_0, 90.)
        self.assertEqual(tuple(tuple(point.co) for point in curve.keyframe_points), keys)


if __name__ == "__main__":
    unittest.main()
