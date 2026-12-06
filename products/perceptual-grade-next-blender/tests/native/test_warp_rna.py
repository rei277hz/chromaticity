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
import numpy as np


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
            {"__annotations__": cls.host._grade_setting_properties(animatable=True)},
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

    def test_setter_stores_certified_compensation_and_unset_clears_active_value(self):
        settings = self.settings
        settings.warp_radial_hue_offset_0 = 70.
        actual = self.host._warp_settings(settings)
        self.assertTrue(self.kernel.certificate(actual))
        self.assertEqual(actual.radial_hue_offset[0], float(np.float32(70.)))
        self.assertNotEqual(actual.perpendicular_hue_offset, (0.,) * 6)

        settings.property_unset("warp_radial_hue_offset_0")
        reset = self.host._warp_settings(settings)
        self.assertFalse(settings.is_property_set("warp_radial_hue_offset_0"))
        self.assertEqual(reset.radial_hue_offset[0], 0.)
        self.assertTrue(self.kernel.certificate(reset))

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
        projected = self.host._stage2_settings(settings)[0]
        self.assertTrue(self.kernel.certificate(projected))
        self.assertEqual(settings.warp_radial_hue_offset_0, 90.)
        self.assertEqual(tuple(tuple(point.co) for point in curve.keyframe_points), keys)


if __name__ == "__main__":
    unittest.main()
