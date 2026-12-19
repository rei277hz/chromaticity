"""Check the Output page's native working-space xy analysis."""

import importlib
from importlib.resources import files
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np


class OutputScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="pg-output-scope-")
        cls.addClassCleanup(directory.cleanup)
        package_name = "output_scope_test_extension"
        package = Path(directory.name) / package_name
        with zipfile.ZipFile(files("tests.perceptual_grade_blender") / "extension.zip") as archive:
            archive.extractall(package)
        sys.path.insert(0, directory.name)
        cls.addClassCleanup(sys.path.remove, directory.name)
        cls.scope = importlib.import_module(
            package_name + ".features.vectorscope.output_scope",
        )
        cls.linear = importlib.import_module(package_name + ".color_core.linear")

    def test_primaries_and_white_use_native_xy_in_each_working_space(self):
        for space, (primaries, white) in self.linear.SPACES.items():
            with self.subTest(space=space):
                rgb = np.eye(3)
                rgba = np.concatenate((rgb, np.ones((3, 1))), axis=1)[None, ...]
                result = self.scope.analyze(rgba, space)
                self.assertEqual(result.rgba.shape, (162, 144, 4))
                self.assertEqual(result.outside, 0)
                self.assertFalse(result.rgba.flags.writeable)
                for primary, xy in zip(range(3), primaries, strict=True):
                    xyz = np.asarray(self.linear.rgb_to_xyz(space)) @ rgb[primary]
                    expected = xyz[:2] / xyz.sum()
                    np.testing.assert_allclose(expected, xy, atol=1e-12)
                white_xyz = np.asarray(self.linear.rgb_to_xyz(space)) @ np.ones(3)
                np.testing.assert_allclose(white_xyz[:2] / white_xyz.sum(), white,
                                           atol=1e-12)
                self.assertGreater(float(result.rgba[..., 3].max()), 0.)

    def test_black_transparent_and_undefined_samples_do_not_contribute(self):
        pixels = np.array([[[0., 0., 0., 1.], [1., 0., 0., 0.],
                            [np.nan, 1., 0., 1.]]])
        result = self.scope.analyze(pixels, "Linear Rec.709")
        self.assertEqual(result.outside, 0)
        self.assertFalse(result.rgba[..., 3].any())

    def test_clip_mask_filters_density_and_out_of_bounds_count(self):
        xyz_to_rgb = np.asarray(self.linear.xyz_to_rgb("Linear Rec.709"))
        outside_xyz = np.array((18., 1., 1.))
        outside_rgb = xyz_to_rgb @ outside_xyz
        pixels = np.array([[[1., 0., 0., 1.], [*outside_rgb, 1.]]])
        full = self.scope.analyze(pixels, "Linear Rec.709")
        self.assertEqual(full.outside, 1)
        clipped = self.scope.analyze(pixels, "Linear Rec.709",
                                     np.array([[False, True]]))
        self.assertEqual(clipped.outside, 1)
        unselected = self.scope.analyze(pixels, "Linear Rec.709",
                                        np.array([[True, False]]))
        self.assertEqual(unselected.outside, 0)
        np.testing.assert_array_equal(full.rgba, unselected.rgba)
        self.assertFalse(clipped.rgba[..., 3].any())

    def test_clip_mask_shape_is_validated(self):
        with self.assertRaisesRegex(ValueError, "clip mask"):
            self.scope.analyze(np.ones((1, 2, 4)), "Linear Rec.709",
                               np.ones((2, 1), dtype=bool))


if __name__ == "__main__":
    unittest.main()
