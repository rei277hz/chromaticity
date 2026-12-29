"""Input and color handling for the full-frame SRIC review."""
import json
import os
from pathlib import Path
import struct
import unittest

import numpy as np

from color_tools.color_core import linear
from color_tools.perceptual_grade_lut_fit import b20_render, review_render


class B20Rendering(unittest.TestCase):
    def test_scene_conversion(self):
        white = b20_render.E_GAMUT_TO_XYZ @ np.ones(3)
        np.testing.assert_allclose(white, linear.xyz(linear.D65), rtol=0., atol=1.e-9)
        source = Path(os.environ["B20_FRAME"])
        manifest = json.loads(Path(os.environ["B20_MANIFEST"]).read_text())
        recipe = manifest["sources"][source.name]
        self.assertEqual(review_render.fingerprint(source), recipe["sha256"])
        self.assertTrue(recipe["url"].endswith("/" + source.name))
        self.assertEqual(manifest["pipeline"]["source_space"], "Scene-linear FilmLight E-Gamut")
        self.assertEqual(manifest["pipeline"]["source_to_xyz_d65"], b20_render.E_GAMUT_TO_XYZ.tolist())
        self.assertTrue(all(r["settings"] == b20_render.configurations() for r in manifest["sources"].values()))
        xyz = b20_render.read_xyz(source)
        self.assertEqual(xyz.shape, (recipe["height"], recipe["width"], 3))
        # Input only. This blue background was independently surveyed before
        # the review. Clipping a channel or changing primaries loses coverage.
        for gamut, percent in (("rec709", 34.592), ("ap1", 33.534)):
            rgb = xyz @ review_render.XYZ_TO_RGB[gamut].T
            self.assertAlmostEqual(100. * np.any(rgb < 0., axis=2).mean(), percent, delta=.001)

    def test_binary_metadata_preserves_offsets_and_pixels(self):
        prefix = bytes(8) + b"label\0string\0" + struct.pack("<I", 2) + b"OK"
        prefix += b"blob\0string\0" + struct.pack("<I", 3)
        suffix = b"n\0int\0" + struct.pack("<II", 4, 255) + b"\0\xff\xe5\xf0"
        data = bytearray(prefix + b"\xff\x00\xfe" + suffix)
        b20_render._clean_header(data)
        self.assertEqual(data, prefix + b"   " + suffix)
        with self.assertRaises(ValueError):
            b20_render._clean_header(bytearray(prefix + b"\xff"))
