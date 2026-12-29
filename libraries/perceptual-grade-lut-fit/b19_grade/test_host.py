"""Check the full-crop stream against the existing B18 Resolve-control oracle."""
import os
import subprocess
import unittest

import numpy as np

from tests.support import oracle


def stream(args, data, check=True):
    return subprocess.run([os.environ["HOST"], *map(str, args)], input=data, capture_output=True, check=check)


class GradeHostTests(unittest.TestCase):
    def test_binary_grade_matches_picker_in_both_gamuts(self):
        xyz = np.array([[.1, .2, .3], [.67, .30, .02], [.14, .043, .88],
                        [.18, .18, .18], [0., 0., 0.], [3., 1., .2]], dtype="<f4")
        for gamut, mode in (("rec709", 4), ("ap1", 2)):
            for model, family in enumerate(("original", "power", "pivot", "tail")):
                with self.subTest(gamut=gamut, family=family):
                    expected = oracle.run(xyz, {
                        "ui_mode": mode, "ui_compression_model": model, "ui_compression_strength": .72,
                        "ui_compression_knee": .55, "ui_compression_shape": -.75,
                        "ui_compression_density": 0., "ui_saturation_stops": 1.5,
                        "ui_clip_negative": 0, "ui_tone_curve_overlay": 0,
                    })
                    args = [gamut, family, .72, .55, -.75, 0., 1.5]
                    self.assertEqual(stream(args, xyz.tobytes()).stdout, expected.tobytes())

    def test_unclipped_reset_and_partial_last_block(self):
        data = np.array([-.01, .4, 2.], dtype="<f4").tobytes() * 4097
        args = ["rec709", "original", 0., .55, 0., 0., 0.]
        self.assertEqual(stream(args, data).stdout, data)

    def test_bad_arguments_and_pixels_fail_closed(self):
        args = ["ap1", "tail", .72, .55, .75, 0., 1.]
        for invalid in ([*args[:-1], "oops"], [*args[:-1], 5.], ["709", *args[1:]]):
            self.assertNotEqual(stream(invalid, bytes(12), check=False).returncode, 0)
        for malformed in (bytes(11), np.array([np.nan, .1, .2], dtype="<f4").tobytes()):
            self.assertNotEqual(stream(args, malformed, check=False).returncode, 0)
