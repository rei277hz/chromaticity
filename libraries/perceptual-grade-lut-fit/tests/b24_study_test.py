"""Exercise the photograph study with signed XYZ samples and no private image."""

import os
import subprocess
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b24_frames, b24_study
from tests.support import oracle


SAMPLES = np.array([
    [.004, .003, .12], [2.29702234, -.165475994, 17.48924255],
    [.18, .18, .18], [0., 0., 0.], [.35, .42, .09],
], dtype="<f4")


class StudyTests(unittest.TestCase):
    def test_signed_lightness_counts_do_not_depend_on_negative_xyz(self):
        stats = b24_study.inventory(SAMPLES[None])
        self.assertEqual(stats["negative_ja"], 2)
        self.assertEqual(stats["negative_ja_positive_xyz"], 1)
        self.assertGreater(stats["signed"]["hk_percentiles_0_50_100"][0], 0.)

    def test_b22_binary_stream_matches_release(self):
        for settings in b24_study.SETTINGS.values():
            s, k, d, clip = settings
            expected = oracle.run(SAMPLES, dict(ui_mode=2, ui_compression_strength=s, ui_compression_knee=k,
                                                ui_compression_density=d, ui_clip_negative=clip))
            result, _ = b24_frames.grade(SAMPLES, os.environ["B22"], settings)
            np.testing.assert_array_equal(result, expected)

    def test_b22_preserves_negative_lightness_and_c2_recovers_blue(self):
        signed = SAMPLES[b24_study.appearance(SAMPLES).ja < 0.]
        self.assertEqual(len(signed), 2)
        original, _ = b24_frames.grade(signed, os.environ["B22"], b24_frames.FULL)
        recovered, _ = b24_frames.grade(signed, os.environ["B24_C2"], b24_frames.FULL)
        self.assertTrue(np.all(b24_study.appearance(original).ja < 0.))
        self.assertTrue(np.all(b24_study.appearance(recovered).ja > 0.))

    def test_bypass_and_invalid_inputs(self):
        xyz = np.tile(SAMPLES, (1000, 1))
        for role in b24_study.SHOTS[1:]:
            host = os.environ[role.replace("-", "_")]
            result, _ = b24_frames.grade(xyz, host, (0., .55, .35, 0))
            self.assertEqual(xyz.tobytes(), result.tobytes())
            for data in (bytes(11), np.array([np.nan, 0., 0.], dtype="<f4").tobytes()):
                probe = subprocess.run([host, "1", ".65", "0", "0"], input=data, capture_output=True)
                self.assertNotEqual(probe.returncode, 0)

    def test_detail_and_visibility(self):
        source = np.array([[[0, 0, 200], [20, 30, 60]], [[10, 10, 10], [0, 0, 0]]], dtype=np.uint8)
        masks = {"all": np.ones((2, 2), bool), "none": np.zeros((2, 2), bool)}
        ident = b24_study.metrics(source, source, masks)
        lost = b24_study.metrics(source, np.zeros_like(source), masks)
        self.assertEqual(ident["all"]["detail_agreement"], 1.)
        self.assertEqual(lost["all"]["detail_agreement"], 0.)
        self.assertEqual(lost["all"]["black"], 2)
        self.assertIsNone(lost["all"]["median_hue_shift"])
        self.assertEqual(lost["none"], dict(count=0))
