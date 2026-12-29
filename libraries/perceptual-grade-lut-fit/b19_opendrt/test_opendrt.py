"""Technical checks of the official OpenDRT CPU adapter and SDR encoding."""
import math
import os
import struct
import subprocess
import unittest


def render(data):
    return subprocess.run([os.environ["OPENDRT_HOST"]], input=data, capture_output=True)


class OpenDRTHostTest(unittest.TestCase):
    def test_neutral_acescg_middle_grey(self):
        # Standard constrains 18% grey to 10 nits before dim-surround compensation.
        # Evaluate only that constraint, independently of the colour operations.
        def undo_toe(y):
            return (y + math.sqrt(y * (y + 4 * .003))) / 2

        grey = undo_toe(.1)
        scale = .185 * (grey ** (-1 / 1.66) - 1)
        peak = undo_toe((1 + scale / 128) ** 1.66)
        compensated = peak * (grey / peak) ** (1 / 1.05)
        code = (compensated ** 2 / (compensated + .003)) ** (1 / 2.4)
        result = render(struct.pack("<3f", .18, .18, .18))
        result.check_returncode()
        for channel in struct.unpack("<3f", result.stdout):
            self.assertAlmostEqual(channel, code, delta=2e-6)

    def test_signed_rgb_across_buffer_boundaries(self):
        signed = struct.pack("<3f", -.1, .2, .6)
        clipped = struct.pack("<3f", 0, .2, .6)
        result = render(signed * 1024 + clipped + signed)
        result.check_returncode()
        pixels = list(struct.iter_unpack("<3f", result.stdout))
        self.assertEqual(len(pixels), 1026)
        self.assertEqual(pixels[:1024], [pixels[-1]] * 1024)
        self.assertNotEqual(pixels[-1], pixels[-2])
        for pixel in pixels[-2:]:
            self.assertTrue(all(0 <= v <= 1 for v in pixel))

    def test_reject_incomplete_or_invalid_pixels(self):
        for invalid in (b"\0", struct.pack("<3f", 0, 0, math.nan)):
            self.assertNotEqual(render(invalid).returncode, 0)
