"""Physical luminance, PNG and BT.2124 contracts for B27 HDR comparisons."""
import os
import struct
import unittest
import zlib

import numpy as np

from color_tools.perceptual_grade_lut_fit import b27_hdr as hdr, b27_hdr_render as render


class HDRTest(unittest.TestCase):
    def test_picker_pq_and_rounding(self):
        # Absolute codes from the HDR Color Picker's ST 2084 transfer.
        codes = hdr.pq(np.array([100., 203., 1000.]))
        np.testing.assert_allclose(codes, [.5080784215, .5806888810, .7518270962], atol=1.e-10, rtol=0.)
        np.testing.assert_array_equal(hdr.quantize(codes), [33297, 38055, 49271])
        np.testing.assert_array_equal(hdr.quantize([-.1, 100.5 / 65535, 1.]), [0, 101, 49271])
        for invalid in (np.nan, -np.inf, np.inf):
            with self.assertRaises(ValueError):
                hdr.quantize([invalid])

    def test_views_output_absolute_pq(self):
        processor = render.aces_processor()
        rgb = np.repeat(np.array([0., .18, 1., 4., 1024.], np.float32), 3).reshape(1, 5, 3)
        self.assertEqual(set(render.VIEWS), {"ACES_HDR", "OpenDRT_HDR"})
        for name, (gamut, space, _, _) in render.VIEWS.items():
            self.assertEqual((gamut, space), ("ap1", "ACEScg"))
            codes = render.display_codes(name, rgb, processor, os.environ["B27_OPENDRT"])
            samples = hdr.decode(hdr.encode(hdr.quantize(codes)))
            # Both 1,000-nit views place middle grey near 14 nits. A second
            # PQ transform or 2.03 gain would violate this absolute range.
            self.assertTrue(np.all((samples[0, 1] > hdr.pq(12.) * 65535) &
                                   (samples[0, 1] < hdr.pq(18.) * 65535)), samples)
            self.assertTrue(np.all(samples[0, -1] > hdr.pq(900.) * 65535), samples)
            np.testing.assert_array_equal(samples, np.floor(np.clip(codes.astype(float), 0., .7518270962) *
                                                          65535. + .5))

    def test_rgb16_png(self):
        pixels = np.array([[[1, 257, 49271], [32767, 32768, 32769]],
                           [[2, 3, 4], [5, 6, 7]]], dtype=np.uint16)
        data = hdr.encode(pixels)
        np.testing.assert_array_equal(hdr.decode(data), pixels)
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        pos = 8
        for tag in (b"IHDR", b"cICP", b"IDAT", b"IEND"):
            size, name = struct.unpack_from(">I4s", data, pos)
            self.assertEqual(name, tag)
            payload = data[pos + 8:pos + 8 + size]
            self.assertEqual(struct.unpack_from(">I", data, pos + 8 + size)[0], zlib.crc32(name + payload))
            if name == b"IHDR":
                self.assertEqual(struct.unpack(">IIBBBBB", payload), (2, 2, 16, 2, 0, 0, 0))
            elif name == b"cICP":
                self.assertEqual(payload, bytes((9, 16, 0, 1)))
            elif name == b"IDAT":
                expected = b"".join(b"\0" + struct.pack(">6H", *row.ravel()) for row in pixels)
                self.assertEqual(zlib.decompress(payload), expected)
            pos += size + 12
        self.assertEqual(len(data), pos)
        for invalid in (data[:-1], data + b"?", data.replace(b"\x09\x10\x00\x01", b"\x0c\x10\x00\x01")):
            with self.assertRaises(ValueError):
                hdr.decode(invalid)
        for invalid in (pixels.astype(np.uint8), pixels[..., :2], pixels[:0]):
            with self.assertRaises(ValueError):
                hdr.encode(invalid)

    def test_linear_mean_and_partial_blocks(self):
        pixels = np.zeros((5, 5, 3), dtype=np.uint16)
        pixels[:2, :4] = 49271
        pixels[4, 4] = 38055
        block = hdr.reduced(pixels)
        self.assertEqual(block.shape, (2, 2, 3))
        # A half-black, half-peak block averages to ~500 nits in linear light.
        np.testing.assert_allclose(block[..., 0], [[hdr.pq(500.), hdr.pq(0.)],
                                                  [hdr.pq(0.), hdr.pq(203.)]], atol=1.e-5)
        np.testing.assert_allclose(block[..., 1:], 0., atol=1.e-12)
        # A saturated red independently exercises all three LMS and ICtCp rows.
        l, m, s = hdr.pq(1000. * np.array([1688, 683, 99]) / 4096.)
        expected = [(l + m) / 2., (6610*l - 13613*m + 7003*s) / 4096.,
                    (17933*l - 17390*m - 543*s) / 4096.]
        np.testing.assert_allclose(hdr.reduced(np.array([[[49271, 0, 0]]], dtype=np.uint16))[0, 0],
                                   expected, atol=1.e-5)

    def test_itp_weights_and_sliding_window(self):
        self.assertEqual(hdr.SCREEN, dict(metric="DeltaEITP", distance=5., block=4, minimum=.005,
                                          local_blocks=16, local_minimum=.5))
        a = np.zeros((20, 21, 3))
        b = np.zeros_like(a)
        b[2:18, 3:11, 1] = 5.1 / 360.
        b[2:18, 11:19, 1] = 4.9 / 360.
        self.assertEqual(hdr.visibility(a, b), (128 / 420, .5))
        for channel in (0, 2):
            b.fill(0.)
            b[2:18, 3:19, channel] = 5.1 / 720.
            self.assertEqual(hdr.visibility(a, b), (256 / 420, 1.))
        self.assertEqual(hdr.visibility(a, a), (0., 0.))
