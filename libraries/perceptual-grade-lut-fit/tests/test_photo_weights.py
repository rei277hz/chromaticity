from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import OpenEXR
from colour.models import log_encoding_Cineon

from color_tools.perceptual_grade_lut_fit import generate_photo_weights as generator
from color_tools.perceptual_grade_lut_fit.weights import VERTEX_COUNT, load_profile


def write_exr(path, rgb, shape=(1, 1), dtype=np.float16, header=None, alpha=None):
    channels = {
        name: np.full(shape, value, dtype=dtype)
        for name, value in zip("RGB", rgb, strict=True)
    }
    if alpha is not None:
        channels["A"] = np.full(shape, alpha, dtype=np.float16)
    with OpenEXR.File(header or {}, channels) as image:
        image.write(str(path))
    return path


def write_length_prefixed_xmp_exr(path, rgb, color_interop_id):
    xmp = b"x" * 8837
    header = {
        "adobe:xmp": "\0" * 4 + xmp.decode("ascii"),
        "colorInteropID": color_interop_id,
    }
    write_exr(path, rgb, header=header)

    data = bytearray(path.read_bytes())
    marker = b"adobe:xmp\0string\0"
    value_offset = data.index(marker) + len(marker) + 4
    data[value_offset:value_offset + 4] = len(xmp).to_bytes(4, "little")
    path.write_bytes(data)
    return bytes(data)


class PhotoWeightTests(unittest.TestCase):
    def test_tetrahedra_and_red_fastest_order(self):
        base = 5 + 33 * 11 + 1089 * 17
        stride = [1, 33, 1089]
        for a, b, c in permutations(range(3)):
            with self.subTest(order=(a, b, c)):
                fraction = np.zeros(3)
                fraction[[a, b, c]] = [.875, .5, .25]
                code = (np.array([5, 11, 17]) + fraction) / 32
                weights = np.zeros(VERTEX_COUNT)
                generator._add_tetrahedral_mass(weights, code[None, :], 1.)
                expected = np.zeros(VERTEX_COUNT)
                indices = [base, base + stride[a], base + stride[a] + stride[b],
                           base + sum(stride)]
                expected[indices] = [.125, .375, .25, .25]
                np.testing.assert_array_equal(weights, expected)

    def test_hdr_signed_endpoints_equal_photo_mass_and_alpha(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            dark = write_exr(directory / "dark.exr", [-32] * 3, alpha=np.nan)
            bright = write_exr(directory / "bright.exr", [100] * 3, shape=(5, 7), alpha=0.)
            weights = generator.generate_weights([bright, dark], chunk_pixels=6)
            expected = np.zeros(VERTEX_COUNT)
            expected[[0, -1]] = .5
            np.testing.assert_allclose(weights, expected, rtol=0., atol=1e-14)
            np.testing.assert_array_equal(
                generator.generate_weights([dark, bright], chunk_pixels=6), weights
            )

    def test_red_primary_gamut_conversion_and_exposure_mixture(self):
        with TemporaryDirectory() as tmp:
            path = write_exr(Path(tmp) / "red.exr", [2., 0., 0.])
            weights = generator.generate_weights([path])
        # Rec.2020 red contributes 1.660491 to Rec.709 red. Both other
        # components of this sample stay below the signed Cineon range.
        expected = np.zeros(VERTEX_COUNT)
        for gain, mass in zip((.25, .5, 1., 2., 4.), (.1, .2, .4, .2, .1), strict=True):
            red = np.clip(log_encoding_Cineon(2. * 1.6604910021084345 * gain), 0., 1.) * 32.
            lower = min(int(red), 31)
            fraction = red - lower
            expected[lower] += (1. - fraction) * mass
            expected[lower + 1] += fraction * mass
        np.testing.assert_allclose(weights, expected, rtol=0., atol=1e-10)

    def test_folder_generation_and_reproducible_output(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = write_exr(directory / "a.EXR", [0.] * 3,
                              header={"colorInteropID": "lin_rec2020_scene"})
            second = write_exr(directory / "b.exr", [-.001] * 3, header={
                "chromaticities": (.708, .292, .170, .797, .131, .046, .3127, .329),
                "colorInteropID": "\x10\0\0\0Linear Rec. 2020",
            })
            (directory / "not-an-exr.png").touch()
            (directory / "nested").mkdir()
            (directory / "nested" / "ignore.exr").touch()
            self.assertEqual(generator.photo_paths(directory), [first, second])
            args = ["--photos", str(directory), "--output-dir", str(directory / "out")]
            output = generator.main(args)
            weights, info = load_profile(output)
            self.assertEqual(info["photo_count"], 2)
            # Cineon encodes scene black above zero. Signed samples in range
            # contribute to even darker lattice vertices.
            self.assertEqual(weights[0], 0.)
            self.assertGreater(weights[1 + 33 + 1089], 0.)
            self.assertGreater(weights[3 * (1 + 33 + 1089)], 0.)
            archive = output.read_bytes()
            self.assertEqual(archive, generator.main(args).read_bytes())

    def test_length_prefixed_adobe_xmp_does_not_change_pixels_or_color_tags(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            color_tag = "\x10\0\0\0Linear Rec. 2020"
            photo = directory / "photo.exr"
            original = write_length_prefixed_xmp_exr(photo, [0.25, 0.5, 1.], color_tag)
            baseline = write_exr(directory / "baseline.exr", [0.25, 0.5, 1.])

            np.testing.assert_array_equal(
                generator.generate_weights([photo]),
                generator.generate_weights([baseline]),
            )
            self.assertEqual(photo.read_bytes(), original)

            conflict = directory / "conflict.exr"
            write_length_prefixed_xmp_exr(conflict, [0.25, 0.5, 1.], "lin_ap1_scene")
            with self.assertRaisesRegex(ValueError, r"conflict\.exr.*colorInteropID"):
                generator.generate_weights([conflict])

    def test_rejects_nonfinite_rgb_conflicting_metadata_and_non_half(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.exr"
            cases = (
                ({"rgb": [0., np.nan, 0.]}, "non-finite"),
                ({"rgb": [0., 0., np.inf]}, "non-finite"),
                ({"header": {"colorInteropID": "lin_ap1_scene"}}, "colorInteropID"),
                ({"header": {"colorSpace": "sRGB"}}, "colorSpace"),
                ({"header": {"acesImageContainerFlag": 1}}, "ACES"),
                ({"header": {"chromaticities": (.64, .33, .30, .60, .15, .06, .3127, .329)}},
                 "chromaticities"),
                ({"dtype": np.float32}, "16-bit"),
            )
            for kwargs, message in cases:
                with self.subTest(message=message):
                    write_exr(path, **{"rgb": [0.] * 3, **kwargs})
                    with self.assertRaisesRegex(ValueError, rf"bad\.exr.*{message}"):
                        generator.generate_weights([path])
