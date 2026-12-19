"""Numerical obligations for the single-image full-Grade parameter ABI."""

import hashlib
import unittest
from dataclasses import replace

import numpy as np

from color_tools.kernel import (
    AppearanceSettings,
    AdaptanceSettings,
    LinearSettings,
    Settings,
    ToneSettings,
    Warp6Settings,
    prepare,
)
from color_tools.kernel.grade_parameters import (
    ADAPTANCE_TARGET_SLOTS,
    APPEARANCE_SCALARS_SLOT,
    APPEARANCE_TONE_SLOT,
    GRADE_FLAGS_SLOT,
    LAST_PARAMETER_SLOT,
    OUTPUT_MATRIX_ROW_SLOTS,
    WARP_APPEARANCE_SLOT,
    PARAMETER_BUNDLE_SIGNATURE,
    PARAMETER_CONTENT_SIGNATURE,
    PARAMETER_IMAGE,
    PARAMETER_ROLE,
    PARAMETER_SCHEMA,
    PARAMETER_SHAPE,
    PARAMETER_ROLES,
    PreparedParameters,
    WARP_ANCHOR_SLOTS,
    bind_parameter_bank,
    parameter_bank_images,
    parameter_bank_pair_images,
    parameter_bundle_receipt_matches,
    parameter_bundle_signature,
    parameter_content_signature,
    parameter_image_matches,
    prepare_parameters,
)
from color_tools.kernel.settings import SPACES
from color_tools.kernel.warp6 import anchor_matrix


def _settings():
    return Settings(
        linear=LinearSettings(exposure=.35),
        tone=ToneSettings(black_compression_nits=2.),
        warp=Warp6Settings(
            exposure_stops=(.1, -.2, .3, -.4, .5, -.5),
            neutral_protection=.625,
            radial_spread=(2., -3., 4., -5., 6., -7.),
            radial_hue_offset=(1., -2., 3., -4., 5., -6.),
            perpendicular_spread=(7., -8., 9., -10., 11., -12.),
            perpendicular_hue_offset=(13., -14., 15., -16., 17., -18.),
        ),
        adaptance=AdaptanceSettings(
            targets=((1., -2.), (3., -4.), (5., -6.), (7., -8.)),
        ),
        appearance=AppearanceSettings(
            saturation_contrast=.8, saturation_pivot=.7,
            shadow_chroma=-.3, highlight_chroma=.4,
            tone_crossover=.55, tone_crossover_width=1.6,
            chroma_compression_strength=1.3, saturation_knee=.75, compression_slope=-.4,
        ),
    )


class _Pixels:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def foreach_get(self, output):
        output[:] = self.values.ravel()


class _Image(dict):
    def __init__(self, pointer, values):
        super().__init__()
        self.pointer = pointer
        self.values = np.asarray(values, dtype=np.float32)
        self.pixels = _Pixels(self.values)
        self.size = (self.values.shape[1], self.values.shape[0])
        self.is_dirty = False
        self.packed_file = object()
        self[PARAMETER_IMAGE] = PARAMETER_SCHEMA
        self[PARAMETER_ROLE] = "parameter"
        self[PARAMETER_CONTENT_SIGNATURE] = parameter_content_signature(self.values)

    def as_pointer(self):
        return self.pointer


class GradeParameterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = _settings()
        cls.prepared = prepare(cls.settings, full_fields=True)
        cls.parameters = prepare_parameters(cls.prepared)

    def test_single_parameter_role_and_shape(self):
        self.assertEqual(PARAMETER_ROLES, ("parameter",))
        self.assertEqual(tuple(self.parameters.roles), PARAMETER_ROLES)
        self.assertEqual(self.parameters.pixels.shape, PARAMETER_SHAPE)
        self.assertEqual(self.parameters.pixels.dtype, np.float32)
        self.assertFalse(self.parameters.pixels.flags.writeable)
        self.assertEqual(self.parameters.pixels.nbytes, 8192)

    def test_all_new_stage_controls_are_packed(self):
        pixels = self.parameters.pixels[0]
        appearance = self.settings.appearance
        np.testing.assert_allclose(
            pixels[APPEARANCE_SCALARS_SLOT],
            (appearance.saturation_contrast, appearance.saturation_pivot, appearance.tone_crossover,
             appearance.chroma_compression_strength),
        )
        self.assertEqual(WARP_APPEARANCE_SLOT, 272)
        self.assertEqual(LAST_PARAMETER_SLOT, 284)
        np.testing.assert_allclose(
            pixels[WARP_APPEARANCE_SLOT],
            (self.settings.warp.neutral_protection, (34.09902169100728 / 75.) * .75 / np.sqrt(1. - .75**2),
             -.4, 1.),
        )
        np.testing.assert_allclose(
            pixels[APPEARANCE_TONE_SLOT],
            (appearance.shadow_chroma, appearance.highlight_chroma,
             appearance.tone_crossover_width, 1.),
        )
        self.assertEqual(ADAPTANCE_TARGET_SLOTS[0], GRADE_FLAGS_SLOT + 1)
        np.testing.assert_allclose(
            pixels[ADAPTANCE_TARGET_SLOTS, :2], self.settings.adaptance.targets,
        )
        for index in range(6):
            slot = WARP_ANCHOR_SLOTS[2 * index]
            warp = self.settings.warp
            self.assertEqual(pixels[slot, 0], warp.exposure_stops[index])
            self.assertEqual(pixels[slot, 1], warp.radial_hue_offset[index])
            np.testing.assert_array_equal(
                pixels[slot + 1], anchor_matrix(warp, index).astype(np.float32).ravel(),
            )
        self.assertEqual(pixels[GRADE_FLAGS_SLOT, 0], 1.)
        np.testing.assert_array_equal(pixels[LAST_PARAMETER_SLOT + 1], (0., 0., 0., 1.))

    def test_shoulder_enables_appearance_independently(self):
        for strength in (0., 1.):
            settings = Settings(appearance=AppearanceSettings(
                chroma_compression_strength=strength, saturation_knee=.95, compression_slope=.6,
            ))
            prepared = prepare(settings, full_fields=True)
            pixels = prepare_parameters(prepared).pixels[0]
            self.assertEqual(pixels[APPEARANCE_TONE_SLOT, 3], strength)
            self.assertEqual(prepared.identity_grade, strength == 0.)
        for slope in (-.7, .7):
            with self.assertRaises(ValueError):
                AppearanceSettings(saturation_knee=.95, compression_slope=slope)

    def test_shoulder_continues_above_cube_white_and_preserves_sign(self):
        settings = AppearanceSettings(chroma_compression_strength=1., saturation_knee=0., compression_slope=-.5)
        source = np.array([[0., 120., 160.], [1050., 120., 160.], [-1200., 120., 160.]])
        mapped = self.prepared._appearance_gain(source, settings)
        np.testing.assert_allclose(mapped[:, 1:], source[:, 1:] / 3.)
        np.testing.assert_allclose(mapped[:, 0], [0., 1050. + 200. / 3., -1200. - 200. / 3.])

    def test_decode_matrix_is_packed_for_each_working_space(self):
        for index, space in enumerate(SPACES):
            with self.subTest(space=space):
                prepared = prepare(replace(self.settings, space=space),
                                   full_fields=True)
                parameters = prepare_parameters(prepared)
                pixels = parameters.pixels[0]
                np.testing.assert_allclose(
                    pixels[OUTPUT_MATRIX_ROW_SLOTS, :3], prepared.linear.from_cones,
                )
                self.assertEqual(
                    pixels[GRADE_FLAGS_SLOT, 3], float(space == "ACEScg"),
                )

    def test_reject_invalid_packed_shoulder(self):
        for slot, channel, value in (
            (APPEARANCE_SCALARS_SLOT, 3, -1.), (APPEARANCE_TONE_SLOT, 3, 0.),
            (WARP_APPEARANCE_SLOT, 1, 1.5), (WARP_APPEARANCE_SLOT, 2, -1.1),
        ):
            with self.subTest(slot=slot, channel=channel, value=value):
                values = self.parameters.pixels.copy()
                values[0, slot, channel] = value
                with self.assertRaisesRegex(ValueError, "chroma compression"):
                    PreparedParameters(values)
        values = self.parameters.pixels.copy()
        values[0, WARP_APPEARANCE_SLOT, 1:3] = 1.2, .8
        with self.assertRaisesRegex(ValueError, "chroma compression"):
            PreparedParameters(values)

    def test_reject_invalid_warp_and_grade_flags(self):
        for slot, channel, value in (
            (WARP_APPEARANCE_SLOT, 0, -.1), (WARP_APPEARANCE_SLOT, 3, 0.), (GRADE_FLAGS_SLOT, 0, .5),
        ):
            with self.subTest(slot=slot, channel=channel, value=value):
                values = self.parameters.pixels.copy()
                values[0, slot, channel] = value
                with self.assertRaises(ValueError):
                    PreparedParameters(values)

    def test_parameter_storage_is_immutable_and_hashes_exact_bytes(self):
        source = self.parameters.pixels.copy()
        result = PreparedParameters(source)
        self.assertFalse(result.pixels.flags.writeable)
        expected = hashlib.sha256(source.tobytes()).hexdigest()
        self.assertEqual(parameter_content_signature(result.pixels), expected)
        with self.assertRaises(ValueError):
            result.pixels.flags.writeable = True

    def test_parameter_bank_receipts_require_one_distinct_role_image(self):
        first = _Image(1, self.parameters.pixels)
        second = _Image(2, self.parameters.pixels)
        bind_parameter_bank({"parameter": first})
        bind_parameter_bank({"parameter": second})
        self.assertTrue(parameter_image_matches(first))
        self.assertTrue(parameter_bundle_receipt_matches(first))
        self.assertEqual(parameter_bank_images(first), {"parameter": first})
        pair = parameter_bank_pair_images((first, second))
        self.assertEqual(len(pair), 2)
        self.assertEqual(set(pair[0]), {"parameter"})
        self.assertEqual(
            first[PARAMETER_BUNDLE_SIGNATURE],
            parameter_bundle_signature({"parameter": first[PARAMETER_CONTENT_SIGNATURE]}),
        )

    def test_parameter_image_rejects_reserved_tail_values(self):
        values = self.parameters.pixels.copy()
        values[0, LAST_PARAMETER_SLOT + 1, 0] = 1.
        with self.assertRaises(ValueError):
            PreparedParameters(values)


if __name__ == "__main__":
    unittest.main()
