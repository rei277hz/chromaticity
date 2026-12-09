"""Numerical obligations for the single-image full-Grade parameter ABI."""

import hashlib
import unittest
from dataclasses import replace

import numpy as np

from color_tools.kernel import (
    AppearanceSettings,
    AdaptanceSettings,
    LinearSettings,
    OutputSettings,
    Settings,
    ToneSettings,
    Warp6Settings,
    prepare,
)
from color_tools.kernel.stage2_parameters import (
    AP1_OUTPUT_BLUE_SLOT,
    AP1_OUTPUT_RED_SLOT,
    ADAPTANCE_SCALARS_SLOT,
    ADAPTANCE_TARGET_SLOTS,
    APPEARANCE_GAIN_SLOT,
    APPEARANCE_TONE_SLOT,
    GRADE_FLAGS_SLOT,
    LAST_PARAMETER_SLOT,
    OUTPUT_FLAGS_SLOT,
    OUTPUT_SCALARS_SLOT,
    PARAMETER_BUNDLE_SIGNATURE,
    PARAMETER_CONTENT_SIGNATURE,
    PARAMETER_IMAGE,
    PARAMETER_ROLE,
    PARAMETER_SCHEMA,
    PARAMETER_SHAPE,
    PARAMETER_ROLES,
    PreparedParameters,
    WARP_ANCHOR_SLOTS,
    WARP_HALF_INFLUENCE_SATURATION_SLOT,
    bind_parameter_bank,
    parameter_bank_images,
    parameter_bank_pair_images,
    parameter_bundle_receipt_matches,
    parameter_bundle_signature,
    parameter_content_signature,
    parameter_image_matches,
    prepare_parameters,
)
from color_tools.kernel.lut import basis


def _settings():
    return Settings(
        linear=LinearSettings(exposure=.35),
        tone=ToneSettings(black_compression_nits=2.),
        warp=Warp6Settings(
            exposure_stops=(.1, -.2, .3, -.4, .5, -.5),
            half_influence_saturation=.625,
            radial_spread=(2., -3., 4., -5., 6., -7.),
            radial_hue_offset=(1., -2., 3., -4., 5., -6.),
            perpendicular_spread=(7., -8., 9., -10., 11., -12.),
            perpendicular_hue_offset=(13., -14., 15., -16., 17., -18.),
        ),
        adaptance=AdaptanceSettings(
            targets=((1., -2.), (3., -4.), (5., -6.), (7., -8.)),
            half_influence_saturation=.4,
        ),
        appearance=AppearanceSettings(
            saturation_gain=1.2, saturation_contrast=.8, saturation_pivot=.7,
            shadow_chroma=-.3, highlight_chroma=.4,
            tone_crossover=.55, tone_crossover_width=1.6,
        ),
        output=OutputSettings(
            density=.05, density_pivot=.7, saturation_compression=True,
            saturation_knee=.6, saturation_ceiling=1.4,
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


class Stage2ParameterTests(unittest.TestCase):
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
            pixels[APPEARANCE_GAIN_SLOT],
            (appearance.saturation_gain, appearance.saturation_contrast,
             appearance.saturation_pivot, appearance.tone_crossover),
        )
        np.testing.assert_allclose(
            pixels[APPEARANCE_TONE_SLOT],
            (appearance.shadow_chroma, appearance.highlight_chroma,
             appearance.tone_crossover_width, 1.),
        )
        output = self.settings.output
        np.testing.assert_allclose(
            pixels[OUTPUT_SCALARS_SLOT],
            (output.density, output.density_pivot,
             output.saturation_knee, output.saturation_ceiling),
        )
        self.assertEqual(pixels[OUTPUT_FLAGS_SLOT, 0], 1.)
        np.testing.assert_allclose(
            pixels[ADAPTANCE_SCALARS_SLOT, :2],
            (self.settings.adaptance.half_influence_saturation, 1.),
        )
        np.testing.assert_allclose(
            pixels[ADAPTANCE_TARGET_SLOTS, :2], self.settings.adaptance.targets,
        )
        self.assertEqual(pixels[WARP_HALF_INFLUENCE_SATURATION_SLOT, 1],
                         self.settings.warp.half_influence_saturation)
        for index in range(6):
            self.assertEqual(
                pixels[WARP_ANCHOR_SLOTS[2 * index], 0],
                self.settings.warp.exposure_stops[index],
            )
            self.assertEqual(
                pixels[WARP_ANCHOR_SLOTS[2 * index + 1], 0],
                self.settings.warp.perpendicular_hue_offset[index],
            )
        self.assertEqual(pixels[GRADE_FLAGS_SLOT, 0], 1.)
        self.assertEqual(pixels[LAST_PARAMETER_SLOT + 1, 0], 0.)

    def test_ap1_boundary_output_conversion_is_packed_for_each_working_space(self):
        for space in ("ACEScg", "Linear Rec.2020", "Linear Rec.709"):
            with self.subTest(space=space):
                prepared = prepare(replace(self.settings, space=space), full_fields=True)
                parameters = prepare_parameters(prepared)
                expected = np.eye(3) if space == "ACEScg" else basis(space)[1]
                pixels = parameters.pixels[0]
                np.testing.assert_allclose(
                    pixels[AP1_OUTPUT_RED_SLOT, :3], expected[:, 0], rtol=0, atol=1e-7,
                )
                np.testing.assert_allclose(
                    pixels[AP1_OUTPUT_BLUE_SLOT, :3], expected[:, 2], rtol=0, atol=1e-7,
                )
                self.assertEqual(
                    pixels[GRADE_FLAGS_SLOT, 3], float(space == "ACEScg"),
                )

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
