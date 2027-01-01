"""Numerical obligations for the single-image full-Grade parameter ABI."""

import hashlib
import unittest
from dataclasses import replace

import numpy as np

from color_tools.kernel import (
    AppearanceSettings,
    ToningSettings,
    LinearSettings,
    Settings,
    ToneSettings,
    Warp6Settings,
    prepare,
)
from color_tools.kernel.grade_parameters import (
    TONING_TARGET_SLOTS,
    APPEARANCE_SCALARS_SLOT,
    TONE_SCALARS_SLOT, TONE_DOMAIN_SLOT, TONE_SEGMENT_SLOTS,
    GRADE_FLAGS_SLOT,
    LAST_PARAMETER_SLOT,
    OUTPUT_MATRIX_ROW_SLOTS,
    REGIONAL_SLOT, REGIONAL_CELLS,
    PARAMETER_BUNDLE_SIGNATURE,
    PARAMETER_CONTENT_SIGNATURE,
    PARAMETER_IMAGE,
    PARAMETER_ROLE,
    PARAMETER_SCHEMA,
    PARAMETER_SHAPE,
    PARAMETER_ROLES,
    PreparedParameters,
    WARP_ANCHOR_SLOTS, WARP_EXPOSURE_SLOTS, WARP_SEGMENT_SLOTS,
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
from color_tools.kernel.warp6 import rational, sectors
from color_tools.kernel.pg014_spec import REGIONAL_PEAK, SATURATION_PIVOT, black_endpoint
from color_tools.kernel.prepare import regional_gain, regional_position


def _settings():
    return Settings(
        linear=LinearSettings(exposure=.35),
        tone=ToneSettings(input_ev=(1., -1., .4), merged_black_level=2., midtone_contrast=.4),
        warp=Warp6Settings(
            exposure_stops=(.1, -.2, .3, -.4, .5, -.5),
            neutral_protection=.625,
            radial_density=(2., -3., 4., -5., 6., -7.),
            radial_hue_offset=(1., -2., 3., -4., 5., -6.),
            midpoint_density=(.7, -.8, .9, -1., .1, -.2),
            midpoint_hue=(13., -14., 15., -16., 17., -18.),
        ),
        toning=ToningSettings(
            targets=((1., -2.), (3., -4.), (5., -6.), (7., -8.), (9., -10.)),
        ),
        appearance=AppearanceSettings(
            saturation_contrast=.8, saturation_stops=.7,
            shadow_saturation=1.3, highlight_saturation=-.4,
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
        cls.prepared = prepare(cls.settings)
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
        np.testing.assert_allclose(pixels[APPEARANCE_SCALARS_SLOT],
                                   (appearance.saturation_contrast, 2.**appearance.saturation_stops,
                                    SATURATION_PIVOT, self.settings.warp.neutral_protection))
        tone = self.prepared.tone
        np.testing.assert_allclose(pixels[TONE_SCALARS_SLOT], (2., black_endpoint(2.), tone.slopes[0], 1.))
        np.testing.assert_allclose(pixels[TONE_DOMAIN_SLOT], tone.source[1:] * 100.)
        np.testing.assert_allclose(pixels[TONE_SEGMENT_SLOTS, :3],
                                   np.column_stack((tone.rates, tone.slopes[:-1], tone.slopes[1:])))
        np.testing.assert_allclose(pixels[TONING_TARGET_SLOTS, :2], self.settings.toning.targets)
        np.testing.assert_allclose(pixels[list(WARP_ANCHOR_SLOTS)], sectors(self.settings.warp).reshape(-1, 4))
        np.testing.assert_array_equal(pixels[GRADE_FLAGS_SLOT], (1., 1., 0., 1.))
        np.testing.assert_array_equal(pixels[LAST_PARAMETER_SLOT + 1], (0., 0., 0., 1.))

    def test_direct_warp_records_match_the_sector_equations(self):
        pixels = self.parameters.pixels[0].astype(np.float64)
        wheel = sectors(self.settings.warp)
        t = np.linspace(0., 1., 33)
        for i, (sector, tangent, density) in enumerate(wheel):
            offset, gap, split, ev = sector
            base, delta = pixels[WARP_EXPOSURE_SLOTS[i], :2]
            np.testing.assert_allclose(base + t*delta, ev + t*(tangent[3] - ev), atol=1e-7)
            for half in range(2):
                k = 2*i + half
                origin, span, left, curvature = pixels[WARP_SEGMENT_SLOTS[k]]
                y = t*(t + left*(1.-t)) / (1. + curvature*t*(1.-t))
                actual = origin + span*y - np.radians(30.*t)
                width = (split, 1.-split)[half]
                f = rational(t, gap*width / 30., tangent[half], tangent[half+1])
                expected = offset + gap*(half*split + width*f) - 30.*(half + t)
                np.testing.assert_allclose(actual, np.deg2rad(expected), atol=1e-7)
                a, center, b = pixels[WARP_ANCHOR_SLOTS[3 * i + 2], :3]
                x = t + half - 1.
                gain = center + np.maximum(-x, 0.) * (a - center) + np.maximum(x, 0.) * (b - center)
                expected = (1.-t)*density[half] + t*density[half+1]
                np.testing.assert_allclose(gain, expected, atol=1e-7)

    def test_each_regional_control_enables_appearance_independently(self):
        for field in ("shadow_saturation", "highlight_saturation"):
            for amount in (-2., 0., 2.):
                prepared = prepare(Settings(appearance=AppearanceSettings(**{field: amount})))
                pixels = prepare_parameters(prepared).pixels[0]
                cells = pixels[REGIONAL_SLOT:LAST_PARAMETER_SLOT + 1]
                self.assertEqual(cells[0, 0], 2.**prepared.appearance.shadow_saturation)
                self.assertAlmostEqual(cells[-1].sum(), 2.**prepared.appearance.highlight_saturation, places=5)
                self.assertEqual(prepared.identity_grade, amount == 0.)

    def test_regional_table_at_extreme_slider_settings(self):
        h = np.linspace(0., 1.1 * REGIONAL_PEAK, 32769, dtype=np.float32)
        x = np.minimum(h * np.float32(REGIONAL_CELLS / REGIONAL_PEAK), np.float32(REGIONAL_CELLS))
        i = np.minimum(x.astype(np.int32), REGIONAL_CELLS - 1)
        t = (x - i).astype(np.float32)
        maximum = 0.
        for shadow in (-2., 2.):
            for highlight in (-2., 2.):
                appearance = AppearanceSettings(shadow_saturation=shadow, highlight_saturation=highlight)
                pixels = prepare_parameters(prepare(Settings(appearance=appearance))).pixels[0]
                a, b, c, d = pixels[REGIONAL_SLOT + i].T
                gain = a + t * (b + t * (c + t * d))
                expected = regional_gain(regional_position(h.astype(np.float64)), appearance)
                maximum = max(maximum, np.max(np.abs(gain / expected - 1.)),
                              np.max(np.abs((1. / gain) * expected - 1.)))
        print(f"Maximum relative regional gain error across {4 * len(h)} probes in both directions = {maximum:.6g}")
        self.assertLess(maximum, 5.e-6)

    def test_decode_matrix_is_packed_for_each_working_space(self):
        for index, space in enumerate(SPACES):
            with self.subTest(space=space):
                prepared = prepare(replace(self.settings, space=space))
                parameters = prepare_parameters(prepared)
                pixels = parameters.pixels[0]
                np.testing.assert_allclose(
                    pixels[OUTPUT_MATRIX_ROW_SLOTS, :3], prepared.linear.from_cones,
                )
                self.assertEqual(
                    pixels[GRADE_FLAGS_SLOT, 3], float(self.settings.warp.scales),
                )

    def test_reject_invalid_packed_appearance(self):
        for slot, channel, value in (
            (APPEARANCE_SCALARS_SLOT, 3, -1.), (APPEARANCE_SCALARS_SLOT, 1, 0.),
            (REGIONAL_SLOT, 0, 0.), (LAST_PARAMETER_SLOT, 2, 10.),
        ):
            with self.subTest(slot=slot, channel=channel, value=value):
                values = self.parameters.pixels.copy()
                values[0, slot, channel] = value
                with self.assertRaisesRegex(ValueError, "Appearance"):
                    PreparedParameters(values)
        values = self.parameters.pixels.copy()
        values[0, APPEARANCE_SCALARS_SLOT, 3] = 1.51
        with self.assertRaisesRegex(ValueError, "Appearance"):
            PreparedParameters(values)

    def test_reject_invalid_warp_and_grade_flags(self):
        for slot, channel, value in (
            (WARP_ANCHOR_SLOTS[0], 1, 0.), (WARP_ANCHOR_SLOTS[2], 0, -1.),
            (WARP_ANCHOR_SLOTS[2], 1, 0.), (WARP_EXPOSURE_SLOTS[3], 3, 0.),
            (TONE_SCALARS_SLOT, 1, 0.), (TONE_SCALARS_SLOT, 2, 0.),
            (WARP_SEGMENT_SLOTS[9], 3, -2.), (WARP_SEGMENT_SLOTS[11], 1, 0.),
            (TONE_SEGMENT_SLOTS[0], 1, 0.), (TONE_DOMAIN_SLOT, 0, 0.),
            (APPEARANCE_SCALARS_SLOT, 3, -.1), (GRADE_FLAGS_SLOT, 0, .5),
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
