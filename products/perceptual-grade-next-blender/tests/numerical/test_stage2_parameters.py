"""Whole-snapshot storage and numerical obligations for Grade role bundles."""

from dataclasses import replace
import hashlib
import math
import unittest

import numpy as np

from color_tools.kernel import (
    ColorSettings, LinearSettings, ToneSettings, WebSettings, prepare,
    prepare_tone,
)
from color_tools.kernel.boundary import prepare_boundary
from color_tools.kernel.settings import SPACES
from color_tools.kernel.adaptance_lookup import (
    CELLS as ADAPTANCE_LOOKUP_CELLS, grid as adaptance_grid, rho as adaptance_rho,
)
from color_tools.kernel.stage2_parameters import (
    ADAPTANCE_ANCHORS_SLOT, ADAPTANCE_SUPPORT_SLOT,
    MATRIX_BLUE_SLOT, MATRIX_NEUTRAL_SLOT, MATRIX_RED_SLOT,
    COLOR_FLAGS_SLOT, COLOR_ROLE_FIELDS, COLOR_SCALARS_SLOT, PARAMETER_BUNDLE_SIGNATURE,
    PARAMETER_CONTENT_SIGNATURE, PARAMETER_ROLE_SHAPES, PARAMETER_ROLES,
    PARAMETER_SCHEMA, PARAMETER_SHAPE, PreparedParameters,
    LAST_PARAMETER_SLOT, TONE_CHROMA_GAIN_SLOT, TONE_CHROMA_TONE_SLOT,
    TONE_DOMAIN_SLOT, TONE_JET_COUNT, TONE_SCALARS_SLOT,
    bind_parameter_bank, parameter_bundle_receipt_matches, parameter_bundle_signature,
    parameter_content_signature,
    parameter_image_matches,
    prepare_parameters, set_parameter_bundle_signature,
    SCALE_INTEGRAL_LOOKUP_CELLS, scale_integral_lookup,
    OUTPUT_MATRIX_ROW_SLOTS,
)
from color_tools.kernel.stage2_bindings import (
    PARAMETER_IMAGE, PARAMETER_ROLE, PARAMETER_ROLE_BINDING,
)


def complete(linear=LinearSettings(), tone=ToneSettings(), space="Linear Rec.709",
             color=ColorSettings()):
    return prepare(linear, tone, space, color=color, full_fields=True)


class PixelBuffer:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def foreach_get(self, output):
        output[:] = self.values.ravel()


class Image(dict):
    def __init__(self, pointer, role, values):
        super().__init__()
        self.pointer = pointer
        self.live = True
        self.is_dirty = False
        self.packed_file = object()
        self.values = np.asarray(values, dtype=np.float32)
        self.pixels = PixelBuffer(self.values)
        self.size = (self.values.shape[1], self.values.shape[0])
        self[PARAMETER_IMAGE] = PARAMETER_SCHEMA
        self[PARAMETER_ROLE] = role
        self[PARAMETER_CONTENT_SIGNATURE] = parameter_content_signature(self.values)

    def as_pointer(self):
        return self.pointer if self.live else 0


def image_bundle(start, offset):
    images = {
        role: Image(start + index, role, np.full(shape, offset + index, np.float32))
        for index, (role, shape) in enumerate(PARAMETER_ROLE_SHAPES.items())
    }
    primary = images["parameter"]
    for role, image in images.items():
        if role != "parameter":
            primary[PARAMETER_ROLE_BINDING + role] = image
    signatures = {role: image[PARAMETER_CONTENT_SIGNATURE]
                  for role, image in images.items()}
    bind_parameter_bank(images, signatures)
    return primary, images


class Stage2ParameterTests(unittest.TestCase):
    def test_compact_helper_roles_have_exact_rgba32f_shapes_and_bank_size(self):
        roles = prepare_parameters(complete()).roles
        self.assertEqual({role: values.shape for role, values in roles.items()}, {
            'parameter': PARAMETER_SHAPE,
            'web': (256, 2049, 4),
            'web_toe': (1, 1537, 4),
            'adaptance': (512, 257, 4),
        })
        self.assertEqual(sum(values.nbytes for values in roles.values()), 10530832)

    def test_content_signature_hashes_exact_contiguous_float32_bytes(self):
        source = np.arange(np.prod(PARAMETER_SHAPE), dtype=np.float32).reshape(PARAMETER_SHAPE)
        pixels = source[:, ::-1, :]
        expected = hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()

        self.assertEqual(parameter_content_signature(pixels), expected)

    def test_snapshot_owns_immutable_storage(self):
        result = prepare_parameters(complete())
        self.assertEqual(result.schema, PARAMETER_SCHEMA)
        self.assertEqual(result.pixels.shape, PARAMETER_SHAPE)
        self.assertEqual(result.pixels.nbytes, 8192)
        self.assertFalse(result.pixels.flags.writeable)
        with self.assertRaises(ValueError):
            result.pixels.flags.writeable = True
        source = result.pixels.copy()
        fields = {role: values.copy() for role, values in result.fields.items()}
        copied = PreparedParameters(source, fields=fields)
        source.fill(7.)
        np.testing.assert_array_equal(copied.pixels, result.pixels)
        for role, values in fields.items():
            values.fill(7.)
            np.testing.assert_array_equal(copied.fields[role], result.fields[role])
        with self.assertRaises(TypeError):
            copied.fields["web"] = fields["web"]

    def test_snapshot_reuses_only_arrays_with_immutable_bytes_backing(self):
        result = prepare_parameters(complete())
        pixels = np.frombuffer(result.pixels.tobytes(), dtype=np.float32).reshape(PARAMETER_SHAPE)
        fields = {
            role: np.frombuffer(values.tobytes(), dtype=np.float32).reshape(values.shape)
            for role, values in result.fields.items()
        }
        shared = PreparedParameters(pixels, fields=fields)
        self.assertTrue(np.shares_memory(shared.pixels, pixels))
        for role, values in fields.items():
            self.assertTrue(np.shares_memory(shared.fields[role], values))

        writable_owner = pixels.copy()
        read_only_view = writable_owner.view()
        read_only_view.flags.writeable = False
        isolated = PreparedParameters(read_only_view, fields=fields)
        writable_owner.fill(7.)
        np.testing.assert_array_equal(isolated.pixels, result.pixels)
        with self.assertRaises(ValueError):
            isolated.pixels.flags.writeable = True

    def test_complete_role_bundle_is_owned_immutable_and_matches_authored_settings(self):
        settings = ColorSettings(
            adaptance=((1., -1.),) * 4,
            web=WebSettings(hue_degrees=((2.,) * 6,) * 4,
                            log_chroma=((.25,) * 6,) * 4,
                            log_scale=((-.5,) * 6,) * 4),
        )
        result = prepare_parameters(complete(color=settings))
        self.assertEqual(tuple(result.roles), PARAMETER_ROLES)
        self.assertEqual(set(result.fields), set(COLOR_ROLE_FIELDS))
        self.assertEqual(result.roles["parameter"].shape, PARAMETER_SHAPE)
        for role in PARAMETER_ROLES[1:]:
            values = result.roles[role]
            self.assertEqual(values.shape, PARAMETER_ROLE_SHAPES[role])
            self.assertEqual(values.dtype, np.float32)
            self.assertFalse(values.flags.writeable)
            with self.assertRaises(ValueError):
                values.flags.writeable = True
        flags = result.pixels[0, COLOR_FLAGS_SLOT]
        np.testing.assert_array_equal(flags, (0., 0., 1., 1.))
        scalars = result.pixels[0, COLOR_SCALARS_SLOT]
        np.testing.assert_array_equal(scalars[:2], (0., .25))
        self.assertGreater(float(result.roles["web"].max()), 0.)

    def test_prepared_parameters_rejects_missing_mixed_or_malformed_role_fields(self):
        result = prepare_parameters(complete())
        with self.assertRaisesRegex(ValueError, "every Color role"):
            PreparedParameters(result.pixels)
        missing = dict(result.fields)
        missing.pop("web_toe")
        with self.assertRaisesRegex(ValueError, "every Color role"):
            PreparedParameters(result.pixels, fields=missing)
        mixed = dict(result.fields)
        mixed["web"] = result.fields["web_toe"]
        with self.assertRaisesRegex(ValueError, "Invalid Grade parameter field: web"):
            PreparedParameters(result.pixels, fields=mixed)
        nonfinite = dict(result.fields)
        nonfinite["adaptance"] = np.array(result.fields["adaptance"], copy=True)
        nonfinite["adaptance"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid Grade parameter field: adaptance"):
            PreparedParameters(result.pixels, fields=nonfinite)

    def test_adaptance_cardinal_support_is_packed_without_epsilon_thresholds(self):
        settings = ColorSettings(adaptance=((1e-20, 0.), (0., 0.), (0., -1.), (0., 0.)))
        prepared = complete(color=settings)
        pixels = prepare_parameters(prepared).pixels[0]
        np.testing.assert_array_equal(pixels[ADAPTANCE_ANCHORS_SLOT],
                                      np.asarray(prepared.color.anchors, np.float32))
        np.testing.assert_array_equal(pixels[ADAPTANCE_SUPPORT_SLOT], (1., 0., 1., 0.))

    def test_adaptance_inverse_grid_is_separate_from_the_mutable_parameter_bank(self):
        prepared = complete(color=ColorSettings(adaptance=((1., -.5),) * 4))
        values = prepare_parameters(prepared).roles['adaptance']
        table = prepared.color.adaptance_table
        semantic_rows = table.semantic_rows * table.segments
        np.testing.assert_array_equal(values[:semantic_rows],
                                      table.pixels[:semantic_rows])
        self.assertEqual(values.shape, (512, 257, 4))

        random = np.random.default_rng(713).random((100000, 2), dtype=np.float32)
        b = np.float32(random[:, 0] * np.float32(2./3.))
        p = random[:, 1]
        x = np.float32(b * np.float32(1.5*ADAPTANCE_LOOKUP_CELLS))
        y = np.float32(p * np.float32(ADAPTANCE_LOOKUP_CELLS))
        x0 = np.floor(x).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        x1 = np.minimum(ADAPTANCE_LOOKUP_CELLS, x0+1)
        y1 = np.minimum(ADAPTANCE_LOOKUP_CELLS, y0+1)
        tx, ty = np.float32(x-x0), np.float32(y-y0)
        table = adaptance_grid()
        lower = np.float32(table[y0, x0] + tx*(table[y0, x1]-table[y0, x0]))
        upper = np.float32(table[y1, x0] + tx*(table[y1, x1]-table[y1, x0]))
        actual_rho = np.float32(lower + ty*(upper-lower))
        expected_rho = np.asarray(adaptance_rho(b, p), dtype=np.float32)
        error = float(np.max(np.abs(actual_rho-expected_rho)))
        print({'adaptance_inverse_grid_cells': ADAPTANCE_LOOKUP_CELLS,
               'adaptance_inverse_grid_max_error': error}, flush=True)
        self.assertLessEqual(error, 1e-3)

    def test_scale_integral_grid_fills_only_the_adaptance_padding_rows(self):
        prepared = complete(color=ColorSettings(
            web=WebSettings(log_scale=((1., -1., .5, -.5, .25, -.25),) * 4),
        ))
        role = prepare_parameters(prepared).roles['adaptance']
        grid = scale_integral_lookup(prepared.color.anchors)
        table = prepared.color.adaptance_table
        start = table.semantic_rows * table.segments
        height, width = grid.shape[:2]

        self.assertEqual((start, height, width), (64, 256, 256))
        self.assertEqual(role.shape, (512, 257, 4))
        self.assertEqual(SCALE_INTEGRAL_LOOKUP_CELLS, 255)
        np.testing.assert_array_equal(role[start:start + height, :width], grid)
        np.testing.assert_array_equal(role[:start], table.pixels[:start])
        np.testing.assert_array_equal(role[start:start + height, width:], 0.)
        np.testing.assert_array_equal(role[start + height:], 0.)

    def test_parameter_image_receipt_rejects_mixed_role_generation(self):
        first, first_roles = image_bundle(100, 0.)
        second, second_roles = image_bundle(200, 10.)
        self.assertTrue(parameter_image_matches(first))
        self.assertTrue(parameter_image_matches(second))

        first[PARAMETER_ROLE_BINDING + "web"] = second_roles["web"]
        self.assertFalse(parameter_image_matches(first))
        first[PARAMETER_ROLE_BINDING + "web"] = first_roles["web"]

        self.assertEqual(len(first[PARAMETER_BUNDLE_SIGNATURE]), 64)
        first_roles["web"][PARAMETER_CONTENT_SIGNATURE] = "0" * 64
        self.assertFalse(parameter_image_matches(first))

    def test_bundle_signature_update_stamps_all_roles_after_staging(self):
        primary, images = image_bundle(300, 0.)
        signatures = {role: image[PARAMETER_CONTENT_SIGNATURE]
                      for role, image in images.items()}
        receipt = set_parameter_bundle_signature(primary, signatures)
        self.assertEqual(primary[PARAMETER_BUNDLE_SIGNATURE], receipt)
        self.assertTrue(all(image[PARAMETER_BUNDLE_SIGNATURE] == receipt
                            for image in images.values()))
        for image in images.values():
            image.pixels.foreach_get = lambda _output: self.fail("metadata check read pixels")
        self.assertTrue(parameter_bundle_receipt_matches(primary))
        signatures["web"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "contents do not match"):
            set_parameter_bundle_signature(primary, signatures)

    def test_bundle_signature_is_ordered_by_role_and_requires_complete_receipts(self):
        signatures = {role: str(index) * 64
                      for index, role in enumerate(PARAMETER_ROLES)}
        expected = parameter_bundle_signature(signatures)
        self.assertEqual(parameter_bundle_signature(dict(reversed(tuple(signatures.items())))),
                         expected)
        signatures.pop("web_toe")
        with self.assertRaisesRegex(ValueError, "every role"):
            parameter_bundle_signature(signatures)

    def test_matrix_preserves_the_existing_neutral_decomposition(self):
        prepared = complete(LinearSettings(
            exposure=.7, source_xy=(.34567, .3585), balance=(.4, -.2),
            spread=(45., -50.), heading=(-38., 72.),
        ))
        pixels = prepare_parameters(prepared).pixels[0]
        matrix = prepared.linear_to_cones
        expected_columns = (matrix[:, 0], matrix[:, 2], tuple(
            math.fsum(float(value) for value in row) for row in matrix
        ))
        for slot, expected in zip(
                (MATRIX_RED_SLOT, MATRIX_BLUE_SLOT, MATRIX_NEUTRAL_SLOT), expected_columns):
            np.testing.assert_array_equal(pixels[slot, :3], np.asarray(expected, np.float32))
        neutrals = np.array((0., .001, .18, 1., 1024.), np.float32)
        native = (pixels[MATRIX_RED_SLOT, :3] * np.zeros((len(neutrals), 1), np.float32)
                  + pixels[MATRIX_BLUE_SLOT, :3] * np.zeros((len(neutrals), 1), np.float32)
                  + pixels[MATRIX_NEUTRAL_SLOT, :3] * neutrals[:, None])
        expected = np.asarray(expected_columns[-1], np.float32) * neutrals[:, None]
        np.testing.assert_array_equal(native, expected)

    def test_working_space_output_adapter_uses_neutral_preserving_basis(self):
        for space in SPACES:
            with self.subTest(space=space):
                prepared = complete(space=space)
                pixels = prepare_parameters(prepared).pixels[0]
                boundary = prepared.boundary or prepare_boundary(
                    prepared.fl, prepared.aw, prepared.gamma,
                )
                output_matrix = prepared.from_cones @ boundary.inverse
                row_neutral_gains = np.asarray([
                    math.fsum(float(value) for value in row)
                    for row in output_matrix
                ])
                neutral_gain = math.fsum(row_neutral_gains) / 3.
                packed_rows = pixels[list(OUTPUT_MATRIX_ROW_SLOTS)]
                np.testing.assert_array_equal(
                    packed_rows[:, :3], output_matrix.astype(np.float32),
                )
                np.testing.assert_array_equal(
                    packed_rows[:, 3], np.full(3, neutral_gain, np.float32),
                )

                probes = np.asarray((
                    (0., 0., 0.),
                    (1., 1., 1.),
                    (269.6559143066406, 269.65625, 269.65625),
                    (0.25, 128., 1024.),
                ))
                red, green, blue = probes.T
                encoded = ((red-green)[:, None] * output_matrix[:, 0]
                           + (blue-green)[:, None] * output_matrix[:, 2]
                           + green[:, None] * row_neutral_gains)
                np.testing.assert_allclose(
                    encoded, probes @ output_matrix.T, rtol=2e-15, atol=2e-12,
                )

                runtime_probes = probes.astype(np.float32)
                red_delta = (runtime_probes[:, 0]-runtime_probes[:, 1])[:, None]
                blue_delta = (runtime_probes[:, 2]-runtime_probes[:, 1])[:, None]
                runtime_encoded = (
                    red_delta * packed_rows[None, :, 0]
                    + blue_delta * packed_rows[None, :, 2]
                    + runtime_probes[:, 1, None] * packed_rows[None, :, 3]
                )
                np.testing.assert_allclose(
                    runtime_encoded.astype(np.float64),
                    runtime_probes.astype(np.float64) @ output_matrix.T,
                    rtol=2e-6, atol=1e-4,
                )

                neutral_inputs = np.asarray((0., .001, .18, 1., 1024.), np.float32)
                neutral_output = (
                    (neutral_inputs-neutral_inputs)[:, None] * packed_rows[None, :, 0]
                    + (neutral_inputs-neutral_inputs)[:, None] * packed_rows[None, :, 2]
                    + neutral_inputs[:, None] * packed_rows[None, :, 3]
                ).astype(np.float32)
                expected_neutral = neutral_inputs[:, None] * packed_rows[None, :, 3]
                np.testing.assert_array_equal(neutral_output, expected_neutral)
                np.testing.assert_array_equal(
                    neutral_output,
                    np.broadcast_to(neutral_output[:, 1:2], neutral_output.shape),
                )

    def test_packed_tone_reproduces_existing_runtime_evaluation(self):
        settings = ToneSettings(input_nits=(8., 40., 235., 1150.), fit=2.)
        prepared = complete(tone=settings)
        pixels = prepare_parameters(prepared).pixels[0]
        table = replace(prepared.table, jets=pixels[:TONE_JET_COUNT, :3],
                        domain=float(pixels[TONE_DOMAIN_SLOT, 0]))
        black, span, slope, high = pixels[TONE_SCALARS_SLOT]
        h = np.r_[np.linspace(0., 600., 4097), np.geomspace(1e-8, 1e7, 257)].astype(np.float32)
        t = np.maximum(np.float32(0), h / np.float32(100) / span)
        z = np.minimum(t / np.float32(table.domain), np.float32(1))
        actual = np.float32(100) * (slope * t + table.evaluate(z))
        actual = np.where(t == np.float32(1), np.float32(100) * high, actual)
        np.testing.assert_array_equal(actual, prepared.tone.remap_table(h))

    def test_stage2_packs_unified_chroma_and_black_compression(self):
        tone = ToneSettings(black_compression_nits=.125, muted_gain=-1., vivid_gain=1.,
                            saturation_crossover=.2, shadow_chroma=-.75,
                            highlight_chroma=1.25, tone_crossover=.52)
        prepared = complete(tone=tone)
        pixels = prepare_parameters(prepared).pixels[0]
        self.assertGreater(float(pixels[TONE_SCALARS_SLOT, 0]), 0.)
        knee = (34.09902169100728 / 35.) * .4 / np.sqrt(1. - .2**2)
        np.testing.assert_array_equal(pixels[TONE_CHROMA_GAIN_SLOT],
                                      np.float32((.5, 2., knee, 1.)))
        np.testing.assert_array_equal(pixels[TONE_CHROMA_TONE_SLOT], (-.75, 1.25, 52., 1.))

    def test_stage2_parameter_validation_accepts_and_bounds_chroma_gain_endpoints(self):
        for muted, vivid, shadow, highlight in ((-4., 4., -4., 4.),
                                                 (4., -4., 4., -4.)):
            with self.subTest(muted=muted, vivid=vivid, shadow=shadow, highlight=highlight):
                prepared = prepare_parameters(complete(tone=ToneSettings(
                    muted_gain=muted, vivid_gain=vivid,
                    shadow_chroma=shadow, highlight_chroma=highlight,
                )))
                validated = PreparedParameters(prepared.pixels, fields=prepared.fields)
                np.testing.assert_array_equal(validated.pixels, prepared.pixels)

        prepared = prepare_parameters(complete(tone=ToneSettings(
            muted_gain=-4., vivid_gain=4., shadow_chroma=-4., highlight_chroma=4.,
        )))
        for slot, channel, value in (
            (TONE_CHROMA_GAIN_SLOT, 0, np.float32(16.01)),
            (TONE_CHROMA_GAIN_SLOT, 1, np.float32(16.01)),
            (TONE_CHROMA_TONE_SLOT, 0, np.float32(4.01)),
            (TONE_CHROMA_TONE_SLOT, 1, np.float32(4.01)),
        ):
            pixels = prepared.pixels.copy()
            pixels[0, slot, channel] = value
            with self.subTest(slot=slot, channel=channel), self.assertRaisesRegex(
                ValueError, "chroma parameters",
            ):
                PreparedParameters(pixels, fields=prepared.fields)

    def test_compressed_saturation_crossover_and_zero_knee(self):
        settings = ToneSettings(muted_gain=-1., vivid_gain=1.)
        self.assertEqual(settings.saturation_crossover, .5)
        ja = np.array((-70., 45.))
        for crossover in (0., .5, .99):
            with self.subTest(crossover=crossover):
                prepared = complete(tone=replace(settings, saturation_crossover=crossover))
                low, high, knee, active = prepare_parameters(prepared).pixels[0, TONE_CHROMA_GAIN_SLOT]
                self.assertEqual((low, high, active), (.5, 2., 1.))
                raw_ratio = (34.09902169100728 / 75.) * crossover / np.sqrt(1. - crossover**2)
                self.assertAlmostEqual(float(knee) * (35. / 75.), 2. * raw_ratio, places=6)
                chroma = np.abs(ja) * (raw_ratio if crossover else .3)
                gain = prepared.tone.chroma_gain(ja, chroma)
                expected = 1. if crossover else 2.
                np.testing.assert_allclose(gain, expected, rtol=1e-14)
                output = chroma * gain
                np.testing.assert_allclose(output * prepared.tone.chroma_gain(ja, output, invert=True),
                                           chroma, rtol=1e-14)

    def test_unified_chroma_runs_after_tone_and_uses_output_neutral_crossover(self):
        settings = ToneSettings(
            input_nits=(6., 42., 230., 1250.), fit=1.5,
            muted_gain=-1.2, vivid_gain=.8, saturation_crossover=.5,
            shadow_chroma=1.5, highlight_chroma=-1., tone_crossover=.45,
        )
        points = np.array(((18., 12., -4.), (72., 34., 16.),
                           (-35., 8., 11.), (150., -42., 29.)))
        tone_only_settings = replace(
            settings, muted_gain=0., vivid_gain=0., shadow_chroma=0., highlight_chroma=0.,
        )
        tone_only = complete(tone=tone_only_settings).tone.forward(points)
        prepared = complete(tone=settings).tone
        chroma = np.hypot(tone_only[:, 1], tone_only[:, 2])
        gain = prepared.chroma_gain(tone_only[:, 0], chroma)
        expected = tone_only.copy()
        expected[:, 1:] *= gain[:, None]
        actual = prepared.forward(points)
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
        np.testing.assert_allclose(prepared.inverse_appearance(actual), points,
                                   rtol=2e-12, atol=1e-12)

        crossover_chroma = np.array((3., 22., 90.))
        tonal_only = prepare_tone(replace(settings, muted_gain=0., vivid_gain=0.))
        np.testing.assert_array_equal(
            tonal_only.chroma_gain(np.full(3, 45.), crossover_chroma), np.ones(3),
        )

    def test_rejects_incomplete_or_incompatible_snapshot(self):
        prepared = complete()
        for invalid in (
            replace(prepared, tone=prepare_tone()),
            replace(prepared, tone=replace(prepared.tone, table=replace(prepared.table, cells=2048))),
            replace(prepared, linear=replace(prepared.linear, linear_to_cones=np.full((3, 3), np.inf))),
            replace(prepared, linear=replace(prepared.linear, linear_to_cones=np.full((3, 3), 2e38))),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                prepare_parameters(invalid)
        pixels = prepare_parameters(prepared).pixels.copy()
        pixels[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            PreparedParameters(pixels)
        pixels = prepare_parameters(prepared).pixels.copy()
        pixels[0, TONE_DOMAIN_SLOT, 3] = 0.
        with self.assertRaisesRegex(ValueError, "alpha"):
            PreparedParameters(pixels)
        pixels = prepare_parameters(prepared).pixels.copy()
        pixels[0, LAST_PARAMETER_SLOT + 1, 0] = 1.
        with self.assertRaisesRegex(ValueError, "reserved"):
            PreparedParameters(pixels)
        pixels = prepare_parameters(prepared).pixels.copy()
        pixels[0, OUTPUT_MATRIX_ROW_SLOTS[0], 3] += .01
        with self.assertRaisesRegex(ValueError, "neutral gains"):
            PreparedParameters(pixels)
        with self.assertRaisesRegex(ValueError, "schema"):
            PreparedParameters(prepare_parameters(prepared).pixels, schema=PARAMETER_SCHEMA + 1)
        with self.assertRaisesRegex(ValueError, "schema"):
            PreparedParameters(prepare_parameters(prepared).pixels, schema=10)


if __name__ == "__main__":
    unittest.main()
