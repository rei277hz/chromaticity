"""Independent Warp preparation and parameter atlas gates."""
from dataclasses import asdict, replace
import json
import unittest
import numpy as np

from color_tools.kernel import ColorSettings, WebSettings, ToneSettings, prepare as runtime_prepare
from color_tools.kernel.color_prepare import (
    COLOR_TABLE_ERROR_LIMIT, _audit_field, _generate_field, _prepare_tables, audit_color)
from color_tools.kernel.layouts import FIELD_LATTICE, WEB_SCALE_RING_TEXELS, supported_cells
from color_tools.perceptual_grade_reference.grading import (
    Color, ColorSettings as ReferenceColor, Tone, ToneSettings as ReferenceTone)
from tools.perceptual_grade.reports.gate_policy import (
    field_passed, scalar_limits, texture_admission_policy)


def prepare(*args, **kwargs):
    """Numerical tests explicitly audit fixed runtime fields outside updates."""
    value = runtime_prepare(*args, **kwargs)
    return replace(value, color=audit_color(value.color))


def oracle(settings, tone=ToneSettings()):
    return Color(ReferenceColor(**asdict(settings)), Tone(ReferenceTone(peak_nits=tone.peak_nits)))


def legacy_toe(prepared):
    """Strict scalar regression uses the original precision, apart from admission."""
    if prepared.web_toe_table.cells == 524288:
        return prepared.web_toe_table
    originals = {table.name: table for table in prepared.tables}
    def builder(name, evaluator, fields, mapping, domain, knots=(), scales=None, **kwargs):
        if name != 'Web toes':
            return originals[name]
        table = _generate_field(name, evaluator, fields, mapping, domain, knots, scales,
                                cells=524288, **kwargs)
        return _audit_field(table, evaluator, knots)
    return _prepare_tables(prepared, builder=builder).web_toe_table


class ColorPreparationTests(unittest.TestCase):
    def check_field_audit(self, table, settings):
        """Keep raw precision complete even for HDR-admitted field layouts."""
        limits = scalar_limits(table, settings)
        policy = texture_admission_policy(table.name)
        print(json.dumps(dict(kind='color_scalar_audit', role=table.name,
            cells=table.cells, admission=policy, scalar_limits=limits,
            scalar_passed=field_passed(table, settings), audit_complete=table.audit_complete,
            probe_count=table.probe_count, conditioned_error=table.max_error,
            pointwise_error=table.max_pointwise_error, mapper_error=table.max_mapper_error,
            relative_interpolation_error=table.max_relative_interpolation_error,
            absolute_interpolation_error=table.max_absolute_interpolation_error,
            field_errors=table.field_errors.tolist(), witness=table.audit_witness)), flush=True)
        self.assertTrue(table.audit_complete)
        self.assertGreater(table.probe_count, 0)
        self.assertTrue(np.isfinite(table.pixels).all())
        for measured in (table.max_error, table.max_pointwise_error,
                         table.max_mapper_error, table.max_relative_interpolation_error,
                         table.max_absolute_interpolation_error, table.field_errors):
            self.assertTrue(np.isfinite(measured).all())
            self.assertTrue(np.all(np.asarray(measured) >= 0.))
        if policy['scalar_precision'] == 'required':
            self.assertTrue(field_passed(table, settings), (table.name, limits))

    def test_small_toe_scalar_failure_remains_a_complete_diagnostic(self):
        evaluator = lambda x: np.stack((1+x*x, 2+2*x*x, 3+3*x*x, np.zeros_like(x)), axis=-1)
        table = _generate_field('Web toes', evaluator, {'toes': (0, 1, 2)}, 'linear', 1.,
                                cells=256, relative_columns=(0, 1, 2))
        measured = _audit_field(table, evaluator)
        self.assertTrue(measured.audit_complete)
        self.assertGreater(measured.max_relative_interpolation_error, 1e-6)
        self.assertFalse(field_passed(measured, ColorSettings()))
        self.assertIn('relative', measured.audit_witness)

    def test_hdr_scalar_diagnostics_still_require_finite_complete_audits(self):
        evaluator = lambda x: np.stack((np.sin(1000*x), np.zeros_like(x),
                                         np.zeros_like(x), np.zeros_like(x)), axis=-1)
        table = _generate_field('Adaptance parameters', evaluator, {'log_gains': (0,)},
                                'linear', 1., cells=2048)
        measured = _audit_field(table, evaluator)
        self.assertFalse(field_passed(measured, ColorSettings()))
        self.check_field_audit(measured, ColorSettings())
        for invalid in (replace(measured, audit_complete=False),
                        replace(measured, pixels=np.full_like(measured.pixels, np.nan)),
                        replace(measured, max_error=np.inf),
                        replace(measured, name='Web parameters'),
                        replace(measured, name='Tone')):
            with self.subTest(role=invalid.name, complete=invalid.audit_complete), self.assertRaises(AssertionError):
                self.check_field_audit(invalid, ColorSettings())

    def test_small_toe_grids_are_role_scoped_and_sample_endpoints(self):
        self.assertEqual(supported_cells('Web toes')[:8], tuple(range(256, 2049, 256)))
        self.assertEqual(supported_cells('Web parameters'), FIELD_LATTICE)
        self.assertEqual(supported_cells('Adaptance parameters'), tuple(sorted((3072, *FIELD_LATTICE))))
        with self.assertRaisesRegex(ValueError, 'Unknown Color field role'):
            supported_cells('Adaptance interior parameters')
        evaluator = lambda x: np.stack((1+x, 2+2*x, 3+3*x, np.zeros_like(x)), axis=-1)
        for cells in supported_cells('Web toes')[:8]:
            table = _generate_field('Web toes', evaluator, {'toe': (0,)}, 'linear', 1., cells=cells)
            self.assertEqual(table.pixels.shape, (1, cells+1, 4))
            self.assertEqual(table.pixels.nbytes, (cells+1)*16)
            np.testing.assert_array_equal(table.evaluate((0., 1.))[..., 0, :],
                                          np.array(((1., 2., 3., 0.), (2., 4., 6., 0.)), np.float32))
            probes = np.array((0., .1234567, .5, .999999, 1.), np.float32)
            np.testing.assert_allclose(table.evaluate(probes)[..., 0, :3], evaluator(probes)[:, :3], atol=2e-6)
        with self.assertRaises(ValueError):
            _generate_field('Web parameters', evaluator, {'toe': (0,)}, 'linear', 1., cells=1024)
        for role in ('Web parameters', 'Web toes'):
            with self.subTest(role=role), self.assertRaises(ValueError):
                _generate_field(role, evaluator, {'value': (0,)}, 'linear', 1., cells=3072)
        compact = _generate_field('Adaptance parameters', evaluator, {'value': (0, 1, 2)},
                                  'response_compact', 0., cells=3072)
        self.assertEqual(compact.pixels.shape, (1, 3073, 4))
        self.assertEqual(compact.memory_bytes, 49168)
        np.testing.assert_allclose(compact.evaluate(probes)[..., 0, :3], evaluator(probes)[:, :3], atol=2e-6)

    def test_reuse_rejects_prior_color_with_old_layout_and_keeps_matching_layout(self):
        from color_tools.kernel.color_prepare import _prepare_color_parameters
        from color_tools.kernel import prepare_tone
        from color_tools.kernel.layouts import FIELD_CELLS
        settings = ColorSettings(
            adaptance=((2., -1.),)*4, web=WebSettings(log_chroma=((.1,)*6,)*4))
        tone = prepare_tone(full_fields=True)
        current = _prepare_color_parameters(settings, tone, full_fields=True)
        built = _prepare_tables(current)
        self.assertEqual(built.web_table.cells, FIELD_CELLS['Web parameters'])
        self.assertEqual(tuple(built.web_table.pixels.shape), (32, 8193, 4))
        self.assertEqual(built.web_table.pixels.nbytes, 4194816)
        self.assertEqual(built.adaptance_table.cells, 65536)
        self.assertEqual(built.adaptance_table.pixels.shape, (8, 8193, 4))
        self.assertEqual(built.adaptance_table.pixels.nbytes, 1048704)
        obsolete_cells = {'Web parameters': 32768,
                          'Web toes': 1280, 'Adaptance parameters': 16384}
        originals = {table.name: table for table in built.tables}
        def prior_builder(name, *args, **kwargs):
            if name not in obsolete_cells:
                return originals[name]
            return _generate_field(name, *args, cells=obsolete_cells[name], **kwargs)
        stale = _prepare_tables(current, builder=prior_builder)
        rebuilt = _prepare_tables(current, previous=stale)
        reused = _prepare_tables(current, previous=built)
        for expected, old, actual, same in zip(built.tables, stale.tables,
                                                rebuilt.tables, reused.tables):
            with self.subTest(role=expected.name):
                self.assertEqual(actual.cells, FIELD_CELLS[expected.name])
                self.assertEqual(actual.pixels.shape, expected.pixels.shape)
                np.testing.assert_array_equal(actual.pixels, expected.pixels)
                self.assertIs(same, expected)
                if expected.name in obsolete_cells:
                    self.assertEqual(old.cells, obsolete_cells[expected.name])
                    self.assertNotEqual(old.pixels.shape, expected.pixels.shape)
                    self.assertIsNot(actual, old)
                else:
                    self.assertIs(actual, old)

    def test_reset_owns_no_parameter_images(self):
        prepared = prepare().color
        self.assertFalse(prepared.active)
        self.assertEqual(prepared.tables, ())
        self.assertIsNone(prepared.geometry)
        np.testing.assert_array_equal(prepared.log_gains, 0.)

    def test_web_geometry_and_parameter_fields_match_reference(self):
        settings = ColorSettings(web=WebSettings(
            log_chroma=((.1, -.2, .3, -.1, .2, -.1),)*4,
            hue_degrees=((3, -4, 5, -6, 1, 2),)*4,
            log_scale=((.1, .2, -.1, -.2, .1, 0),)*4))
        for peak in (500., 1000., 2000., 4000.):
            tone = ToneSettings(peak_nits=peak)
            prepared, expected = prepare(tone=tone, color=settings).color, oracle(settings, tone)
            np.testing.assert_allclose(prepared.geometry.q, expected.web.geometry.q, rtol=2e-13, atol=2e-12)
            h = np.r_[0., prepared.anchors, np.linspace(0., 2*prepared.high, 1001)]
            actual = prepared.web_parameters(h)
            gaps = np.diff(np.concatenate((actual['target_angles'],
                actual['target_angles'][..., :1]+2*np.pi), axis=-1), axis=-1)
            self.assertTrue(np.all(gaps >= np.deg2rad(4.) - 1.e-8))
            np.testing.assert_allclose(actual['chroma_stops'],
                np.broadcast_to(np.asarray(settings.web.log_chroma)[0], actual['chroma_stops'].shape),
                rtol=0., atol=1.e-12)
            np.testing.assert_allclose(actual['scale_stops'],
                np.broadcast_to(np.asarray(settings.web.log_scale)[0], actual['scale_stops'].shape),
                rtol=0., atol=1.e-12)
            toes = prepared.web_toes(h)
            np.testing.assert_array_equal(toes[..., 0], toes[..., 1])
            np.testing.assert_array_equal(toes[..., 0], toes[..., 2])
            table = prepared.web_table
            self.assertEqual(table.semantic_rows, 29)
            self.assertEqual(table.pixels.shape[0], 32*table.segments)
            self.assertEqual((table.angular_row, table.radial_row), (5, 17))
            atlas = table.pixels[table.semantic_rows*table.segments]
            anchor_angles = prepared.web_parameters(prepared.anchors)['target_angles']
            anchor_stops = np.asarray(settings.web.log_scale)
            for ring in range(4):
                offset = ring*WEB_SCALE_RING_TEXELS
                np.testing.assert_allclose(
                    np.r_[atlas[offset, :3], atlas[offset+1, :3]],
                    anchor_angles[ring], rtol=0., atol=2e-6)
                cyclic = np.r_[anchor_angles[ring], anchor_angles[ring, 0]+2*np.pi]
                records = atlas[offset+2:offset+WEB_SCALE_RING_TEXELS]
                np.testing.assert_allclose(records[:, 0], cyclic[:-1], rtol=0., atol=2e-6)
                np.testing.assert_allclose(records[:, 1], np.diff(cyclic), rtol=0., atol=2e-6)
                np.testing.assert_allclose(records[:, 2], anchor_stops[ring], rtol=0., atol=2e-6)
                np.testing.assert_allclose(records[:, 3], np.roll(anchor_stops[ring], -1), rtol=0., atol=2e-6)
            self.check_field_audit(table, settings)
            self.assertLessEqual(table.max_absolute_interpolation_error, 3e-6)
            self.assertTrue(prepared.web_toe_table.audit_complete)
            self.assertTrue(np.isfinite(prepared.web_toe_table.max_relative_interpolation_error))
            self.assertLessEqual(legacy_toe(prepared).max_relative_interpolation_error, 1e-6)

    def test_packed_web_angular_sectors_preserve_monotonicity_and_continuity(self):
        settings = ColorSettings(web=WebSettings(
            hue_degrees=((7., -5., 5., -4., 4., -3.),
                         (-5., 7., -4., 5., -5., 4.),
                         (4., -4., 7., -5., 5., -4.),
                         (-7., 5., -5., 5., -4., 4.))))
        prepared = runtime_prepare(color=settings).color
        table = prepared.web_table
        heights = np.r_[prepared.anchors, (prepared.anchors[:-1]+prepared.anchors[1:])/2]
        pixels = table.evaluate(table.coordinate(heights))
        sector_rows = table.angular_row+2*np.arange(6)
        left_source, right_source, left_target, right_target = pixels[:, sector_rows].transpose(2, 0, 1)
        np.testing.assert_array_equal(left_source[:, 1:], right_source[:, :-1])
        np.testing.assert_array_equal(left_target[:, 1:], right_target[:, :-1])
        np.testing.assert_allclose(right_source[:, -1], left_source[:, 0]+2*np.pi, rtol=0., atol=2e-6)
        np.testing.assert_allclose(right_target[:, -1], left_target[:, 0]+2*np.pi, rtol=0., atol=2e-6)
        self.assertTrue(np.all(right_source > left_source))
        gaps = right_target-left_target
        coefficients = pixels[:, sector_rows+1, :3]
        left_tangent = gaps + coefficients[..., 0]
        right_tangent = gaps + coefficients[..., 2]/3. - coefficients[..., 0]
        # Interior derivative control of the quintic in Bernstein form.
        self.assertTrue(np.all(5*gaps-2*(left_tangent+right_tangent) > 0.))
        self.assertTrue(np.all(left_tangent > 0.))
        self.assertTrue(np.all(right_tangent > 0.))

    def test_adaptance_chart_targets_use_compact_infinite_tail(self):
        settings = ColorSettings(adaptance=((2, -3), (4, 1), (-2, 5), (4, -1)))
        prepared = prepare(color=settings).color
        np.testing.assert_array_equal(prepared.log_gains, 0.)
        h = np.r_[0., prepared.anchors, np.geomspace(1e-10, 1e25, 2049)]
        targets = prepared.adaptance_targets(h)
        table = prepared.adaptance_table
        self.check_field_audit(table, settings)
        x = table.coordinate(h, prepared.aw)
        actual = table.field('chart_targets', x)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual, targets, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(table.field('chart_targets', 1.), settings.adaptance[-1],
                                   rtol=0., atol=2e-5)

    def test_large_adaptance_targets_use_fixed_compact_field(self):
        settings = ColorSettings(adaptance=((-100., 0.), (0., 0.), (0., 0.), (4., -1.)))
        prepared = prepare(color=settings).color
        compact = prepared.adaptance_table
        self.assertFalse(hasattr(prepared, 'adaptance_interior_table'))
        self.assertEqual([table.name for table in prepared.tables], ['Adaptance parameters'])
        self.assertEqual(compact.mapping, 'response_compact')
        self.assertEqual(compact.cells, 65536)
        h = np.array((47.1189113567, 20.4547993876, 48.6231110572))
        expected = prepared.adaptance_targets(h)
        actual = compact.field('chart_targets', compact.coordinate(h, prepared.aw))
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        h = np.array((prepared.high, prepared.high*1000, 1e25))
        np.testing.assert_allclose(compact.field('chart_targets', compact.coordinate(h, prepared.aw)),
                                   np.broadcast_to(settings.adaptance[-1], (len(h), 2)),
                                   rtol=0., atol=2e-5)

    def test_extreme_web_and_valid_near_pole_adaptance_remain_preparable(self):
        rows = np.array([[(-1.)**(i+j) for j in range(6)] for i in range(4)])
        cases = (ColorSettings(web=WebSettings(log_chroma=16*rows, log_scale=8*rows)),
                 ColorSettings(adaptance=((-100., 0.), (0., 0.), (0., 0.), (0., 0.))))
        for settings in cases:
            prepared = prepare(color=settings).color
            if prepared.web_table is not None:
                table = prepared.web_table
                limits = scalar_limits(table, settings)
                self.assertEqual(len(table.absolute_columns), 24)
                self.assertLessEqual(table.max_absolute_interpolation_error,
                                     limits['absolute_interpolation'])
                # Opposite 16/8-stop controls cross zero at this tonal midpoint;
                # retain the direct log check under the same explicit policy
                # as the complete scalar audit for this extreme control case.
                h = np.float32((prepared.anchors[0]+prepared.anchors[1])/2)
                parameters = prepared.web_parameters(float(h))
                sampled = table.field('scale_stops', table.coordinate(h))
                self.assertLessEqual(np.max(abs(sampled-parameters['scale_stops'])),
                                     limits['absolute_interpolation'])
            for table in prepared.tables:
                self.assertTrue(np.isfinite(table.pixels).all())
                if table.name == 'Web toes':
                    self.assertTrue(table.audit_complete)
                    self.assertTrue(np.isfinite(table.max_relative_interpolation_error))
                    table = legacy_toe(prepared)
                self.check_field_audit(table, settings)
                self.assertTrue(np.isfinite(table.pixels).all())
                if table.segments > 1:
                    packed = table.pixels.reshape(-1, table.segments, table.segment_cells+1, 4)
                    np.testing.assert_array_equal(packed[:, :-1, -1], packed[:, 1:, 0])
                    boundaries = np.arange(1, table.segments)/table.segments
                    np.testing.assert_allclose(table.evaluate(boundaries-np.finfo(np.float32).eps),
                                               table.evaluate(boundaries+np.finfo(np.float32).eps),
                                               atol=2e-3, rtol=2e-5)

    def test_invalid_schema_calibration_and_crossed_handles(self):
        invalid = (ColorSettings(adaptance=((0.,),)*4),
                   ColorSettings(adaptance_half_saturation=.01),
                   ColorSettings(adaptance=((1e6, 0.),)*4),
                   ColorSettings(web=WebSettings(hue_degrees=((0., -180., 0., 0., 0., 0.),)*4)))
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                prepare(color=settings)


if __name__ == '__main__':
    unittest.main()
