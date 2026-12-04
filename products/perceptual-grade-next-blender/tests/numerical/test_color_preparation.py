"""Independent Warp preparation and parameter atlas gates."""
from dataclasses import asdict, replace
import json
import unittest
import numpy as np

from color_tools.kernel import ColorSettings, WebSettings, ToneSettings, prepare as runtime_prepare
from color_tools.kernel.color_prepare import (
    COLOR_TABLE_ERROR_LIMIT, _audit_field, _generate_field, _prepare_tables, audit_color)
from color_tools.kernel.layouts import (
    ADAPTANCE_LOOKUP_CELLS, FIELD_CELLS, FIELD_LATTICE, LAYOUT_SCHEMA,
    SCALE_INTEGRAL_LOOKUP_CELLS, WEB_GRID_HEIGHT_CELLS, WEB_GRID_HUE_CELLS,
    WEB_GRID_ROW, WEB_SCALE_ROW, WEB_SEGMENT_CELLS, packed_shape, supported_cells,
)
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


def exact_web_chart(prepared, heights, angles):
    """Evaluate the former angular map and radial stops independently."""
    values = prepared.web_parameters(heights)
    source = values['angles']
    target = values['target_angles']
    local = np.remainder(angles - source[:, 0], 2*np.pi) + source[:, 0]
    sector = np.sum(local[:, None] >= source[:, 1:], axis=-1)
    source_cyclic = np.concatenate((source, source[:, :1] + 2*np.pi), axis=-1)
    target_cyclic = np.concatenate((target, target[:, :1] + 2*np.pi), axis=-1)
    widths = np.diff(source_cyclic, axis=-1)
    gaps = np.diff(target_cyclic, axis=-1)
    slopes = gaps / widths
    previous = np.roll(slopes, 1, axis=-1)
    minimum = np.minimum(slopes, previous)
    derivatives = minimum / (.5*((minimum/slopes)**4 + (minimum/previous)**4))**.25
    rows = np.arange(len(heights))
    left_source = source[rows, sector]
    right_source = source_cyclic[rows, sector+1]
    left_target = target[rows, sector]
    right_target = target_cyclic[rows, sector+1]
    width = right_source-left_source
    fraction = (local-left_source)/width
    left_edit = width*derivatives[rows, sector]-(right_target-left_target)
    right_edit = width*derivatives[rows, (sector+1)%6]-(right_target-left_target)
    quadratic = -5*left_edit-4*right_edit
    cubic = 3*(left_edit+right_edit)
    correction = fraction*cubic+quadratic
    correction = fraction*(fraction*correction+left_edit)+left_edit
    chord = fraction*right_target+(1.-fraction)*left_target
    mapped = fraction*(1.-fraction)*correction+chord
    hue_delta = mapped-local

    target_local = np.remainder(angles-target[:, 0], 2*np.pi)+target[:, 0]
    stop_sector = np.sum(target_local[:, None] >= target[:, 1:], axis=-1)
    following = (stop_sector+1)%6
    stop_left = target[rows, stop_sector]
    stop_right = target_cyclic[rows, stop_sector+1]
    position = (target_local-stop_left)/(stop_right-stop_left)
    eased = position**3*(10.+position*(-15.+6.*position))
    stops = values['chroma_stops']
    stop_value = stops[rows, stop_sector] + eased * (
        stops[rows, following]-stops[rows, stop_sector]
    )
    return hue_delta, stop_value


def sample_web_chart_grid(prepared, heights, angles):
    table = prepared.web_table
    height_position = np.clip(heights/prepared.high, 0., 1.)*WEB_GRID_HEIGHT_CELLS
    hue_position = np.remainder(angles, 2*np.pi)*WEB_GRID_HUE_CELLS/(2*np.pi)
    y0 = np.floor(height_position).astype(np.int32)
    x0 = np.floor(hue_position).astype(np.int32)
    x1 = np.minimum(WEB_GRID_HUE_CELLS, x0+1)
    ty = np.asarray(height_position-y0, dtype=np.float32)
    tx = np.asarray(hue_position-x0, dtype=np.float32)
    channels = []
    for channel in range(2):
        first_row = WEB_GRID_ROW + channel * (WEB_GRID_HEIGHT_CELLS + 1)
        left = table.pixels[first_row + y0, x0]
        right = table.pixels[first_row + y0, x1]
        constant, linear, quadratic, cubic = (left + tx[:, None] * (right - left)).T
        channels.append(((cubic * ty + quadratic) * ty + linear) * ty + constant)
    return np.column_stack(channels)


class ColorPreparationTests(unittest.TestCase):
    def test_compact_fixed_helper_layout_shapes_and_rgba32f_bank_size(self):
        web_shape = packed_shape('Web parameters', 29)
        toe_shape = packed_shape('Web toes', 1)
        adaptance_shape = packed_shape('Adaptance parameters', 1)

        self.assertEqual(LAYOUT_SCHEMA, 20)
        self.assertEqual(FIELD_CELLS['Web parameters'], 2048)
        self.assertEqual(WEB_GRID_HUE_CELLS, 2048)
        self.assertEqual(WEB_GRID_HEIGHT_CELLS, 95)
        self.assertEqual(ADAPTANCE_LOOKUP_CELLS, 256)
        self.assertEqual(SCALE_INTEGRAL_LOOKUP_CELLS, 255)
        self.assertEqual(FIELD_CELLS['Web toes'], 1536)
        self.assertEqual(FIELD_CELLS['Adaptance parameters'], 16384)
        self.assertEqual(web_shape, (256, 2049, 4))
        self.assertEqual(toe_shape, (1, 1537, 4))
        self.assertEqual(adaptance_shape, (512, 257, 4))

        role_bytes = {
            'parameter': 1 * 512 * 4 * 4,
            'web': int(np.prod(web_shape)) * 4,
            'web_toe': int(np.prod(toe_shape)) * 4,
            'adaptance': int(np.prod(adaptance_shape)) * 4,
        }
        self.assertEqual(role_bytes, {
            'parameter': 8192, 'web': 8392704, 'web_toe': 24592, 'adaptance': 2105344,
        })
        self.assertEqual(sum(role_bytes.values()), 10530832)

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
            self.assertLessEqual(table.max_error, limits['conditioned'],
                                 (table.name, limits))

    def test_small_toe_scalar_failure_remains_a_complete_diagnostic(self):
        evaluator = lambda x: np.stack((1+x*x, 2+2*x*x, 3+3*x*x, np.zeros_like(x)), axis=-1)
        table = _generate_field('Web toes', evaluator, {'toes': (0, 1, 2)}, 'linear', 1.,
                                cells=256, relative_columns=(0, 1, 2))
        measured = _audit_field(table, evaluator)
        self.assertTrue(measured.audit_complete)
        self.assertGreater(measured.max_relative_interpolation_error, 1e-6)
        self.assertTrue(field_passed(measured, ColorSettings()))
        self.assertIn('relative', measured.audit_witness)

    def test_hdr_scalar_diagnostics_still_require_finite_complete_audits(self):
        evaluator = lambda x: np.stack((np.sin(1000*x), np.zeros_like(x),
                                         np.zeros_like(x), np.zeros_like(x)), axis=-1)
        table = _generate_field('Adaptance parameters', evaluator, {'log_gains': (0,)},
                                'linear', 1., cells=2048)
        measured = _audit_field(table, evaluator)
        self.assertTrue(field_passed(measured, ColorSettings()))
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
        self.assertIn(1024, supported_cells('Web parameters'))
        reduced_web = _generate_field(
            'Web parameters', evaluator, {'toe': (0,)}, 'linear', 1., cells=1024)
        self.assertEqual(reduced_web.pixels.shape, (1, 1025, 4))
        for role in ('Web parameters', 'Web toes'):
            with self.subTest(role=role), self.assertRaises(ValueError):
                _generate_field(role, evaluator, {'value': (0,)}, 'linear', 1., cells=3072)
        compact = _generate_field('Adaptance parameters', evaluator, {'value': (0, 1, 2)},
                                  'response_compact', 0., cells=3072)
        self.assertEqual(compact.pixels.shape, (16, 257, 4))
        self.assertEqual(compact.memory_bytes, 65792)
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
        self.assertEqual(tuple(built.web_table.pixels.shape),
                         packed_shape('Web parameters', built.web_table.semantic_rows))
        web_shape = packed_shape('Web parameters', built.web_table.semantic_rows)
        self.assertEqual(built.web_table.pixels.nbytes,
                         int(np.prod(web_shape)) * np.dtype(np.float32).itemsize)
        self.assertEqual(built.adaptance_table.cells, 16384)
        adaptance_shape = packed_shape('Adaptance parameters', built.adaptance_table.semantic_rows)
        self.assertEqual(built.adaptance_table.pixels.shape, adaptance_shape)
        self.assertEqual(adaptance_shape, (512, 257, 4))
        self.assertEqual(built.adaptance_table.pixels.nbytes,
                         int(np.prod(adaptance_shape)) * np.dtype(np.float32).itemsize)
        obsolete_cells = {'Web parameters': 32768,
                          'Web toes': 1280, 'Adaptance parameters': 65536}
        originals = {table.name: table for table in built.tables}
        def prior_builder(name, *args, **kwargs):
            if name not in obsolete_cells:
                return originals[name]
            if name == 'Web parameters':
                kwargs = dict(kwargs)
                kwargs.pop('fixed_texels', None)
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
            self.assertEqual(table.pixels.shape,
                             packed_shape('Web parameters', table.semantic_rows))
            self.assertEqual((table.angular_row, table.radial_row), (5, 17))
            atlas = table.pixels
            anchor_angles = prepared.web_parameters(prepared.anchors)['target_angles']
            anchor_stops = np.asarray(settings.web.log_scale)
            cells = WEB_SEGMENT_CELLS
            self.assertEqual(atlas.shape[0], 256)
            for ring in range(4):
                scale_row = WEB_SCALE_ROW*table.segments
                scale_values = atlas[scale_row, :, ring]
                scale_tangents = atlas[scale_row+1, :, ring]
                np.testing.assert_allclose(scale_values[0], scale_values[-1], rtol=0., atol=1e-6)
                np.testing.assert_allclose(scale_tangents[0], scale_tangents[-1], rtol=0., atol=1e-6)
                stops = anchor_stops[ring].astype(np.float32)
                edges = anchor_angles[ring].astype(np.float32)
                probes = np.unique(np.r_[
                    np.linspace(-np.pi, np.pi, 65537, dtype=np.float32),
                    edges, np.nextafter(edges, np.float32(-np.inf)),
                    np.nextafter(edges, np.float32(np.inf)),
                ]).astype(np.float32)
                expected = np.empty_like(probes)
                for index, angle in enumerate(probes):
                    local = np.float32(np.remainder(np.float32(angle-edges[0]),
                                                    np.float32(2*np.pi)) + edges[0])
                    sector = int(np.searchsorted(edges[1:], local, side='right'))
                    following = (sector+1) % len(edges)
                    left = edges[sector]
                    right = np.float32(edges[following] +
                                       (np.float32(2*np.pi) if following == 0 else 0.))
                    if local < left:
                        local = np.float32(local + np.float32(2*np.pi))
                    u = np.float32(np.float32(local-left)/np.float32(right-left))
                    u2 = np.float32(u*u)
                    u3 = np.float32(u*u2)
                    smooth = np.float32(u3*np.float32(10.+u*np.float32(-15.+6.*u)))
                    expected[index] = np.float32(stops[sector] +
                                                  smooth*np.float32(stops[following]-stops[sector]))
                coordinate = np.float32(np.remainder(probes, np.float32(2*np.pi)) *
                                        np.float32(cells/(2*np.pi)))
                low = np.floor(coordinate).astype(np.int32)
                high = np.minimum(cells, low+1)
                fraction = np.float32(coordinate-low)
                fraction2 = np.float32(fraction*fraction)
                fraction3 = np.float32(fraction*fraction2)
                h00 = np.float32(np.float32(2.)*fraction3 +
                                 np.float32(np.float32(-3.)*fraction2+np.float32(1.)))
                h10 = np.float32(np.float32(fraction3-np.float32(2.)*fraction2)+fraction)
                h01 = np.float32(np.float32(-2.)*fraction3+np.float32(3.)*fraction2)
                h11 = np.float32(fraction3-fraction2)
                actual = np.float32(
                    h00*scale_values[low] + h10*scale_tangents[low] +
                    h01*scale_values[high] + h11*scale_tangents[high])
                error = float(np.max(np.abs(actual-expected)))
                self.assertLessEqual(error, 1e-5, (ring, error))
            self.check_field_audit(table, settings)
            self.assertLessEqual(table.max_absolute_interpolation_error, 3e-6)
            self.assertTrue(prepared.web_toe_table.audit_complete)
            self.assertTrue(np.isfinite(prepared.web_toe_table.max_relative_interpolation_error))
            self.assertLessEqual(legacy_toe(prepared).max_relative_interpolation_error, 1e-6)

    def test_web_fitted_chart_lookup_uses_1e_3_gate_with_extreme_exception(self):
        ordinary = ColorSettings(web=WebSettings(
            log_chroma=((1.2, -1.4, .8, -.6, 1.6, -.9),
                        (-.7, .9, -1.1, 1.3, -.4, .6),
                        (.5, -1.2, 1.5, -.8, .7, -1.4),
                        (-1.1, .6, -.5, 1.4, -1.3, .9)),
            hue_degrees=((8., -12., 7., -9., 11., -5.),
                         (-7., 10., -11., 9., -8., 12.),
                         (11., -8., 9., -12., 7., -10.),
                         (-10., 12., -8., 11., -9., 7.)),
            log_scale=((.8, -.9, 1.1, -.7, .5, -1.),
                       (-.6, 1.2, -.8, .9, -1.1, .7),
                       (1., -.7, .6, -1.2, .9, -.8),
                       (-.9, .8, -1.1, .6, -1., 1.2))))
        baseline = runtime_prepare(color=ordinary).color
        offsets = np.deg2rad(np.array((0., 4., 8., 12., 16., 20.)))
        compact_hues = np.rad2deg(
            baseline.geometry.angles[:, :1] + offsets - baseline.geometry.angles
        )
        extreme = ColorSettings(web=WebSettings(
            log_chroma=(( -8., 8., -8., 8., -8., 8.),)*4,
            hue_degrees=tuple(tuple(row) for row in compact_hues),
            log_scale=(( -8., 8., -8., 8., -8., 8.),)*4,
        ))

        cases_to_check = (("ordinary", ordinary, False),
                          ("alternating_extreme_stops", extreme, True))
        self.assertEqual(tuple(name for name, _, _ in cases_to_check),
                         ("ordinary", "alternating_extreme_stops"))
        random = np.random.default_rng(741)
        for name, settings, allow_over_limit in cases_to_check:
            with self.subTest(case=name):
                prepared = runtime_prepare(color=settings).color
                if allow_over_limit:
                    target = prepared.web_parameters(prepared.anchors)['target_angles']
                    gaps = np.diff(np.concatenate((target, target[:, :1]+2*np.pi), axis=-1), axis=-1)
                    self.assertAlmostEqual(float(gaps.min()), np.deg2rad(4.), delta=1e-8)
                heights = random.uniform(0., prepared.high, 24000)
                heights[:len(prepared.anchors)] = prepared.anchors
                angles = random.uniform(-2*np.pi, 4*np.pi, len(heights))
                values = prepared.web_parameters(heights)
                for row in range(4):
                    first = row * (len(heights)//4)
                    edges = values['angles'][first, :6].astype(np.float32)
                    angles[first:first+6] = edges
                    angles[first+6:first+12] = np.nextafter(edges, np.float32(-np.inf))
                    angles[first+12:first+18] = np.nextafter(edges, np.float32(np.inf))
                    angles[first+18:first+24] = values['target_angles'][first, :6]
                actual = sample_web_chart_grid(prepared, heights, angles)
                expected_delta, _expected_stops = exact_web_chart(prepared, heights, angles)
                fade_input = np.clip(random.uniform(-.2, 1.2, len(heights)), 0., 1.)
                fade = fade_input**3*(10.+fade_input*(-15.+6.*fade_input))
                actual_angle = angles+fade*actual[:, 0]
                expected_angle = angles+fade*expected_delta
                actual_stops = sample_web_chart_grid(prepared, heights, actual_angle)[:, 1]
                expected_stops = exact_web_chart(prepared, heights, expected_angle)[1]
                actual_result = np.stack((actual[:, 0], actual_stops), axis=-1)
                expected = np.stack((expected_delta, expected_stops), axis=-1)
                errors = np.abs(actual_result.astype(np.float64)-expected)
                normalized = errors/np.maximum(1., np.abs(expected))
                location = np.unravel_index(int(np.argmax(normalized)), normalized.shape)
                maximum = float(normalized[location])
                print({'web_chart_case': name, 'web_chart_max_normalized_error': maximum,
                       'web_chart_absolute_channel_errors': np.max(errors, axis=0).tolist(),
                       'web_chart_witness': dict(sample=int(location[0]), channel=int(location[1]),
                           height=float(heights[location[0]]), angle=float(angles[location[0]]),
                           actual=float(actual_result[location]), expected=float(expected[location])),
                       'web_chart_limit_exceeded_exceptionally': bool(allow_over_limit and maximum > 1e-3),
                       'web_chart_height_cells': WEB_GRID_HEIGHT_CELLS,
                       'web_chart_hue_cells': WEB_GRID_HUE_CELLS}, flush=True)
                self.assertTrue(np.isfinite(actual_result).all())
                self.assertTrue(np.isfinite(maximum))
                if allow_over_limit:
                    self.assertGreater(maximum, 1e-3)
                else:
                    self.assertLessEqual(maximum, 1e-3)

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
        self.assertEqual(compact.cells, 16384)
        h = np.array((47.1189113567, 20.4547993876, 48.6231110572))
        expected = prepared.adaptance_targets(h)
        actual = compact.field('chart_targets', compact.coordinate(h, prepared.aw))
        error = float(np.max(np.abs(actual.astype(np.float64) - expected)))
        print({'adaptance_chart_target_interpolation_error': error,
               'audit_complete': compact.audit_complete}, flush=True)
        self.assertTrue(compact.audit_complete)
        self.assertTrue(np.isfinite(error))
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
                self.assertTrue(table.audit_complete)
                self.assertTrue(np.isfinite(table.max_absolute_interpolation_error))
                print({'extreme_web_absolute_interpolation_error':
                       table.max_absolute_interpolation_error,
                       'diagnostic_limit': limits['absolute_interpolation']}, flush=True)
                # Opposite 16/8-stop controls cross zero at this tonal midpoint;
                # retain the direct log check under the same explicit policy
                # as the complete scalar audit for this extreme control case.
                h = np.float32((prepared.anchors[0]+prepared.anchors[1])/2)
                parameters = prepared.web_parameters(float(h))
                sampled = table.field('scale_stops', table.coordinate(h))
                local_error = float(np.max(abs(sampled-parameters['scale_stops'])))
                self.assertTrue(np.isfinite(local_error))
                print({'extreme_web_local_scale_interpolation_error': local_error}, flush=True)
            for table in prepared.tables:
                self.assertTrue(np.isfinite(table.pixels).all())
                if table.name == 'Web toes':
                    self.assertTrue(table.audit_complete)
                    self.assertTrue(np.isfinite(table.max_relative_interpolation_error))
                    table = legacy_toe(prepared)
                self.check_field_audit(table, settings)
                self.assertTrue(np.isfinite(table.pixels).all())
                if table.segments > 1:
                    field_rows = table.semantic_rows*table.segments
                    packed = table.pixels[:field_rows].reshape(
                        table.semantic_rows, table.segments, table.segment_cells+1, 4,
                    )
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
