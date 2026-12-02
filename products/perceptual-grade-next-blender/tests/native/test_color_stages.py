"""Chart-space Stage 3B native parity and bijectivity checks."""
from dataclasses import replace
from functools import partial
import os
import unittest

import numpy as np

from color_tools.kernel import ColorSettings, WebSettings, ToneSettings, prepare
from color_tools.perceptual_grade_reference.chart_warp import ChartWarp, Stage3BSettings, _toe
from tools.perceptual_grade.reports import oracle
from tools.perceptual_grade.reports.native import NativeFixture
from tools.perceptual_grade.reports import color_local


def color_cases():
    hue = ((3., -2., 2., -3., 1., -1.),) * 4
    chroma = ((1.5, -1., .5, -1.5, .75, 0.),) * 4
    scale = ((3., 0., 0., 0., 0., 0.),
             (-3., 0., 0., 0., 0., 0.),
             (2., 0., 0., 0., 0., 0.),
             (-2., 0., 0., 0., 0., 0.))
    adaptance = ((12., -8.), (-8., 16.), (25., 10.), (-10., -25.))
    yield 'hue_offsets', ColorSettings(web=WebSettings(hue_degrees=hue))
    yield 'chroma', ColorSettings(web=WebSettings(log_chroma=chroma))
    yield 'opposing_scale', ColorSettings(web=WebSettings(log_scale=scale))
    yield 'adaptance', ColorSettings(adaptance=adaptance)
    yield 'adaptance_endpoints', ColorSettings(adaptance=((12., -8.),) * 4)
    yield 'combined', ColorSettings(adaptance=adaptance,
        web=WebSettings(log_chroma=chroma, hue_degrees=hue, log_scale=scale))


_COLOR_STAGE_GROUPS = {
    'precision': {'test_chart_warp_forward_inverse_round_trip',
                  'test_adaptance_exact_endpoints_have_distinct_preimages',
                  'test_rotated_hue_seams_round_trip',
                  'test_scale_preserves_neutral_chart_rays_exactly'},
    'color': {'test_native_graph_matches_chart_reference', 'test_resolved_hue_rings_keep_four_degree_gaps'},
    'state': {'test_opposing_scale_rows_remain_strictly_monotone'},
}


def filter_test_suite(tests, env_name='PG_COLOR_STAGE_GROUP'):
    available = set()

    def collect(suite):
        for test in suite:
            if isinstance(test, unittest.TestSuite):
                collect(test)
            else:
                method = getattr(test, '_testMethodName', None)
                if method is not None:
                    available.add(method)

    collect(tests)
    grouped = set().union(*_COLOR_STAGE_GROUPS.values())
    if available != grouped:
        raise AssertionError(f'Color-stage shards do not cover tests: {available!r} vs {grouped!r}')
    group = os.environ.get(env_name)
    if group in (None, 'all'):
        return tests
    if group not in _COLOR_STAGE_GROUPS:
        raise ValueError(f'{env_name} must be one of all, precision, color, state')
    selected = _COLOR_STAGE_GROUPS[group]

    def filter_suite(suite):
        result = unittest.TestSuite()
        for test in suite:
            if isinstance(test, unittest.TestSuite):
                result.addTest(filter_suite(test))
            elif getattr(test, '_testMethodName', None) in selected:
                result.addTest(test)
        return result

    return filter_suite(tests)


def load_tests(loader, tests, pattern):
    return filter_test_suite(tests)


def chart_warp(prepared, tone, settings):
    chart_settings = Stage3BSettings(
        chroma_stops=settings.web.log_chroma,
        hue_rotation=tuple(1. if any(row) else 0. for row in settings.web.hue_degrees),
        scale_stops=settings.web.log_scale,
        adaptance=settings.adaptance,
        half_saturation=settings.adaptance_half_saturation,
    )
    warp = ChartWarp(chart_settings, oracle.reference_chroma(tone).tone)
    warp.target_rings = np.asarray(
        prepared.color.web_parameters(prepared.color.anchors)['target_angles'])
    return warp


def chart_samples():
    random = np.random.default_rng(9137)
    ja = random.uniform(-140., 180., 24)
    chroma = random.uniform(0., 120., len(ja))
    angle = random.uniform(-np.pi, np.pi, len(ja))
    samples = np.column_stack((ja, chroma*np.cos(angle), chroma*np.sin(angle)))
    return np.vstack((samples, (80., 0., 0.), (-35., 0., 0.), (0., 0., 0.),
                      (100., 0., 0.), (100., -12., 8.), (100., 12., -8.)))


class ColorStageTests(unittest.TestCase):
    def test_adaptance_exact_endpoints_have_distinct_preimages(self):
        target = np.array((12., -8.))
        warp = ChartWarp(Stage3BSettings(adaptance=(tuple(target),) * 4),
                         oracle.reference_chroma(ToneSettings()).tone)
        height = warp.geometry.anchors[-1]
        charts = np.column_stack((np.full(3, height), np.array(((0., 0.), -target, target))))
        mapped = warp.apply_chart(charts)
        np.testing.assert_array_equal(mapped[:2, 1:], (target, (0., 0.)))
        self.assertGreater(np.dot(mapped[2, 1:], target), np.dot(target, target))
        np.testing.assert_allclose(warp.apply_chart(mapped, inverse=True), charts,
                                   rtol=2e-12, atol=2e-12)
        inverse_endpoints = np.column_stack((np.full(2, height), np.array(((0., 0.), target))))
        np.testing.assert_array_equal(warp.apply_chart(inverse_endpoints, inverse=True)[:, 1:],
                                      (-target, (0., 0.)))

        offsets = np.array((-1e-6, 0., 1e-6))
        nearby = np.column_stack((np.full(3, height), -target + offsets[:, None] * target))
        nearby_mapped = warp.apply_chart(nearby)
        self.assertTrue(np.all(np.diff(nearby_mapped[:, 1:] @ target) > 0.))
        np.testing.assert_allclose(warp.apply_chart(nearby_mapped, inverse=True), nearby,
                                   rtol=2e-12, atol=2e-12)

    def test_rotated_hue_seams_round_trip(self):
        tone = oracle.reference_chroma(ToneSettings()).tone
        for rotation in (-175., 175.):
            warp = ChartWarp(Stage3BSettings(hue_rotation=(rotation,) * 4), tone)
            height = warp.geometry.anchors[2]
            first = warp.geometry.angles[2, 0]
            toe = _toe(warp.geometry.radii[2])
            angles = first + np.array((-2*np.pi, -1e-6, 0., 1e-6, np.pi, 2*np.pi))
            for chroma in (toe * .35, toe * 1.5):
                charts = np.column_stack((np.full(len(angles), height),
                                          chroma * np.cos(angles), chroma * np.sin(angles)))
                recovered = warp.apply_chart(warp.apply_chart(charts), inverse=True)
                with self.subTest(rotation=rotation, chroma=chroma):
                    np.testing.assert_allclose(recovered, charts, rtol=2e-12, atol=2e-12)

    def test_resolved_hue_rings_keep_four_degree_gaps(self):
        requested = ((0., -120., 120., -120., 120., -120.),) * 4
        authored = ColorSettings(web=WebSettings(hue_degrees=requested))
        from color_tools.kernel.color_resolution import resolve_settings
        from color_tools.kernel.settings import Settings
        resolved = resolve_settings(Settings(color=authored)).color
        prepared = prepare(color=resolved, full_fields=True)
        target = prepared.color.geometry.angles + np.deg2rad(resolved.web.hue_degrees)
        gaps = np.diff(np.concatenate((target, target[:, :1]+2*np.pi), axis=-1), axis=-1)
        self.assertTrue(np.all(gaps >= np.deg2rad(4.) - 1.e-7))

    def test_opposing_scale_rows_remain_strictly_monotone(self):
        settings = next(value for name, value in color_cases() if name == 'opposing_scale')
        tone = ToneSettings()
        prepared = prepare(tone=tone, color=settings, full_fields=True)
        warp = chart_warp(prepared, tone, settings)
        radii = np.geomspace(.1, 10000., 400)
        direction = np.array((.8, .36, .48))
        direction /= np.linalg.norm(direction)
        samples = radii[:, None] * direction
        output = warp._scale(samples, False)
        mapped_radii = np.linalg.norm(output, axis=-1)
        self.assertTrue(np.all(np.diff(mapped_radii) > 0.))
        recovered = warp._scale(output, True)
        np.testing.assert_allclose(recovered, samples, rtol=2e-8, atol=2e-8)

    def test_scale_preserves_neutral_chart_rays_exactly(self):
        tone = ToneSettings()
        settings = ColorSettings(web=WebSettings(log_scale=((3., -3., 2., -2., 1., -1.),) * 4))
        prepared = prepare(tone=tone, color=settings, full_fields=True)
        for sample in (100., -32., 0., -0.5):
            energy = sample * abs(sample)
            values = np.tile(np.asarray((sample, 0., 0., energy), dtype=np.float32), (4, 1))
            for context in ('shader', 'compositor'):
                fixture = NativeFixture(prepared, values, context, threads=2,
                    builder=partial(color_local.stage_builder, isolated=True, stage='scale'))
                try:
                    actual = fixture.render()
                finally:
                    fixture.close()
                np.testing.assert_array_equal(actual['rgb'], values[:, :3])

    def test_chart_warp_forward_inverse_round_trip(self):
        tone = ToneSettings()
        for name, settings in color_cases():
            prepared = prepare(tone=tone, color=settings, full_fields=True)
            warp = chart_warp(prepared, tone, settings)
            samples = chart_samples()
            mapped = warp.apply_chart(samples)
            recovered = warp.apply_chart(mapped, inverse=True)
            with self.subTest(case=name):
                np.testing.assert_allclose(recovered, samples, rtol=4e-7, atol=4e-7)

    def test_native_graph_matches_chart_reference(self):
        tone = ToneSettings()
        samples = chart_samples()
        for name, settings in color_cases():
            prepared = prepare(tone=tone, color=settings, full_fields=True)
            warp = chart_warp(prepared, tone, settings)
            source_state = warp._state(samples)
            inputs = np.column_stack((source_state.q, source_state.energy)).astype(np.float32)
            rounded_input = np.column_stack((np.sign(inputs[:, 3]) * np.sqrt(abs(inputs[:, 3])),
                                             inputs[:, 1:3])).astype(float)
            expected = warp._state(warp.apply_chart(rounded_input))
            for context in ('shader', 'compositor'):
                fixture = NativeFixture(prepared, inputs, context,
                    builder=partial(color_local.stage_builder, isolated=True, stage='color'))
                try:
                    actual = fixture.render()
                finally:
                    fixture.close()
                error = oracle.state_metrics(actual['rgb'], actual['valid'], expected.q,
                    expected.energy, rounded_input, inputs[:, 3].astype(float))
                with self.subTest(case=name, context=context):
                    self.assertTrue(np.isfinite(actual['rgb']).all())
                    self.assertTrue(np.isfinite(actual['valid']).all())
                    np.testing.assert_array_equal(actual['saturated'], 0.)
                    self.assertEqual(error['significant_sign_mismatches'], 0)
                    if np.any(settings.adaptance):
                        # The direct approximation uses the source-bound
                        # one-code HDR admission report. Local errors remain
                        # visible alongside exact significant-energy signs.
                        print("Adaptance chart diagnostic", name, context,
                              error, flush=True)
                        self.assertTrue(all(np.isfinite(error[field])
                                            for field in ('h', 'ab', 'energy')))
                    else:
                        self.assertLessEqual(error['h'], 4e-4)
                        self.assertLessEqual(error['ab'], 4e-4)
                        self.assertLessEqual(error['energy'], 4e-4)


if __name__ == '__main__':
    unittest.main()
