"""Reference/DCTL conformance and order tests for chart-space Stage 3B."""
import unittest

import numpy as np

from color_tools.perceptual_grade_reference.chart_warp import ChartWarp, Stage3BSettings
from color_tools.perceptual_grade_reference.grading import Color, ColorSettings, Tone, ToneSettings
from color_tools.perceptual_grade_reference.responses import State
from tests.support import cone_reference as cone
from tests.support import oracle


def settings_from_controls(values):
    return Stage3BSettings(
        chroma_stops=tuple(tuple(values[f'webchroma{row}{handle}'] for handle in range(6))
                           for row in range(4)),
        hue_rotation=tuple(values[f'webhueRotation{row}'] for row in range(4)),
        hue_gap_ratios=tuple(tuple(values[f'webhueGap{row}{gap}'] / 10. for gap in range(5))
                             for row in range(4)),
        scale_stops=tuple(tuple(values[f'webscale{row}{handle}'] for handle in range(6))
                          for row in range(4)),
        adaptance=tuple(tuple(values[f'tone{row}Adaptance{axis}'] for axis in 'AB')
                        for row in 'SMWH'),
        half_saturation=values.get('adaptanceHalfSaturation', .25),
    )


CONTROLS = {
    **{f'webchroma{row}{handle}': .12 * (handle - 2) - .04 * row
       for row in range(4) for handle in range(6)},
    **{f'webhueRotation{row}': 3 - 2 * row for row in range(4)},
    **{f'webhueGap{row}{gap}': 10 + (row + gap) % 4
       for row in range(4) for gap in range(5)},
    **{f'webscale{row}{handle}': .25 * (row - 1) + .05 * handle
       for row in range(4) for handle in range(6)},
    **{f'tone{row}Adaptance{axis}': value
       for index, row in enumerate('SMWH')
       for axis, value in (('A', index + 1.), ('B', -2.))},
    'adaptanceHalfSaturation': .35,
}


class ChartWarpTests(unittest.TestCase):
    def setUp(self):
        self.tone = Tone(ToneSettings())
        self.warp = ChartWarp(settings_from_controls(CONTROLS), self.tone)
        self.wire = cone.pack(
            [-38., -4., 16., 31., 54., 81., 128.],
            [11., -6., 24., -18., 34., 4., -51.],
            [-7., 13., -9., 21., 8., -27., 19.],
        )

    def test_forward_and_inverse_match_dctl(self):
        settings = dict(CONTROLS, peakNits=1)
        source = cone.enter(self.wire)
        state = State(source.q, source.ja * abs(source.ja))
        actual = self.warp.forward_state(state)
        expected_wire = oracle.run('warp', self.wire, settings)
        expected = cone.enter(expected_wire)
        np.testing.assert_allclose(actual.q, expected.q, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(actual.energy, expected.ja * abs(expected.ja), rtol=1e-5, atol=1e-4)

        restored = self.warp.inverse_state(actual)
        np.testing.assert_allclose(restored.q, state.q, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(restored.energy, state.energy, rtol=1e-5, atol=1e-4)

    def test_optional_color_path_runs_chart_warp_after_3a(self):
        settings = ColorSettings(stage3b=settings_from_controls(CONTROLS))
        color = Color(settings, self.tone, hk_guard=True)
        source = cone.enter(self.wire)
        state = State(source.q, source.ja * abs(source.ja))
        expected = self.warp.forward_state(state)
        actual = color.apply_state(state)
        np.testing.assert_allclose(actual.q, expected.q, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(actual.energy, expected.energy, rtol=1e-13, atol=1e-13)

    def test_opposing_scale_rows_remain_ordered_and_invertible(self):
        values = dict(CONTROLS)
        for row in range(4):
            for handle in range(6):
                values[f'webchroma{row}{handle}'] = 0.
                values[f'webscale{row}{handle}'] = (2., -2., 0., 0.)[row]
                values[f'webhueRotation{row}'] = 0
                values[f'webhueGap{row}{handle % 5}'] = 10
                values[f'tone{("SMWH")[row]}AdaptanceA'] = 0.
                values[f'tone{("SMWH")[row]}AdaptanceB'] = 0.
        warp = ChartWarp(settings_from_controls(values), self.tone)
        radii = np.linspace(.1, 180., 1001)
        ratio = .6795
        chart = np.column_stack((radii / np.hypot(1., ratio),
                                 ratio * radii / np.hypot(1., ratio),
                                 np.zeros_like(radii)))
        output = warp.apply_chart(chart)
        output_radius = np.hypot(output[:, 0], np.hypot(output[:, 1], output[:, 2]))
        self.assertTrue(np.all(np.diff(output_radius) > 0.))
        restored = warp.apply_chart(output, inverse=True)
        np.testing.assert_allclose(restored, chart, rtol=2e-10, atol=2e-10)

    def test_settings_reject_nonpositive_gap_and_invalid_slopes(self):
        with self.assertRaises(ValueError):
            Stage3BSettings(hue_gap_ratios=((0.01,) * 5,) * 4)
        with self.assertRaises(ValueError):
            Stage3BSettings(scale_stops=((9.,) * 6,) * 4)


if __name__ == '__main__':
    unittest.main()
