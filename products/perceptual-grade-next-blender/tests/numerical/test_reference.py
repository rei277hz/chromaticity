"""Check the Blender Linear matrix and Tone table against the independent reference."""

from dataclasses import asdict, replace
import unittest

import numpy as np

from color_tools.kernel import LinearSettings, ToneSettings
from color_tools.kernel.prepare import prepare_linear, prepare_tone
from color_tools.kernel.tables import audit_tone
from color_tools.perceptual_grade_reference import model
from color_tools.perceptual_grade_reference.dctl_stages import ToneStage, ToneStageSettings


class ReferenceTests(unittest.TestCase):
    def test_linear_controls_individually_and_combined(self):
        default = LinearSettings()
        controls = [default]
        for field, values in {
            'exposure': (-6., 6.),
            'source_xy': ((0., 0.), (.9, .9), (.3, .35)),
            'balance': ((-2., 0.), (0., 2.)),
            'spread': ((-100., 0.), (0., 150.)),
            'heading': ((-180., 0.), (0., 180.)),
        }.items():
            controls.extend(replace(default, **{field: value}) for value in values)
        controls.extend((
            LinearSettings(exposure=1., source_xy=(.28, .36), balance=(-.5, .25),
                           spread=(40., -20.), heading=(-45., 35.)),
            LinearSettings(matrix=((1., .2, 0.), (0., 0., 0.), (0., 0., 1.))),
        ))
        white = model.xyz_from_xy(model.WHITES['D65'])
        for settings in controls:
            with self.subTest(settings=settings):
                expected = model.linear_matrix(model.LinearSettings(**asdict(settings)), white)
                np.testing.assert_allclose(prepare_linear(settings).xyz_matrix, expected,
                                           rtol=3e-12, atol=3e-12)

    def test_scalar_tone_and_quantized_table_across_fit_range(self):
        cases = [
            ToneSettings(),
            ToneSettings(input_nits=(.21, 42., 250., 1300.), black_compression_nits=.2, fit=2),
            *(ToneSettings(input_nits=(8., 40., 235., 1150.), peak_nits=4000,
                           black_compression_nits=10., fit=fit) for fit in range(-2, 3)),
        ]
        for settings in cases:
            with self.subTest(settings=settings):
                curve = prepare_tone(settings)
                reference = ToneStage(ToneStageSettings(**asdict(settings)))
                h = np.r_[0., np.geomspace(1e-8, 1e7, 15000), 100*reference.source,
                          np.nextafter(100*reference.source, np.inf)]
                expected = reference.remap(h)
                np.testing.assert_allclose(curve.remap(h), expected, rtol=2e-9, atol=2e-10)
                error = np.abs(curve.remap_table(h) - expected) / np.maximum(1., np.abs(expected))
                self.assertLessEqual(np.max(error), 1e-4)
                if curve.active:
                    self.assertEqual(curve.table.cells, 256)
                    self.assertLessEqual(audit_tone(curve).table.max_error, 1e-5)
