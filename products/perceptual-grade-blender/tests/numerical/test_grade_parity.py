"""Parity with current lut-fit PG 0.1.3, including all supported RGB bases."""
from importlib.resources import files
import json
import unittest

import numpy as np

from color_tools.kernel import pg013_spec, output_rgb, prepare, Settings, OutputSettings
from color_tools.kernel.settings import from_pg013, SPACES


class GradeParityTests(unittest.TestCase):
    def test_flat_slider_contract(self):
        grade, output = from_pg013(pg013_spec.DEFAULTS)
        self.assertEqual(len(pg013_spec.GRADE_NAMES), 60)
        self.assertEqual(len(pg013_spec.OUTPUT_NAMES), 3)
        self.assertEqual(grade, Settings(space='ACEScg'))
        self.assertEqual(output, OutputSettings())
        with self.assertRaises(ValueError):
            from_pg013({'exposure': 1.})
        for value in (42., True, '1', None, np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                from_pg013(pg013_spec.DEFAULTS | {'cr_balance': value})

    def test_density_slider_contract(self):
        name = 'compression_density'
        slider = next(c for c in pg013_spec.controls() if c['name'] == name)
        self.assertEqual((slider['min'], slider['default'], slider['max'], slider['step']),
                         (-.6, 0., 1., .001))
        for value in (-.6, -.599, 0., .001, 1.):
            with self.subTest(value=value):
                grade, output = from_pg013(pg013_spec.DEFAULTS | {name: value})
                self.assertEqual(output, OutputSettings(compression_density=value))
                self.assertEqual(grade.pg013_controls(output)[name], value)
        for value in (float(np.float32(-.6)), -.601, 1.001, np.nan, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                from_pg013(pg013_spec.DEFAULTS | {name: value})

    def test_live_pg013_fixtures(self):
        report = json.loads((files('tests.perceptual_grade_blender') / 'pg013-fixtures.json').read_text())
        self.assertEqual(report['model'], 'PG 0.1.3')
        spaces = {'rec709': 'Linear Rec.709', 'rec2020': 'Linear Rec.2020', 'ap1': 'ACEScg'}
        self.assertTrue({'reset', 'mixed', 'inverse', 'linear', 'hue_seams', 'tone', 'black',
                         'toning', 'saturation', 'regional_saturation', 'exposure',
                         *(f'output_{gamut}' for gamut in spaces)} <= {c['name'] for c in report['cases']})
        for case in report['cases']:
            gamut = case['gamut']
            for space in ((spaces[gamut],) if gamut else SPACES):
                with self.subTest(name=case['name'], space=space):
                    settings, output = from_pg013(case['controls'], space=space)
                    self.assertEqual(settings.pg013_controls(output), case['controls'])
                    grade = prepare(settings)
                    rgb = np.asarray(case['xyz']) @ grade.linear.xyz_to_rgb.T
                    alpha = np.linspace(0., 1., len(rgb))
                    rgba = np.column_stack((rgb, alpha))
                    result = grade.inverse_rgb(rgba) if case['inverse'] else grade.forward_rgb(rgba)
                    mapped = output_rgb(result, output, space=space) if gamut else result
                    np.testing.assert_array_equal(mapped[:, 3], alpha)
                    actual = mapped[:, :3] @ grade.linear.rgb_to_xyz.T
                    expected = np.asarray(case['expected_xyz'])
                    error = np.max(np.abs(actual - expected), axis=-1)
                    limit = np.maximum(report['xyz_absolute_floor'],
                                       report['xyz_relative_limit'] * np.max(np.abs(expected), axis=-1))
                    np.testing.assert_array_less(error, limit)
