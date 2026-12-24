"""Parity with current lut-fit A02_1000, including all supported RGB bases."""
from importlib.resources import files
import json
import unittest

import numpy as np

from color_tools.kernel import a02_spec, output_rgb, prepare, Settings, OutputSettings
from color_tools.kernel.settings import from_a02, SPACES


class GradeParityTests(unittest.TestCase):
    def test_flat_slider_contract(self):
        grade, output = from_a02(a02_spec.DEFAULTS, limit_to_gamut=True)
        self.assertEqual(grade, Settings(space='ACEScg'))
        self.assertEqual(output, OutputSettings())
        with self.assertRaises(ValueError):
            from_a02({'exposure': 1.})
        for value in (42., True, '1', None, np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                from_a02(a02_spec.DEFAULTS | {'cr_balance': value})

    def test_live_a02_fixtures(self):
        report = json.loads((files('tests.perceptual_grade_blender') / 'a02-fixtures.json').read_text())
        self.assertEqual(report['model'], 'A02-1000')
        spaces = {'rec709': 'Linear Rec.709', 'rec2020': 'Linear Rec.2020', 'ap1': 'ACEScg'}
        self.assertTrue({'reset', 'mixed', 'inverse', 'linear', 'hue_seams', 'tone', 'black',
                         'toning', 'saturation', 'compression', 'exposure',
                         *(f'output_{gamut}' for gamut in spaces)} <= {c['name'] for c in report['cases']})
        for case in report['cases']:
            gamut = case['gamut']
            for space in ((spaces[gamut],) if gamut else SPACES):
                with self.subTest(name=case['name'], space=space):
                    settings, output = from_a02(case['controls'], space=space,
                                                limit_to_gamut=gamut is not None)
                    self.assertEqual(settings.a02_controls(output), case['controls'])
                    grade = prepare(settings)
                    rgb = np.asarray(case['xyz']) @ grade.linear.xyz_to_rgb.T
                    alpha = np.linspace(0., 1., len(rgb))
                    rgba = np.column_stack((rgb, alpha))
                    result = grade.inverse_rgb(rgba) if case['inverse'] else grade.forward_rgb(rgba)
                    mapped = output_rgb(result, output)
                    np.testing.assert_array_equal(mapped[:, 3], alpha)
                    actual = mapped[:, :3] @ grade.linear.rgb_to_xyz.T
                    expected = np.asarray(case['expected_xyz'])
                    error = np.max(np.abs(actual - expected), axis=-1)
                    limit = np.maximum(report['xyz_absolute_floor'],
                                       report['xyz_relative_limit'] * np.max(np.abs(expected), axis=-1))
                    np.testing.assert_array_less(error, limit)
