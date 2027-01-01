"""Parity with current lut-fit PG 0.1.4, including all supported RGB bases."""
from importlib.resources import files
import json
import unittest

import numpy as np

from color_tools.kernel import pg014_spec, output_rgb, prepare, Settings, OutputSettings
from color_tools.kernel.settings import from_pg014, SPACES


class GradeParityTests(unittest.TestCase):
    def test_flat_slider_contract(self):
        grade, output = from_pg014(pg014_spec.DEFAULTS)
        self.assertEqual(len(pg014_spec.GRADE_NAMES), 60)
        self.assertEqual(len(pg014_spec.OUTPUT_NAMES), 3)
        self.assertEqual(grade, Settings(space='ACEScg'))
        self.assertEqual(output, OutputSettings())
        with self.assertRaises(ValueError):
            from_pg014({'exposure': 1.})
        for value in (42., True, '1', None, np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                from_pg014(pg014_spec.DEFAULTS | {'cr_balance': value})

    def test_compression_slider_contract(self):
        sliders = [(c["name"], c["min"], c["default"], c["max"], c["step"])
                   for c in pg014_spec.controls() if c["stage"] == "Output"]
        self.assertEqual(sliders, [("protection", 0., .85, .99, .001),
                                   ("compression_reach", 0., 1., 1., .001),
                                   ("compression_density", -.6, 0., 1., .001)])
        values = pg014_spec.DEFAULTS | {"protection": .99, "compression_reach": .125}
        for enabled in (False, True):
            for clip in (False, True):
                grade, output = from_pg014(values, compression_enabled=enabled, clip_negative=clip)
                self.assertEqual(grade.pg014_controls(output), values)
                self.assertEqual(output.clip_negative, clip)
                self.assertEqual(output.compression_enabled, enabled)
                self.assertEqual(output.compression_coefficient > 0., enabled)
        for key in ("compression_knee", "compression_strength"):
            with self.assertRaises(ValueError):
                from_pg014(values | {key: .5})
        for switch in ("compression_enabled", "clip_negative"):
            with self.assertRaises(ValueError):
                from_pg014(values, **{switch: 1})

    def test_density_slider_contract(self):
        name = 'compression_density'
        slider = next(c for c in pg014_spec.controls() if c['name'] == name)
        self.assertEqual((slider['min'], slider['default'], slider['max'], slider['step']),
                         (-.6, 0., 1., .001))
        for value in (-.6, -.599, 0., .001, 1.):
            with self.subTest(value=value):
                grade, output = from_pg014(pg014_spec.DEFAULTS | {name: value})
                self.assertEqual(output, OutputSettings(compression_density=value))
                self.assertEqual(grade.pg014_controls(output)[name], value)
        for value in (float(np.float32(-.6)), -.601, 1.001, np.nan, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                from_pg014(pg014_spec.DEFAULTS | {name: value})

    def test_live_pg014_fixtures(self):
        report = json.loads((files('tests.perceptual_grade_blender') / 'pg014-fixtures.json').read_text())
        self.assertEqual(report['model'], 'PG 0.1.4')
        spaces = {'rec709': 'Linear Rec.709', 'rec2020': 'Linear Rec.2020', 'ap1': 'ACEScg'}
        self.assertTrue({'reset', 'mixed', 'inverse', 'linear', 'hue_seams', 'tone', 'black',
                         'toning', 'saturation', 'regional_saturation', 'exposure',
                         *(f'output_{gamut}' for gamut in spaces)} <= {c['name'] for c in report['cases']})
        for case in report['cases']:
            gamut = case['gamut']
            for space in ((spaces[gamut],) if gamut else SPACES):
                with self.subTest(name=case['name'], space=space):
                    settings, output = from_pg014(case['controls'], space=space, compression_enabled=gamut is not None)
                    self.assertEqual(settings.pg014_controls(output), case['controls'])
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
