"""Regression checks for independent-reference versus output-safety gates."""
import unittest

import numpy as np

from tools.perceptual_grade.reports.evaluate import assess


class AssessmentGateTests(unittest.TestCase):
    def setUp(self):
        self.expected = {
            'rgb': np.ones((2, 3), dtype=np.float32),
            'valid': np.ones(2, dtype=bool),
            'well_conditioned': np.ones(2, dtype=bool),
            'margin': np.ones(2, dtype=np.float32),
        }
        self.values = np.ones((2, 4), dtype=np.float32)
        self.actual = {
            'rgb': np.full((2, 3), 1.01, dtype=np.float32),
            'valid': np.ones(2, dtype=np.float32),
            'alpha': self.values[:, 3].copy(),
            'margin': np.ones(2, dtype=np.float32),
        }

    def test_raw_rgb_can_be_diagnostic_without_weakening_safety(self):
        required = assess(self.actual, self.expected, self.values)
        self.assertFalse(required['passed'])
        self.assertFalse(required['raw_rgb_passed'])
        self.assertTrue(required['safety_passed'])

        diagnostic = assess(self.actual, self.expected, self.values,
                            raw_rgb_gate='diagnostic')
        self.assertTrue(diagnostic['passed'])
        self.assertEqual(diagnostic['raw_rgb_gate'], 'diagnostic')
        self.assertFalse(diagnostic['raw_rgb_passed'])
        self.assertTrue(diagnostic['safety_passed'])
        self.assertGreater(diagnostic['ordinary']['max_normalized'], 1e-4)

    def test_diagnostic_mode_still_rejects_each_safety_failure(self):
        invalid_rgb = dict(self.actual, rgb=np.array(((1., 1., 1.), (1., np.nan, 1.))))
        invalid_alpha = dict(self.actual, alpha=np.array((1., np.nan), dtype=np.float32))
        invalid_margin = dict(self.actual, margin=np.array((1., np.inf), dtype=np.float32))
        invalid_flag = dict(self.actual, valid=np.array((1., np.nan), dtype=np.float32))
        invalid_validity = dict(self.actual, valid=np.array((0., 1.), dtype=np.float32))
        invalid_validity['rgb'] = np.zeros((2, 3), dtype=np.float32)
        invalid_validity['rgb'][1] = 1.01

        for name, actual in (
                ('alpha mismatch', dict(self.actual, alpha=np.array((1., 1.01)))),
                ('nonfinite RGB', invalid_rgb),
                ('nonfinite alpha', invalid_alpha),
                ('nonfinite margin', invalid_margin),
                ('nonfinite validity', invalid_flag),
                ('validity mismatch', invalid_validity)):
            with self.subTest(name=name):
                result = assess(actual, self.expected, self.values,
                                raw_rgb_gate='diagnostic')
                self.assertFalse(result['safety_passed'])
                self.assertFalse(result['passed'])

    def test_diagnostic_mode_rejects_nonblack_invalid_output(self):
        expected = dict(self.expected, valid=np.array((False, True)),
                        well_conditioned=np.array((False, True)))
        actual = dict(self.actual, valid=np.array((0., 1.), dtype=np.float32))

        result = assess(actual, expected, self.values, raw_rgb_gate='diagnostic')
        self.assertEqual(result['validity_mismatches'], [])
        self.assertGreater(result['invalid_max_absolute'], 0.)
        self.assertFalse(result['safety_passed'])
        self.assertFalse(result['passed'])

    def test_raw_rgb_gate_policy_rejects_unknown_values(self):
        with self.assertRaisesRegex(ValueError, 'raw_rgb_gate'):
            assess(self.actual, self.expected, self.values, raw_rgb_gate='optional')


if __name__ == '__main__':
    unittest.main()
