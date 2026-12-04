"""Regression checks for final RGB tolerance and output safety gates."""
import unittest

import numpy as np

from tools.perceptual_grade.reports.evaluate import assess
from tools.perceptual_grade.reports.oracle import (
    final_output_metrics, grade_output_metrics, projected_face_channels,
)


class FinalOutputMetricsTests(unittest.TestCase):
    def test_dark_channels_use_absolute_floor_componentwise(self):
        expected = np.array(((.001, -.001, 0.),), dtype=np.float64)
        actual = np.array(((.00109, -.00109, .00009),), dtype=np.float64)
        result = final_output_metrics(actual, expected)
        self.assertTrue(result['passed'], result)
        self.assertAlmostEqual(result['max_tolerance_ratio'], .9)

        actual[0, 1] = -.0011001
        result = final_output_metrics(actual, expected)
        self.assertFalse(result['passed'], result)
        self.assertEqual(result['violating_components'], 1)
        self.assertEqual(result['worst_channel'], 1)

    def test_bright_channels_use_five_percent_relative_tolerance(self):
        expected = np.array(((2., -4., .5),), dtype=np.float64)
        actual = np.array(((2.09, -4.19, .52),), dtype=np.float64)
        result = final_output_metrics(actual, expected)
        self.assertTrue(result['passed'], result)

        actual[0, 2] = .5251
        result = final_output_metrics(actual, expected)
        self.assertFalse(result['passed'], result)
        self.assertEqual(result['violating_components'], 1)
        self.assertEqual(result['worst_channel'], 2)

    def test_cube_faces_use_absolute_error_in_native_ap1(self):
        native = np.array(((0., 1024., .001),))
        projected = np.array((True,))
        face_channels = projected_face_channels(native, projected)
        np.testing.assert_array_equal(face_channels, ((True, True, False),))
        np.testing.assert_array_equal(projected_face_channels(native, ~projected), False)
        for adapter in (np.eye(3), np.array(((1.2, -.2, 0.), (0., 1., 0.), (0., .1, .9)))):
            reference = dict(rgb=native @ adapter.T, native_rgb=native, to_scene=adapter,
                             face_channels=face_channels)
            for delta, passed in ((.0009, True), (.0011, False)):
                actual = (native + (delta, -delta, 0.)) @ adapter.T
                result = grade_output_metrics(actual, reference)
                self.assertEqual(result['cube_face_channels'], 2)
                self.assertEqual(result['passed'], passed, result)
        actual = native + (0., 0., .0002)
        result = grade_output_metrics(actual, dict(rgb=native,native_rgb=native,
            to_scene=np.eye(3),face_channels=face_channels))
        self.assertFalse(result['passed'], result)
        self.assertEqual(result['cube_face_violations'], 0)

    def test_face_tolerance_does_not_relax_nonface_scene_channels(self):
        native = np.array(((0., 1024., .001),))
        faces = np.array(((True, True, False),))
        actual = native + (.0009, -.0009, .0002)
        result = grade_output_metrics(actual, dict(
            rgb=native, native_rgb=native, to_scene=np.eye(3), face_channels=faces))
        self.assertFalse(result['passed'], result)
        self.assertEqual(result['cube_face_violations'], 0)
        self.assertEqual(result['violating_components'], 1)

    def test_mask_excludes_unconditioned_samples_from_final_gate(self):
        expected = np.array(((1., 1., 1.), (2., 2., 2.)))
        actual = np.array(((1., 1., 1.), (3., 2., 2.)))
        result = final_output_metrics(actual, expected, np.array((True, False)))
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['samples'], 1)

    def test_nonfinite_final_values_fail(self):
        expected = np.ones((1, 3))
        actual = np.array(((np.nan, 1., 1.),))
        result = final_output_metrics(actual, expected)
        self.assertFalse(result['passed'], result)
        self.assertEqual(result['nonfinite_components'], 1)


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
            'rgb': np.full((2, 3), 1.10, dtype=np.float32),
            'valid': np.ones(2, dtype=np.float32),
            'alpha': self.values[:, 3].copy(),
            'margin': np.ones(2, dtype=np.float32),
        }

    def test_componentwise_rgb_gate_rejects_beyond_relative_tolerance(self):
        required = assess(self.actual, self.expected, self.values)
        self.assertFalse(required['passed'])
        self.assertFalse(required['final_rgb_passed'])
        self.assertTrue(required['safety_passed'])
        self.assertGreater(required['final_rgb']['max_tolerance_ratio'], 1.)
        self.assertGreater(required['ordinary']['max_normalized'], 1e-4)

    def test_assessment_rejects_each_safety_failure(self):
        invalid_rgb = dict(self.actual, rgb=np.array(((1., 1., 1.), (1., np.nan, 1.))))
        invalid_alpha = dict(self.actual, alpha=np.array((1., np.nan), dtype=np.float32))
        invalid_margin = dict(self.actual, margin=np.array((1., np.inf), dtype=np.float32))
        invalid_flag = dict(self.actual, valid=np.array((1., np.nan), dtype=np.float32))
        invalid_validity = dict(self.actual, valid=np.array((0., 1.), dtype=np.float32))
        invalid_validity['rgb'] = np.zeros((2, 3), dtype=np.float32)
        invalid_validity['rgb'][1] = 1.10

        for name, actual in (
                ('alpha mismatch', dict(self.actual, alpha=np.array((1., 1.01)))),
                ('nonfinite RGB', invalid_rgb),
                ('nonfinite alpha', invalid_alpha),
                ('nonfinite margin', invalid_margin),
                ('nonfinite validity', invalid_flag),
                ('validity mismatch', invalid_validity)):
            with self.subTest(name=name):
                result = assess(actual, self.expected, self.values)
                self.assertFalse(result['safety_passed'])
                self.assertFalse(result['passed'])

    def test_assessment_rejects_nonblack_invalid_output(self):
        expected = dict(self.expected, valid=np.array((False, True)),
                        well_conditioned=np.array((False, True)))
        actual = dict(self.actual, valid=np.array((0., 1.), dtype=np.float32))

        result = assess(actual, expected, self.values)
        self.assertEqual(result['validity_mismatches'], [])
        self.assertGreater(result['invalid_max_absolute'], 0.)
        self.assertFalse(result['safety_passed'])
        self.assertFalse(result['passed'])

if __name__ == '__main__':
    unittest.main()
