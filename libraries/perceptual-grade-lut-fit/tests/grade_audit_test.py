"""Known mappings for the direct cube and local target diagnostics."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import control_audit as audit
from color_tools.perceptual_grade_lut_fit import xyz


class GradeAuditTest(unittest.TestCase):
    def test_tetrahedral_orientation_and_flattening(self):
        points = np.random.default_rng(2).random((128, 3))
        table = np.moveaxis(np.indices((4, 4, 4), dtype=float), 0, -1) / 3.
        for scale in (1., -1., 0.):
            colors = table.copy()
            colors[..., 2] *= scale
            volume = audit.tetrahedra(colors)
            np.testing.assert_allclose(volume, scale, atol=1e-12)
            np.testing.assert_allclose(audit.local_volume(volume, points), scale, atol=1e-12)

    def test_local_tetrahedra_match_interpolant_differences(self):
        rng = np.random.default_rng(15)
        table = rng.random((4, 4, 4, 3))
        points = np.array([(.5, .35, .21), (.23, .3, .14), (.6, .55, .18)])
        step = 1e-5
        center = audit.table_interpolation_tetrahedral(points, table)
        derivative = np.stack([(audit.table_interpolation_tetrahedral(points + d, table) - center) / step
                               for d in step * np.eye(3)], axis=-2)
        np.testing.assert_allclose(audit.local_volume(audit.tetrahedra(table), points),
                                   np.linalg.det(derivative), rtol=1e-8)

    def test_hue_against_tinted_neutral_and_volume_are_separate_tests(self):
        rng = np.random.default_rng(99)
        rows = np.array([[25., 10., 0.], [50., 0., 8.]])
        around = rows[:, None, :] + rng.normal(size=(2, 32, 3))
        tint = np.array([0., -15., -15.])
        for scales, hue, volume in [
            ([1., 1., 1.], False, False),
            ([1., 1., -1.], True, True),
            ([-1., 1., 1.], False, True),
            ([-1., 1., -1.], True, False),
        ]:
            result = audit.local_diagnostics(rows, rows * scales + tint, tint[None, 1:], around,
                                             around * scales + tint, np.ones(2))
            np.testing.assert_array_equal(result["hue_resolved"], [True, True])
            np.testing.assert_array_equal(result["hue_reversed"], [hue, hue])
            np.testing.assert_array_equal(result["orientation_reversed"], [volume, volume])

    def test_degenerate_neighborhood_and_distant_neighbors_are_unresolved(self):
        rows = np.array([[25., 10., 0.], [50., 0., 8.]])
        around = rows[:, None, :] + np.random.default_rng(1).normal(size=(2, 32, 3))
        around[0, :, 0] = 25.
        result = audit.local_diagnostics(rows, rows, np.zeros((2, 2)), around, around, np.array([1., 20.]))
        for values in result.values():
            self.assertFalse(values.any())

    def test_screening_uses_only_the_same_split_and_detects_repeated_values(self):
        source = np.random.default_rng(59).uniform(.01, .9, (256, 3)) @ audit.RGB_XYZ.T
        source[:32] = np.geomspace(.001, 1., 32)[:, None] * xyz.WHITE
        is_ramp = np.arange(len(source)) < 32
        chart = xyz.Chart(source, is_ramp.astype(np.uint8), np.arange(256) % 2 == 1,
                          ("test", "neutral_ramp"), 16, "test")
        inputs = xyz.reference_ucs(source)
        grade = source.copy()
        grade[40:60] = grade[0]
        before = audit.split_exclusions(chart, inputs, grade, False, is_ramp)
        self.assertTrue(before[40:60].all())
        self.assertFalse(before.all())
        grade[chart.holdout] = grade[0]
        after = audit.split_exclusions(chart, inputs, grade, False, is_ramp)
        self.assertTrue(after[chart.holdout].all())
        np.testing.assert_array_equal(before[~chart.holdout], after[~chart.holdout])

    def test_audit_sensitivity_uses_both_loss_and_retained_photo_mass(self):
        flags = {"reversal": np.array([True, False, False]),
                 "suspect": np.array([True, True, False]),
                 "interior_resolved": np.array([False, False, True])}
        mask = np.ones(3, dtype=bool)
        residuals = np.array([[10., 0., 0.], [1., 1., 1.], [1., 0., 0.]])
        result = audit.sensitivity(flags, np.array([.1, .1, .8]), mask, residuals, {"all": mask})
        self.assertAlmostEqual(result["all"]["loss"], 11.1)
        self.assertAlmostEqual(result["without_reversals"]["loss"], 1.1 / .9)
        self.assertAlmostEqual(result["without_suspect"]["mass"], .8)
        self.assertAlmostEqual(result["resolved_interior"]["loss"], 1.)


if __name__ == "__main__":
    unittest.main()
