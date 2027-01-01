"""Check that only Toning Shadows moves in the blind PG 0.1.3 review."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ok_jmh, pg012_chart as chart, pg012_spec as spec, pg013_reference, pg013_toning as study,
)


class ToningTest(unittest.TestCase):
    def test_placements(self):
        base = pg013_reference.design()
        for d, ev in zip(study.designs(), (-7.5, -8.5, -9.5), strict=True):
            self.assertEqual(d.variant, "pg013")
            p = list(base.positions)
            p[3] = spec.neutral(203. * 2.**ev)
            self.assertEqual(d.positions, tuple(p))
        self.assertEqual(study.BASELINE, "-8.5")

    def test_split_matches_single_edits(self):
        edits = list(study.edits())
        self.assertEqual(len(edits), 24)
        for i in range(8):
            for level in range(2):
                shadow, low, split = [edits[i+j]["settings"][level] for j in (0, 8, 16)]
                self.assertEqual(split, {key: shadow[key] - low[key] for key in split})
                opposite = edits[(i ^ 1) + 16]["settings"][level]
                self.assertEqual(opposite, {key: -v for key, v in split.items()})
                self.assertEqual(set(split), {f"toning_{name}_{axis}"
                                              for name in ("shadows", "low_midtones") for axis in "ab"})
                if level:
                    for key, value in split.items():
                        self.assertAlmostEqual(value, 3. * edits[i+16]["settings"][0][key])

    def test_edits_and_full_grade(self):
        rgb = np.r_[np.random.default_rng(23).uniform(-.005, .02, (30, 3)),
                    np.repeat([[0.], [1.], [-.002]], 3, axis=1)]
        for slot, edit in enumerate(study.edits()):
            self.assertEqual(edit["slot"], slot)
            for level, settings in enumerate(edit["settings"], 1):
                theta = study.parameters(slot, level)
                results = np.asarray(study.isolated(rgb, theta))
                for d, result in zip(study.designs(), results, strict=True):
                    np.testing.assert_array_equal(theta, chart.parameters(d, settings))
                    expected = chart.evaluate_ap1(d, rgb, settings)
                    np.testing.assert_allclose(result, expected, atol=1.e-10, rtol=1.e-9)

    def test_signed_shadow_support(self):
        low = study.designs()[0].positions[4]
        for d in study.designs():
            shadow = d.positions[3]
            j = np.array([0., shadow/2, shadow, (shadow+low)/2, low, 45., 100.])
            q = np.column_stack([np.r_[j, -j], np.zeros((2*len(j), 2))])
            for slot in (0, 8, 16):
                theta = study.parameters(slot, 2)
                moved = np.asarray(chart.prepare_stage(d, theta)("N", q))
                np.testing.assert_array_equal(moved[:, 0], q[:, 0])
                np.testing.assert_allclose(moved[:len(j), 1:], moved[len(j):, 1:], atol=1.e-12)
                np.testing.assert_allclose(moved[[0, 6], 1:], 0., atol=1.e-12)
                np.testing.assert_allclose(moved[1, 1:], moved[2, 1:] / 2, atol=1.e-12)
                np.testing.assert_allclose(moved[3, 1:], (moved[2, 1:] + moved[4, 1:]) / 2, atol=1.e-12)
                self.assertGreater(np.linalg.norm(moved[2, 1:] - moved[4, 1:]), 1.)
        pixels = ok_jmh.leave(q)
        for slot in (0, 8, 16):
            cases = np.asarray(study.isolated(pixels, study.parameters(slot, 1)))
            mask = (np.abs(q[:, 0]) >= low) | (q[:, 0] == 0)
            np.testing.assert_allclose(np.diff(cases[:, mask], axis=0), 0., atol=1.e-11)
            self.assertTrue(np.all(np.max(abs(np.diff(cases, axis=0)), axis=(1, 2)) > 1.e-6))
