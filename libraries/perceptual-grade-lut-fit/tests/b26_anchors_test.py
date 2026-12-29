"""Verify that fixed-peak comparisons change only the requested landmarks."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_anchors as study, b26_frozen, control_landmarks


class LayoutTests(TestCase):
    def setUp(self):
        frozen = b26_frozen.design()
        # Use the placement solver's scalar conversion before it is exported.
        knots = list(frozen.locations)
        for i, ev in ((3, -4.25), (7, .5), (8, 2.5)):
            knots[i] = float(control_landmarks.neutral(203. * 2.**ev))
        self.base = replace(frozen, locations=tuple(knots))
        row = dict(inputs=[], design=self.base.fields(), budget=[4, 500])
        self.reference = dict(selected=study.SOURCE, view=study.engine.VIEW, inputs=[], models={study.SOURCE: row})

    def test_matched_grid(self):
        layouts = study.layouts(self.reference)
        rows = layouts["next"]
        self.assertEqual(len(rows), 24)
        self.assertEqual(study.design(rows[layouts["base"]]), self.base)
        self.assertEqual(len(set(map(study.design, rows))), 24)
        for i, row in enumerate(rows):
            d = study.design(row)
            self.assertEqual(row["index"], i)
            self.assertEqual(row["dual"], i >= 18)
            self.assertEqual(row["low_ev"], (-4.5, -4.25, -4.)[i % 3])
            self.assertAlmostEqual(row["toning_nits"], 1000. if i // 3 in (5, 7) else 203. * 2.**2.5)
            self.assertAlmostEqual(row["tone_nits"], 1000. if i >= 12 else 203. * 2.**((i // 3 + 1) / 2.))
            expected = list(self.base.locations)
            expected[3] = control_landmarks.neutral(203. * 2.**row["low_ev"])
            expected[7] = control_landmarks.neutral(203. * 2.**.5 if i >= 18 else row["tone_nits"])
            expected[8] = control_landmarks.neutral(row["toning_nits"])
            original = study.engine.dual_design(self.base) if i >= 18 else self.base
            self.assertEqual(d, replace(original, locations=tuple(expected)))

    def test_screen_uses_first_two_confirmation_starts(self):
        for d in (self.base, study.engine.dual_design(self.base)):
            for mode in ("xyz", "aces"):
                short = study.starts(d, mode, study.SCREEN)
                long = study.starts(d, mode, study.BUDGET)
                self.assertEqual((len(short), len(long)), (2, 4))
                for a, b in zip(short, long[:2], strict=True):
                    self.assertEqual(a[:2], b[:2])
                    np.testing.assert_array_equal(a[2], b[2])

    def test_reject_changed_reference_or_illegal_layout(self):
        for changes in (dict(selected="older"), dict(view="other"), dict(inputs=["other"])):
            with self.assertRaises(ValueError):
                study.layouts(dict(self.reference, **changes))
        row = study.layouts(self.reference)["next"][1]
        with self.assertRaises(ValueError):
            study.design(dict(row, legal=False))
        self.reference["models"][study.SOURCE]["budget"] = [2, 100]
        with self.assertRaises(ValueError):
            study.layouts(self.reference)
