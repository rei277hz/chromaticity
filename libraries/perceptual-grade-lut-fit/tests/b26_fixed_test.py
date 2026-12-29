"""Matched fixed-layout Warp diagnostics, separate from model selection."""
from unittest import TestCase
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import b25_model, b26_fixed as study


class FixedTests(TestCase):
    def setUp(self):
        self.base = b25_model.design()
        self.study = dict(inputs=[{"grade": g} for g in study.GRADES])
        self.items = []
        for grade in study.GRADES:
            for variant in study.VARIANTS:
                d = study.model.design_from(self.base, variant)
                self.items.append(dict(variant=variant, inputs={"grade": grade}, budget=[4, 200],
                                       design=d.fields(), row=self.row(d, grade, 1.5)))

    @staticmethod
    def row(d, grade, loss):
        z = d.origin.copy()
        z[study.model.PROTECT] = .3
        return dict(grade=grade, mode="xyz", inputs={"validation": grade}, start=0, unit=z.tolist(),
                    trials=[{}] * 4, normalizer=1., **{k: loss for k in study.SCORES})

    def collect(self):
        def frozen(_, grade):
            result = {}
            for key, d, loss in (("a02", study.b25_a02.DESIGN, 2.), ("b25", self.base, 1.)):
                row = self.row(d, grade, loss)
                theta = (study.b25_a02.settings(row["unit"], "xyz") if key == "a02" else
                         study.b25_replay.settings(d, "xyz", row["unit"]))
                result[key] = d, theta, row
            return result

        with patch.object(study.b25_effective, "frozen", frozen):
            return study.collect(self.study, self.items)

    def test_scores_and_physical_protection(self):
        result = self.collect()
        self.assertFalse(result["eligible"])
        self.assertNotIn("winner", result)
        self.assertIn("Diagnostic only", "\n".join(study.summary(result)))
        for grade in result["grades"].values():
            rows = grade["rows"]
            self.assertEqual(tuple(rows), ("a02", "b25", *study.VARIANTS))
            for variant in study.VARIANTS:
                row = rows[variant]
                self.assertEqual(row["protection_unit"], .3)
                self.assertAlmostEqual(row["protection"], study.model.design_from(self.base, variant).protect(.3))
                self.assertEqual(row["against_a02"], {key: -25. for key in study.SCORES})
            self.assertLess(rows["precision"]["protection"], rows["exposure"]["protection"])

    def test_reject_changed_placement(self):
        self.items[0]["design"]["regional_peak"] += 1.
        with self.assertRaisesRegex(ValueError, "placement"):
            self.collect()

    def test_reject_changed_validation_or_missing_variant(self):
        self.items[0]["row"]["inputs"] = {}
        with self.assertRaisesRegex(ValueError, "validation"):
            self.collect()
        self.items.pop()
        with self.assertRaisesRegex(ValueError, "all three"):
            self.collect()
