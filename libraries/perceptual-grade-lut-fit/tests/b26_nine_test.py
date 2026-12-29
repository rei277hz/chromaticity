"""Verify paired, equal-grade reporting for the shared B26 Precision placement."""
from unittest import TestCase
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import b26_nine as study


class NineTests(TestCase):
    def setUp(self):
        design = dict(law="precision")
        train = []
        entry = dict(design=design, inputs=train, seed=1)
        placement = dict(variant="precision", next=[entry], blocked=None, inputs=train)
        audit = dict(grade_endpoints=0, grade_blocked=0, grade_near=2, roundtrip_failures=0,
                     failures=[], regional=dict(peak_curvature=11.))
        self.opened = dict(placement=placement, budget=study.BUDGET, design=design, audit=audit,
                           grades={}, inputs=[])
        self.display = dict(skipped=False, baseline=study.BASELINE, budget=study.BUDGET, design=design, grades=[],
                            audit=dict(audit, output_endpoints=4, grade_near=5))
        self.base = dict(name=study.BASELINE, inputs=self.opened["inputs"], grades={})
        for i, name in enumerate([*study.GRADES, *(f"display{i}" for i in range(7))]):
            mode = "xyz" if i < 2 else "aces"
            info = dict(grade=name, mode=mode, objective="photo", photo_count=100, recipe="profile",
                        weights_sha256="w", corpus_sha256="p", chart_sha256="train")
            train.insert(0, info)
            test = dict(info, chart_sha256="test")
            base = dict.fromkeys(study.COLUMNS, 2. if i < 2 else 8.)
            scores = dict(base, holdout=1. if i < 2 else 10., uniform_validation=1.)
            row = dict(grade=name, mode=mode, normalizer=1.)
            if mode == "xyz":
                self.opened["inputs"].append(info)
                self.opened["grades"][name] = dict(row, inputs=test, **scores)
                self.base["grades"][name] = dict(row, inputs=test, **base)
            else:
                delta = {k: 100. * (scores[k] / base[k] - 1.) for k in study.COLUMNS}
                self.display["grades"].append(dict(row, inputs=info, validation_inputs=test,
                                                   a02=base, delta=delta, **scores))

    def compare(self):
        return study.compare(self.opened, self.display, [self.base])

    def test_equal_grade_weight_and_strict_wins(self):
        report = self.compare()
        groups = report["groups"]
        self.assertEqual(groups["xyz"]["mean"]["holdout"], -50.)
        self.assertEqual(groups["aces"]["mean"]["holdout"], 25.)
        self.assertAlmostEqual(groups["all"]["mean"]["holdout"], 75. / 9.)
        wins = groups["all"]["wins"]
        self.assertEqual((wins["holdout"], wins["validation"], wins["uniform_validation"]), (2, 0, 9))
        summary = "\n".join(study.summary(report))
        self.assertIn("**0 of 9**", summary)
        self.assertIn("| All nine | +8.33% | 2/9 | +0.00% | 0/9 |", summary)
        self.assertIn("| ACES | 0 | 0 | 0 | 5 | 4 |", summary)

    def test_reject_mismatched_replays(self):
        row = self.display["grades"][0]
        for item, changes in [(self.display, dict(design={})), (self.opened, dict(budget=[1, 200])),
                              (row, dict(validation_inputs=row["inputs"])),
                              (row, dict(inputs=dict(row["inputs"], weights_sha256="other"))),
                              (row, dict(holdout=100.)), (self.display, dict(grades=[row] * 7))]:
            with self.subTest(field=list(changes)), patch.dict(item, changes), self.assertRaises(ValueError):
                self.compare()

    def test_no_accuracy_claim_after_blocked_placement(self):
        self.opened["placement"].update(next=[], blocked={"curvature": "No feasible start"})
        with self.assertRaises(ValueError):
            self.compare()
        self.opened["skipped"] = self.display["skipped"] = True
        report = self.compare()
        self.assertNotIn("groups", report)
        self.assertIn("No feasible start", "\n".join(study.summary(report)))
