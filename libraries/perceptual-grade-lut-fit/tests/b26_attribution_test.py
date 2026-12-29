"""B26 factorial allocation, diagnostic reversions and provenance guards."""
from itertools import permutations
from statistics import fmean
from unittest import TestCase

from color_tools.perceptual_grade_lut_fit import b26_attribution as report


class AttributionTests(TestCase):
    def test_exact_interactions_and_endpoints(self):
        # Base 105, main effect +3, pair +8 and a third-order term −9.
        scores = [105. + 3. * (i & 1) + 8. * (i & 3 == 3) - 9. * (i & 14 == 14) for i in range(16)]
        result = report.factorial(scores + [90., 100., 110., 120.], 100., 113.)
        expected = [5., 7., 1., -3., -3., 6.]
        for value, reference in zip(result["contributions"].values(), expected, strict=True):
            self.assertAlmostEqual(value, reference)
        self.assertAlmostEqual(result["native_gap"], sum(expected))
        self.assertAlmostEqual(result["reversions"]["Tone"], -17.)
        self.assertAlmostEqual(result["dividends"]["Landmarks × Regional × Remove shoulder"], -9.)
        self.assertAlmostEqual(result["conditional"]["Landmarks"]["13"], -1.)
        self.assertAlmostEqual(result["pairwise"]["Landmarks × Regional"]["8"], -9.)

    def test_all_orders_agree_with_mobius_allocation(self):
        values = [float((i**3 + 5 * i + 19) % 29) for i in range(20)]
        result = report.factorial(values, 11., 13.)
        marginals = {k: [] for k in report.FACTORS}
        for order in permutations(report.FACTORS):
            cell = 0
            for bit in order:
                marginals[bit].append(values[cell | bit] - values[cell])
                cell |= bit
        for bit, name in report.FACTORS.items():
            self.assertAlmostEqual(result["contributions"][name], 100. * fmean(marginals[bit]) / 11.)
        other = report.factorial(values[:16] + [900.] * 4, 11., 13.)
        self.assertEqual(other["contributions"], result["contributions"])

    def test_each_reversion_changes_only_its_group(self):
        a, b = {"locations": [1] * 11}, {"locations": [0] * 11}
        self.assertEqual(report._design(a, b, 0)["locations"], [1] * 9 + [0, 1])
        for i, ids in enumerate(report.REVERT.values(), 16):
            locations = report._design(a, b, i)["locations"]
            self.assertEqual({j for j, v in enumerate(locations) if v}, {5, *ids})

    def test_reject_incomplete_or_invalid_scores(self):
        for scores in ([1.] * 19, [1.] * 19 + [float("nan")], [1.] * 19 + [-1.]):
            with self.assertRaises(ValueError):
                report.factorial(scores, 1., 1.)

    def test_training_winner_requires_the_penalty_and_matched_starts(self):
        starts = [dict(initial_unit=[i, 0.], best_unit=[i, 1.], start=i, penalty_cost=1. if i == 0 else 0.,
                       objective=o, loss=o - int(i == 0), iterations=200) for i, o in enumerate((2., 1.5, 3., 4.))]
        fit = dict(starts=starts, penalty_weight=.008, normalizer=3., reset_loss=10., unit=[1, 1.], start=1, loss=1.5)
        reference = dict(trials=starts, normalizer=3.)
        scores = dict(fit=1.5, holdout=20., validation=3.)
        self.assertEqual(report._trial(fit, reference, scores)["start"], 1)
        with self.assertRaisesRegex(ValueError, "training winner"):
            report._trial(dict(fit, start=0, unit=[0, 1.]), reference, scores)
        with self.assertRaisesRegex(ValueError, "travel penalty"):
            report._trial(dict(fit, normalizer=2.), reference, scores)

    def test_collection_requires_identical_replays_and_bridge_designs(self):
        a, b = {"locations": [1.] * 11}, {"locations": [0.] * 11}
        inputs = [dict(grade=g, mode="xyz", objective="photo", photo_count=100, chart_sha256="training")
                  for g in report.GRADES]
        support = dict(budget=report.BUDGET, grades=[])
        groups = dict(baseline=report.BASELINE, steps=200, grades={})
        models = {k: dict(inputs=inputs, budget=report.BUDGET, design=d, grades=[], variant="original", code="A02-1000")
                  for k, d in ((report.BASELINE, a), (report.ORIGINAL, b))}
        study = dict(baseline=report.BASELINE, budget=report.BUDGET, inputs=inputs, models=models)
        starts = [dict(start=i, iterations=10, best_unit=[.5], initial_unit=[.1 * i],
                       objective=2. + i, loss=2. + i, penalty_cost=0.) for i in range(4)]
        fit = dict(starts=starts, penalty_weight=.008, normalizer=3., reset_loss=10., unit=[.5], start=0, loss=2.)
        scores = dict(fit=2., holdout=3., validation=5.)
        bridge = {}
        for info in inputs:
            name = info["grade"]
            validation = dict(info, chart_sha256="validation")
            provenance = dict(grade=name, inputs=info, validation_inputs=validation)
            row = dict(grade=name, inputs=validation, unit=[.5], trials=starts, start=0, normalizer=3., **scores)
            for item in models.values():
                item["grades"].append(row)
            groups["grades"][name] = dict(**provenance, rows=dict(a02=row, b25=row), design=b, normalizer=3.)
            support["grades"].append(dict(**provenance, sensitivity=[dict(a02=0, b25=0)],
                                          holdout=dict(total=dict(a02=3., b25=3.)),
                                          validation=dict(total=dict(a02=5., b25=5.))))
            for i in report.CELLS:
                bridge[f"{i}-{name}"] = dict(**provenance, cell=i, design=report._design(a, b, i), fit=fit, scores=scores)
        data = report.collect(bridge, support, groups, study)
        self.assertIn("Total native gap", "\n".join(report.summary(data)))
        cell = bridge["18-ev0-rgc-5219"]
        cell["validation_inputs"] = cell["inputs"]
        with self.assertRaisesRegex(ValueError, "bridge cell 18"):
            report.collect(bridge, support, groups, study)
