"""The strict four-way requirement applies to the same usable design."""
import unittest

from color_tools.perceptual_grade_lut_fit import b26_search as search


def trial(name, scores, *, count=60, failures=()):
    grades = {}
    for i, grade in enumerate(search.GRADES):
        grades[grade] = dict(grade=grade, mode="xyz", normalizer=1., inputs="512",
                             fit=1., uniform_fit=1., uniform_holdout=2., uniform_validation=2.,
                             holdout=scores[2 * i], validation=scores[2 * i + 1])
    entry = dict(label=name, design={}, inputs="256")
    return dict(name=name, inputs="256", grades=grades, count=count, design=dict(law=name),
                budget=search.BUDGET, placement=dict(next=[entry], blocked=None, variant=name),
                audit=dict(failures=failures, grade_endpoints=0, grade_blocked=0, roundtrip_failures=0))


REFS = [trial(name, [1.] * 4) for name in (search.BASELINE, search.ORIGINAL)]


class SearchTests(unittest.TestCase):
    def test_no_mixing_or_ties(self):
        rows = [trial("one", [.5, .6, 1., .8]), trial("two", [1.1, .2, .1, .1]),
                trial("three", [.1] * 4, failures=["inverse"]), trial("large", [.2] * 4, count=64)]
        result = search.select(REFS, rows)
        self.assertIsNone(result["winner"])
        self.assertEqual(result["next"], [])
        self.assertEqual(len(result["models"]), 6)

    def test_worst_then_mean_then_slider_count(self):
        rows = [trial("mean", [.01, .01, .01, .91]), trial("worse", [.85, .85, .85, .90]),
                trial("large", [.75, .8, .8, .90], count=63), trial("best", [.75, .8, .8, .90])]
        for order in (rows, rows[::-1]):
            result = search.select(REFS, order)
            self.assertEqual(result["winner"], "best")
            self.assertEqual(result["next"], rows[3]["placement"]["next"])

    def test_reject_changed_provenance_or_missing_measurement(self):
        for key, value in (("inputs", "changed"), ("normalizer", 2.), ("validation", float("nan"))):
            row = trial("a", [.4] * 4)
            row["grades"][search.GRADES[1]][key] = value
            with self.assertRaises(ValueError):
                search.select(REFS, [row])
        with self.assertRaises(ValueError):
            search.select(REFS, [dict(trial("a", [.4] * 4), skipped=True)])
