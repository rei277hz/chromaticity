"""Training-only crossover, normalization and reproducibility."""
import unittest

from color_tools.perceptual_grade_lut_fit import control_appearance as study, control_appearance_select as selection


def training():
    return {d.key: {"design": d.fields(), "grades": {
        "easy": {"loss": 1., "start": None}, "hard": {"loss": 100., "start": 0},
    }} for d, in study.INITIAL}


class SelectionTest(unittest.TestCase):
    def test_cross_by_size(self):
        rows = training()
        # An absolute loss comparison would select the scaled shoulder.
        rows[study.Design("scaled").key]["grades"]["hard"]["loss"] = 90.
        rows[study.Design("smooth").key]["grades"]["easy"]["loss"] = .75
        rows[study.Design("shared").key]["grades"]["easy"]["loss"] = .5
        for law, score in zip(study.FOLLOWS[1:], (.95, .8, .85, .01), strict=True):
            rows[study.Design(follow=law).key]["grades"]["easy"]["loss"] = score
        result = selection.select(rows)
        designs = [d for d, in selection.batches(result)]
        self.assertEqual(designs, [study.Design(a, f) for a in ("smooth", "shared", "gain")
                                   for f in ("stronger", "rational")])
        self.assertEqual(len(set(designs)), 6)
        self.assertTrue(set(designs).isdisjoint(d for d, in study.INITIAL))

    def test_ties_and_stale_inputs(self):
        rows = training()
        result = selection.select(rows)
        self.assertEqual(result, selection.select(dict(reversed(rows.items()))))
        self.assertEqual(result["parents"]["appearance"][0], study.Design("algebraic").key)
        result["batches"][1] = result["batches"][0]
        with self.assertRaises(ValueError):
            selection.batches(result)
        del rows[study.Design("smooth").key]["grades"]["hard"]
        with self.assertRaises(ValueError):
            selection.select(rows)
        del rows[study.Design("smooth").key]
        with self.assertRaises(ValueError):
            selection.select(rows)
