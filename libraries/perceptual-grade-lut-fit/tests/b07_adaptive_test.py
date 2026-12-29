"""Adaptive B07 starts must be distinct, feasible and chosen entirely on training data."""
import copy
import json
from unittest import TestCase

from color_tools.perceptual_grade_lut_fit import b07_adaptive as adaptive, b07_model as model


def _row(design):
    s = dict(exact=0, near=1, strength=8., overlap=.55, mutual=.2, other_flags=29)
    return dict(chart="training", code=design.key, design=design.fields(), ratio=1.3,
                limits=dict(shadow=s))


def _selection():
    rows = [_row(model.Design()), _row(model.Design(shadow_id="off"))]
    for law in ("detail", "local", "double", "split"):
        for smooth in (True, False):
            for i, beta in enumerate((0., 2., 4.)):
                values = (.4 + .1 * i,) * len(model.BOUNDS[law])
                d = model.Design(shadow_id=law, smooth=smooth, beta=beta, geometry_values=values)
                row = _row(d)
                if law == "split":
                    row["limits"]["shadow"].update(strength=.1, overlap=.01)
                rows.append(row)
    return dict(chart="training", screen=rows, placements=copy.deepcopy(rows[:5]))


class AdaptiveTests(TestCase):
    def test_distinct_valid_continuous_starts_independent_of_input_order(self):
        selection = _selection()
        before = copy.deepcopy(selection)
        result = adaptive.proposals(selection)
        self.assertEqual(selection, before)
        self.assertEqual(result["chart"], "training")
        designs = [model.Design.read(d) for d in json.loads(json.dumps(result))["designs"]]
        self.assertEqual(len(designs), 24)
        self.assertEqual(len({d.key for d in designs}), 24)
        self.assertEqual(len({(d.shadow_id, d.smooth, d.geometry_values, d.beta) for d in designs}), 24)
        self.assertEqual({d.shadow_id for d in designs}, {"local", "detail", "double"})
        for d in designs:
            self.assertGreaterEqual(d.seed, 10)
            self.assertNotIn(d.beta, (0., 2., 4.))
            self.assertTrue(model.Domain(d).valid(model.Domain(d).base))
        for stage in ("screen", "placements"):
            selection[stage].reverse()
        self.assertEqual(adaptive.proposals(selection), result)

    def test_prefer_placement_evidence_and_independent_useful_edits(self):
        for change in (dict(overlap=.95), dict(mutual=.91), dict(strength=.1),
                       dict(exact=4), dict(near=8), dict(other_flags=49)):
            selection = _selection()
            original = adaptive.proposals(selection)
            selection["placements"][2]["limits"]["shadow"].update(change)
            self.assertNotEqual(adaptive.proposals(selection), original)
        selection = _selection()
        original = adaptive.proposals(selection)
        selection["placements"][2]["ratio"] *= 1.25
        self.assertNotEqual(adaptive.proposals(selection), original)
        selection["placements"][2]["chart"] = "other"
        self.assertRaises(ValueError, adaptive.proposals, selection)

    def test_no_second_batch_for_uniformly_weak_controls(self):
        selection = _selection()
        for stage in ("screen", "placements"):
            for row in selection[stage]:
                if row["design"]["geometry_values"]:
                    row["limits"]["shadow"]["strength"] = .01
        self.assertRaises(ValueError, adaptive.proposals, selection)
