"""Exercise the actual fitter-to-report handoff with synthetic replay metrics."""
from copy import deepcopy
from dataclasses import replace
import unittest

from color_tools.perceptual_grade_lut_fit import (
    balance_collect as collect, balance_integrated as integrated, balance_model as exact, warp_cost, warp_model,
)


def replay(design, *, refined=False):
    """One common fit, with separate deployment rows for integrated Tone."""
    fields = design.fields()
    trace = warp_cost.combine({"T": {"counts": {"arithmetic": 100}, "setup": {"counts": {}}}})
    scores = {w: {"loss": 1., "mean_delta_e": 1., "p95_delta_e": 1.} for w in ("uniform", "photo")}
    fit = {"passed": True, "screens": {}, "fit": scores, "holdout": scores}
    if refined:
        fit["validation"] = scores
    row = {"chart": "shadow", "starts": 32 if refined else 8, "max_iterations": 750 if refined else 250,
           "validation_chart": "independent" if refined else None, "code": design.key, "design": fields,
           "placement": {"locations": fields["locations"].copy(), "iterations": 87},
           "costs": dict.fromkeys(("display", "open", "inverse"), trace),
           "targets": {str(i): {"mode": "xyz" if i < 2 else "aces", "values": dict.fromkeys(scores, fit)}
                       for i in range(9)}}
    if not isinstance(design, integrated.Design):
        return row
    fit.update(lookup={"mean_delta_e": 0., "max_delta_e": 0., "validation_mean_delta_e": 0.,
                       "validation_max_delta_e": 0.}, screens={"lookup": {"passed": True}})
    table = {"setup": {"cpu": 400, "gpu": 200}, "cells": 128, "passed": True}
    return {"variants": [
        dict(row, code=design.key + "-" + kind, design=dict(fields, implementation=kind, table=table, fit_key=design.key))
        for kind in ("paired-table", "inverse-table")
    ]}


class BalanceCollectTest(unittest.TestCase):
    def test_orders_to_individual_reductions(self):
        for family, orders in (("exact", exact.ORDERS), ("integrated", integrated.ORDERS)):
            with self.subTest(family=family):
                results = [replay(d) for d in orders[:6]]
                if family == "integrated":
                    results.append(replay(exact.BASELINE))
                data = collect.collect("orders", family, results)
                self.assertFalse(data["refined"])
                self.assertEqual(data["families"], [family])
                selection = collect.selection(data, "orders")
                parents = [collect.design(d) for d in selection["parents"]]
                self.assertEqual(parents[0], orders[0])
                self.assertEqual(len(set(parents)), 4)
                self.assertEqual({d.hue for d in parents}, {"rational", "linear"})
                self.assertEqual(len(selection["next"]), 88)
                self.assertEqual(selection["next"], [replace(parent, edits=edits).fields()
                                                      for parent in parents for edits in exact.REDUCTIONS])

    def test_prior_is_immutable_and_freezes_one_placement_per_fit(self):
        orders = collect.collect("orders", "integrated", [replay(exact.BASELINE),
                                 *(replay(d) for d in integrated.ORDERS[:12])])
        snapshot = deepcopy(orders)
        first = replace(integrated.ORDERS[2], edits=("drop-middle",))
        singles = collect.collect("singles", "integrated", [replay(first)], orders)
        self.assertEqual(orders, snapshot)
        self.assertEqual(singles["next"], [])
        self.assertEqual(len(singles["designs"]), 27)
        combined = replace(first, edits=("drop-middle", "drop-shadow"))
        history = {"parent": integrated.ORDERS[2].key}
        group = {"history": history, "combinations": [replay(combined)]}
        data = collect.collect("finalists", "integrated", [group], singles)
        self.assertEqual(data["combinations"], [history])
        selection = collect.selection(data, "finalists")
        designs = [integrated.Design.read(fields) for fields in selection["next"]]
        self.assertEqual(len(designs), 12)
        self.assertEqual({d.key for d in designs}, selection["placement"].keys())
        self.assertIn(combined, designs)
        for d in designs:
            self.assertEqual(selection["placement"][d.key], data["placement"][d.key])
            self.assertEqual(selection["placement"][d.key]["locations"], list(d.locations))

    def test_full_report_and_validation_flags(self):
        rows = [replay(d, refined=True) for d in (*exact.ORDERS[:12], *integrated.ORDERS[:12])]
        with self.assertRaisesRegex(ValueError, "24 finalists"):
            collect.collect("study", None, rows)
        with self.assertRaisesRegex(ValueError, "historical comparison"):
            collect.collect("study", None, [*rows, replay(exact.ORDERS[12], refined=True)])
        rows.append(replay(warp_model.Design("split"), refined=True))
        data = collect.collect("study", None, rows)
        self.assertTrue(data["refined"])
        self.assertEqual((data["starts"], data["max_iterations"]), (32, 750))
        self.assertEqual(data["families"], ["exact", "integrated"])
        self.assertEqual(data["next"], [])
        self.assertEqual(len(data["placement"]), 25)
        self.assertEqual(len(data["ranking"]), 36)
        for row in data["ranking"]:
            self.assertNotEqual(row["code"], "split")
            self.assertEqual(row["historical"]["validation"]["joint_change_pct"], 0.)
        with self.assertRaisesRegex(ValueError, "comparison budget"):
            collect.collect("orders", "exact", rows)

    def test_invalid_merge(self):
        baseline = replay(exact.BASELINE)
        with self.assertRaisesRegex(ValueError, "No complete"):
            collect.merge([])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            collect.merge([baseline, baseline])
        other = replay(exact.ORDERS[1])
        for key in ("chart", "validation_chart", "starts", "max_iterations"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "budget or chart"):
                collect.merge([baseline, dict(other, **{key: "changed"})])
        with self.assertRaisesRegex(ValueError, "design key"):
            collect.merge([dict(other, code="wrong")])
        with self.assertRaisesRegex(ValueError, "placement drift"):
            collect.merge([dict(other, placement={"locations": []})])
        variants = collect.variants(replay(integrated.ORDERS[1]))
        variants[1]["placement"] = dict(variants[1]["placement"], iterations=88)
        with self.assertRaisesRegex(ValueError, "placement drift"):
            collect.merge(variants)
        other["targets"]["0"]["validation_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "grade metadata"):
            collect.merge([baseline, other])
        other["targets"].pop("0")
        with self.assertRaisesRegex(ValueError, "grade inventory"):
            collect.merge([baseline, other])
