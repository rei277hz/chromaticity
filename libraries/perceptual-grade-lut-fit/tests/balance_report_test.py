"""Fair comparisons, deterministic advancement and holdout-only recommendations."""
from copy import deepcopy
import json
import unittest

from color_tools.perceptual_grade_lut_fit import balance_report as report


def trace(cpu=100, gpu=100):
    stage = {"cpu": cpu, "gpu": gpu, "operations": 64, "setup": {"cpu": 2000, "gpu": 1200},
             "sensitivity": {name: {"half": cost * .75, "double": cost * 1.5}
                             for name, cost in (("cpu", cpu), ("gpu", gpu))}}
    return {**stage, "stages": {"T": stage}}


def fixture(*, refined=False, edits=False):
    designs = {}
    for i in range(24):
        code = report.REFERENCE if i == 0 else str(i)
        designs[code] = {"hue": "linear" if i % 2 else "rational", "order": "XTBNSCE",
                         "controls": {"xyz": 62, "aces": 66}, "edits": ["tint-linear"] if edits and i > 5 else [],
                         "locations": [8., 50., 17., 36., 58., 65., 60., 170., 145., .25, .5]}
    if refined:
        designs["split"] = {"order": "TDBLHUCSE"}
    costs = {code: {p: trace() for p in ("display", "open", "inverse")} for code in designs}
    targets = {}
    for i in range(9):
        pair = {}
        for j, weight in enumerate(("photo", "uniform")):
            pair[weight] = {"passed": True, "screens": {"hue": {"passed": True, "max_slope_jump": .25}}}
            for part in (("fit", "holdout", "validation") if refined else ("fit", "holdout")):
                pair[weight][part] = {}
                for k, score in enumerate(("photo", "uniform")):
                    loss = (1. + i)**2 * (1. + 3. * j + k)
                    pair[weight][part][score] = {"loss": loss, "mean_delta_e": loss**.5, "p95_delta_e": loss**.5}
                    if part == "validation" and weight == score:
                        pair[weight]["validation_regions"] = {"A": {"mass": 1., "contribution": loss}}
        targets[str(i)] = {"mode": "xyz" if i < 2 else "aces", "orders": {c: deepcopy(pair) for c in designs}}
    return targets, designs, costs


def scale(targets, code, factor, part="holdout"):
    for t in targets.values():
        for weight, record in t["orders"][code].items():
            record[part][weight]["loss"] *= factor
            if part == "validation":
                record["validation_regions"]["A"]["contribution"] *= factor


def both_families(*, refined=False, edits=False):
    targets, designs, costs = fixture(refined=refined, edits=edits)
    for code in list(designs):
        if code == "split":
            continue
        if refined and code.isdigit() and int(code) >= 12:
            designs.pop(code)
            costs.pop(code)
            for t in targets.values():
                t["orders"].pop(code)
            continue
        for kind in ("paired-table", "inverse-table"):
            key = "integrated-" + code
            name = key + "-" + kind
            uses = {"display": 4, "open": 4, "inverse": 8}
            table = {"setup": {"cpu": 501, "gpu": 1500}, "cells": 256, "tested_cells": [128, 256],
                     "fp32_error": 1.e-6, "elasticity_error": 2.e-6, "passed": True, "bytes": 8192,
                     "reads": uses, "packed_fetches": uses, "dependent_reads": uses,
                     "quintic": {"cells": 256, "bytes": 4096, "forward": .001, "cpu": 41, "gpu": 38, "passed": True}}
            designs[name] = {**designs[code], "tone_family": "integrated", "implementation": kind,
                             "fit_key": key, "table": table}
            costs[name] = deepcopy(costs[code])
            if kind == "paired-table":
                costs[name]["open"] = trace(80, 100)
                costs[name]["open"]["counts"] = {"lookup": 4}
            for t in targets.values():
                matches = deepcopy(t["orders"][code])
                for fit in matches.values():
                    fit["screens"]["lookup"] = {"passed": True}
                    fit["lookup"] = {"max_delta_e": .08, "mean_delta_e": .01,
                                     "validation_max_delta_e": .09, "validation_mean_delta_e": .02}
                t["orders"][name] = matches
    return targets, designs, costs


class BalanceReportTest(unittest.TestCase):
    def test_equal_grade_weight_and_all_four_budgets(self):
        targets, _, costs = fixture()
        targets["0"]["orders"]["1"]["uniform"]["holdout"]["uniform"]["loss"] *= 1.05
        targets["7"]["orders"]["1"]["photo"]["holdout"]["uniform"]["loss"] *= 10.
        costs["1"]["display"] = trace(105, 90)
        row = report.evaluate(targets, "1", costs)
        self.assertAlmostEqual(row["holdout"]["joint_change_pct"], 5. / 18.)
        self.assertAlmostEqual(row["mean_savings_pct"], 1.25)
        self.assertTrue(row["eligible"])
        self.assertFalse(row["views"]["cpu_display"]["robust"])
        costs["1"]["inverse"] = trace(110, 111)
        row = report.evaluate(targets, "1", costs)
        self.assertTrue(row["views"]["cpu_open"]["within_budget"])
        self.assertFalse(row["views"]["gpu_open"]["within_budget"])
        self.assertFalse(row["eligible"])

    def test_strict_exception_and_sensitivity(self):
        targets, designs, costs = fixture()
        scale(targets, "1", 1.10)
        costs["1"] = {p: trace(79, 79) for p in costs["1"]}
        costs["1"]["display"]["sensitivity"]["cpu"]["half"] = 60
        data = report.summarize(targets, designs, costs)
        row = next(r for r in data["ranking"] if r["code"] == "1")
        self.assertTrue(row["eligible"])
        view = row["views"]["cpu_display"]
        self.assertEqual(view["limit_pct"], 10.)
        self.assertTrue(view["pareto"])
        self.assertFalse(view["sensitivity"]["half"]["eligible"])
        costs["1"]["display"] = trace(80, 79)
        self.assertFalse(report.evaluate(targets, "1", costs)["eligible"])

    def test_orders_then_finalists_and_diagnostic_fill(self):
        targets, designs, costs = fixture()
        scale(targets, "4", .95)
        scale(targets, "3", .97)
        scale(targets, "5", .98)
        data = report.summarize(targets, designs, costs)
        self.assertEqual(data["next"], ["f9-044", "3", "4", "5"])
        self.assertEqual(data["ranking"][0]["max_slope_jump"], .25)
        self.assertIn("Next round", report.markdown(data))
        # Even if the least expensive models miss the guard, exclude a
        # numerically failing model and identify all diagnostic selections.
        targets, designs, costs = fixture(edits=True)
        for k in range(1, 24):
            scale(targets, str(k), 1.06 + k * .001)
        targets["3"]["orders"]["1"]["photo"]["screens"]["hue"].update(passed=False)
        out = report.summarize(targets, designs, costs)
        self.assertEqual(len(set(out["next"])), 12)
        self.assertNotIn("1", out["next"])
        self.assertIn("3", out["next"])
        self.assertTrue(all(out["reasons"][c].startswith("diagnostic") for c in out["next"][1:]))
        self.assertEqual(set(out["recommendations"].values()), {"f9-044"})
        self.assertIn("3 | photo | hue", report.markdown(out))

    def test_simplicity_is_relative_to_best_eligible_loss(self):
        targets, designs, costs = fixture(edits=True)
        for key, factor, count in (("1", .90, 66), ("2", .927, 60), ("3", .928, 59),
                                   ("4", .926, 60), ("5", .80, 54), ("6", .81, 50)):
            scale(targets, key, factor)
            designs[key]["controls"]["aces"] = count
        costs["2"]["open"] = trace(75, 75)
        costs["5"]["inverse"] = trace(140, 50)
        targets["1"]["orders"]["6"]["photo"]["passed"] = False
        out = report.summarize(targets, designs, costs)
        self.assertEqual(out["recommendations"], {"best": "1", "balanced": "2", "simplest": "3"})
        self.assertTrue({"1", "2", "3"} <= set(out["next"]))
        self.assertNotIn("6", out["next"])
        reverse = report.summarize(targets, dict(reversed(designs.items())), costs)
        self.assertEqual(out["next"], reverse["next"])

    def test_frozen_selection_and_historical_reference(self):
        targets, designs, costs = fixture(edits=True, refined=True)
        scale(targets, "3", .9)
        scale(targets, "split", .5)
        before = report.summarize(targets, designs, costs, refined=True)
        scale(targets, "3", 4., "validation")
        scale(targets, "split", 2., "validation")
        scale(targets, "1", .1, "fit")
        after = report.summarize(targets, designs, costs, refined=True)
        self.assertEqual(after["recommendations"], before["recommendations"])
        self.assertEqual(after["pareto"], before["pareto"])
        self.assertEqual(after["next"], [])
        self.assertNotIn("split", [r["code"] for r in after["ranking"]])
        row = after["ranking"][0]
        self.assertEqual(row["code"], "3")
        self.assertAlmostEqual(row["holdout"]["joint_change_pct"], -10.)
        self.assertAlmostEqual(row["historical"]["holdout"]["joint_change_pct"], 80.)
        self.assertAlmostEqual(row["validation"]["joint_change_pct"], 300.)
        self.assertAlmostEqual(row["historical"]["validation"]["joint_change_pct"], 100.)
        text = report.markdown(after)
        for phrase in ("Independent 512 chart", "earlier `split`", "Work by stage", "Shared landmarks",
                       "Matched mean squared ΔE by grade", "P→U", "Hue jump", "A | +300.00"):
            self.assertIn(phrase, text)
        json.dumps(after, allow_nan=False)

    def test_incomplete_inputs(self):
        targets, designs, costs = fixture(refined=True)
        targets["0"]["orders"]["1"]["photo"].pop("validation")
        with self.assertRaisesRegex(ValueError, "validation"):
            report.summarize(targets, designs, costs, refined=True)
        targets["1"]["orders"].pop("split")
        with self.assertRaisesRegex(ValueError, "seven display"):
            report.summarize(targets, designs, costs, refined=True)
        costs.pop("1")
        with self.assertRaisesRegex(ValueError, "cost trace"):
            report.summarize(targets, designs, costs, refined=True)

    def test_equal_budgets_for_independent_families(self):
        for edits, count in ((False, 4), (True, 12)):
            targets, designs, costs = both_families(edits=edits)
            scale(targets, "integrated-2-inverse-table", .6)
            scale(targets, "integrated-2-paired-table", .61)
            data = report.summarize(targets, designs, costs)
            self.assertEqual(len(data["next"]), 2 * count)
            keys = {designs[k].get("fit_key", k) for k in data["next"]}
            self.assertEqual(len(keys), 2 * count)
            self.assertTrue({"integrated-2", "integrated-f9-044", "f9-044"} <= keys)
            for i, family in enumerate(("exact", "integrated")):
                selection = report.summarize(targets, designs, costs, families=(family,))
                self.assertEqual(selection["next"], data["next"][i * count:(i + 1) * count])
                self.assertEqual({designs[k]["hue"] for k in selection["next"]}, {"linear", "rational"})

    def test_diagnostic_table_advancement_excludes_failed_recommendations(self):
        targets, designs, costs = both_families(edits=True)
        for key, d in designs.items():
            if d.get("tone_family") == "integrated":
                scale(targets, key, .5)
                targets["0"]["orders"][key]["photo"]["screens"]["lookup"]["passed"] = False
                d["table"]["passed"] = False
        data = report.summarize(targets, designs, costs, families=("integrated",))
        self.assertEqual(len({designs[k]["fit_key"] for k in data["next"]}), 12)
        self.assertTrue(all(v.startswith("diagnostic ") for v in data["reasons"].values()))
        self.assertEqual(set(data["family_recommendations"]["integrated"].values()), {None})
        self.assertEqual(data["tone"]["implementation"], "exact")
        self.assertTrue(all(not k.startswith("integrated") for k in data["recommendations"].values()))
        self.assertIn("0 | photo | lookup", report.markdown(data))
        targets["0"]["orders"][data["next"][0]]["photo"]["screens"].pop("lookup")
        with self.assertRaisesRegex(ValueError, "lookup checks"):
            report.summarize(targets, designs, costs, families=("integrated",))

    def test_table_work_and_paired_forward_penalty(self):
        targets, designs, costs = both_families(refined=True)
        paired = "integrated-1-paired-table"
        inverse = "integrated-1-inverse-table"
        scale(targets, paired, .91)
        scale(targets, inverse, .9)
        scale(targets, paired, 1.15, "validation")
        data = report.summarize(targets, designs, costs, refined=True)
        rows = {r["code"]: r for r in data["ranking"]}
        self.assertEqual(len(rows), 36)
        self.assertEqual(data["next"], [])
        self.assertEqual(data["tone"], {"code": paired, "cells": 256, "implementation": "paired-table"})
        self.assertEqual(rows[paired]["break_even_pixels"], {"cpu": 26, "gpu": None})
        self.assertIsNone(rows[inverse]["break_even_pixels"])
        self.assertAlmostEqual(rows[paired]["approximation"]["holdout"]["joint_change_pct"], 100. / 90.)
        self.assertAlmostEqual(rows[paired]["approximation"]["validation"]["joint_change_pct"], 15.)
        self.assertEqual(rows[inverse]["approximation"]["holdout"]["joint_change_pct"], 0.)
        self.assertAlmostEqual(rows[paired]["lookup"]["validation_mean_delta_e"], .02)
        self.assertEqual(rows[inverse]["views"]["cpu_display"]["setup"], 2000)
        self.assertEqual(rows[inverse]["views"]["cpu_open"]["setup"], 4501)
        views = rows[paired]["views"]
        self.assertEqual(views["cpu_display"]["setup"], 2501)
        self.assertEqual(views["cpu_open"]["setup"], 4501)
        self.assertEqual(views["cpu_open"]["amortized"]["preview"], 180. + 4501. / 512**2)
        self.assertEqual(views["gpu_open"]["setup"], 2 * 1200 + 1500)
        self.assertEqual(views["gpu_open"]["amortized"]["4k"], 200. + 3900. / (3840 * 2160))
        self.assertEqual(views["cpu_open"]["lookup_sensitivity"]["half"]["cost"], 176.)
        self.assertEqual(views["cpu_open"]["lookup_sensitivity"]["double"]["cost"], 188.)
        self.assertFalse(views["gpu_open"]["lookup_sensitivity"]["double"]["eligible"])
        text = report.markdown(data)
        for phrase in ("Quintic reference", "Integrated Tone approximation", "Break-even", "paired-table with 256"):
            self.assertIn(phrase, text)
        json.dumps(data, allow_nan=False)
        designs[paired]["order"] = "TBXNSCE"
        with self.assertRaisesRegex(ValueError, "Mismatched integrated"):
            report.summarize(targets, designs, costs, refined=True)
        designs.pop(paired)
        costs.pop(paired)
        for t in targets.values():
            t["orders"].pop(paired)
        with self.assertRaisesRegex(ValueError, "Both implementations"):
            report.summarize(targets, designs, costs, refined=True)
