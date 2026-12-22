"""Test the four quality/cost comparisons without fitting any grade."""
from copy import deepcopy
import json
import unittest

from color_tools.perceptual_grade_lut_fit import warp_report as study


def trace(cpu=100, gpu=100):
    stage = {"cpu": cpu, "gpu": gpu, "operations": 30, "setup": {"cpu": 2000, "gpu": 1000},
             "sensitivity": {k: {"half": v * .75, "double": v * 1.5}
                             for k, v in (("cpu", cpu), ("gpu", gpu))}}
    return {**stage, "stages": {"T": stage}}


def fixture(*, refined=False):
    def fields(parent):
        return {"parent": parent, "order": "TDBLHUCSE", "controls": {"xyz": 62, "aces": 69},
                "label": "Warp | linear"}

    designs = {p: fields(None) for p in study.PARENTS}
    designs.update({f"{p}-{i}": fields(p) for p in study.FAMILIES for i in range(4 if refined else 12)})
    costs = {code: {p: trace() for p in ("display", "open", "inverse")} for code in designs}
    targets = {}
    for i in range(9):
        fits = {}
        for j, training in enumerate(study.paired.WEIGHTS):
            pair = {"passed": True, "screens": {}}
            for part in (("fit", "holdout", "validation") if refined else ("fit", "holdout")):
                pair[part] = {}
                for k, score in enumerate(study.paired.WEIGHTS):
                    loss = (1. + i)**2 * (1. + 3. * j + k)
                    pair[part][score] = {"loss": loss, "mean_delta_e": loss**.5, "p95_delta_e": 1.3 * loss**.5}
                    if part == "validation" and score == training:
                        pair["validation_regions"] = {"A": {"mass": 1., "contribution": loss}}
            fits[training] = pair
        targets[str(i)] = {"mode": "xyz" if i < 2 else "aces", "orders": {c: deepcopy(fits) for c in designs}}
    return targets, designs, costs


def change(targets, code, photo, uniform, *, part="holdout"):
    for target in targets.values():
        row = target["orders"][code]
        row["photo"][part]["photo"]["loss"] *= photo
        row["uniform"][part]["uniform"]["loss"] *= uniform
        if part == "validation":
            row["photo"]["validation_regions"]["A"]["contribution"] *= photo
            row["uniform"]["validation_regions"]["A"]["contribution"] *= uniform


class WarpReportTest(unittest.TestCase):
    def test_signed_region_changes(self):
        targets, _, _ = fixture(refined=True)
        grade = targets["0"]
        row = grade["orders"]["f9"]["photo"]
        row["validation_regions"] = {"A": {"mass": .5, "contribution": .5},
                                     "B": {"mass": .5, "contribution": .5}}
        ref = grade["orders"]["split"]["photo"]
        ref["validation_regions"] = {"A": {"mass": .5, "contribution": .25},
                                     "B": {"mass": .5, "contribution": .75}}
        self.assertEqual(study._regional_changes(grade, "f9", "photo"), {"A": 25., "B": -25.})
        row["validation_regions"]["A"]["contribution"] = 1.
        with self.assertRaisesRegex(ValueError, "sum"):
            study._regional_changes(grade, "f9", "photo")

    def test_grade_guard_cost_threshold_and_sensitivity(self):
        targets, designs, costs = fixture()
        code = "f9-1"
        # Only one of the 18 matched comparisons regresses, at the +10% limit.
        change({"0": targets["0"]}, code, 1., 1.10)
        targets["1"]["orders"][code]["photo"]["holdout"]["uniform"]["loss"] *= 2.
        costs[code]["display"] = trace(80, 79)
        costs[code]["open"] = trace(60, 60)
        costs[code]["inverse"] = trace(99, 100)
        costs[code]["display"]["sensitivity"]["gpu"]["half"] = 65
        change({"8": targets["8"]}, "split-0", 1.05, 1.)
        change({"4": targets["4"]}, "split-1", 1., 1.10001)
        costs["split-1"]["display"] = trace(45, 45)
        report = study.summarize(targets, designs, costs)
        rows = {r["code"]: r for r in report["ranking"]}
        views = rows[code]["views"]
        self.assertAlmostEqual(rows[code]["holdout"]["joint_change_pct"], 10. / 18)
        self.assertAlmostEqual(rows[code]["holdout"]["mode_change_pct"]["xyz"], 2.5)
        self.assertEqual(rows[code]["holdout"]["mode_change_pct"]["aces"], 0.)
        self.assertEqual(views["cpu_open"]["cost"], 159)
        self.assertEqual(views["cpu_open"]["setup"], 4000)
        for name in ("cpu_display", "gpu_open"):
            self.assertEqual(views[name]["savings_pct"], 20.)
            self.assertEqual(views[name]["limit_pct"], 5.)
            self.assertFalse(views[name]["eligible"])
        for name in ("gpu_display", "cpu_open"):
            self.assertEqual(views[name]["limit_pct"], 10.)
            self.assertTrue(views[name]["eligible"])
            self.assertTrue(views[name]["pareto"])
            self.assertFalse(views[name]["robust"])
        self.assertFalse(views["gpu_display"]["sensitivity"]["half"]["eligible"])
        self.assertTrue(views["gpu_display"]["sensitivity"]["double"]["pareto"])
        self.assertTrue(rows["split-0"]["views"]["cpu_display"]["eligible"])
        self.assertFalse(rows["split-1"]["views"]["cpu_display"]["eligible"])

    def test_frozen_frontier_and_parent_denominator(self):
        targets, designs, costs = fixture(refined=True)
        change(targets, "f9", .8, 1.)
        change(targets, "f9-1", .6, .9)
        costs["f9"]["display"] = trace(150, 150)
        costs["f9-1"]["display"] = trace(120, 120)
        for key in ("together-0", "together-1"):
            change(targets, key, .95, .95)
        change(targets, "split-2", .4, .4)
        for code in ("split", "split-2"):
            targets["4"]["orders"][code]["uniform"].update(
                passed=False, screens={"hue": {"passed": False, "max_error": 2.e-6}})
        before = study.summarize(targets, designs, costs)
        change(targets, "f9-1", 20., 20., part="validation")
        change(targets, "f9", 2., 2., part="validation")
        change(targets, "together-2", .01, .01, part="fit")
        after = study.summarize(targets, designs, costs)
        self.assertEqual(before["pareto"], after["pareto"])
        self.assertEqual([(r["code"], r["views"]) for r in before["ranking"]],
                         [(r["code"], r["views"]) for r in after["ranking"]])
        self.assertEqual(after["next"], [])
        self.assertEqual(after["pareto"]["cpu_display"], ["f9-1", "together-0", "together-1"])
        self.assertEqual(after["pareto"]["gpu_open"], ["f9-1"])
        rows = {r["code"]: r for r in after["ranking"]}
        self.assertFalse(rows["split"]["passed"])
        item = rows["f9-1"]
        self.assertAlmostEqual(item["holdout"]["joint_change_pct"], -25.)
        self.assertAlmostEqual(item["parent"]["holdout"]["joint_change_pct"], -17.5)
        self.assertAlmostEqual(item["parent"]["validation"]["joint_change_pct"], 900.)
        self.assertEqual(item["views"]["gpu_display"]["parent_savings_pct"], 20.)
        self.assertEqual(item["views"]["gpu_display"]["savings_pct"], -20.)
        text = study.markdown(after)
        for phrase in ("Independent 512 chart", "failed numerical checks", "4 | uniform | hue",
                       "Work by stage", "inverse | T", "P→U", "U→P", "Warp \\| linear"):
            self.assertIn(phrase, text)
        json.dumps(after, allow_nan=False)

    def test_distinct_shortlist_and_diagnostic_fill(self):
        targets, designs, costs = fixture()
        change(targets, "split-3", .6, .6)
        change(targets, "split-4", .3, 1.)
        change(targets, "split-5", 1., .3)
        costs["split-8"]["open"] = trace(5, 5)
        change(targets, "split-7", .1, 1.06)
        change(targets, "split-6", .1, .1)
        targets["0"]["orders"]["split-6"]["photo"]["passed"] = False
        for i in range(2, 12):
            targets["1"]["orders"][f"f9-{i}"]["uniform"]["passed"] = False
        report = study.summarize(targets, designs, costs)
        selected = study.shortlist(report)
        self.assertEqual(selected, report["next"])
        self.assertEqual(len(set(selected)), 27)
        self.assertEqual(selected[:7], list(study.PARENTS))
        self.assertEqual(selected[7:11], ["split-3", "split-4", "split-5", "split-8"])
        self.assertEqual(selected[15:17], ["f9-0", "f9-1"])
        self.assertIn("Models for refinement", study.markdown(report))

    def test_incomplete_inputs(self):
        targets, designs, costs = fixture(refined=True)
        targets["1"]["orders"]["split"]["photo"].pop("validation")
        with self.assertRaisesRegex(ValueError, "independent"):
            study.summarize(targets, designs, costs)
        targets["2"]["orders"].pop("split")
        with self.assertRaisesRegex(ValueError, "seven display"):
            study.summarize(targets, designs, costs)
        costs.pop("split")
        with self.assertRaisesRegex(ValueError, "cost trace"):
            study.summarize(targets, designs, costs)
