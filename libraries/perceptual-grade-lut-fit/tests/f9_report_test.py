"""Test selection independently of the private charts and long-running optimizer."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from color_tools.perceptual_grade_lut_fit import (
    alt_order_run as run, f9_collect, f9_layout as layout, f9_model as model,
    f9_report, f9_round as search, f9_selection as selection, warp_cost,
)


def _candidate(d, code="R01"):
    d = layout.seed(d)
    grid = layout.snap(d)
    neighbors = [dict(index=i, lower=1., upper=1.) for i in layout.independent(grid)]
    placement = dict(locations=list(d.locations), shapes=list(d.shapes), boundaries=[], expanded=False)
    return search.candidate(code, "Grouped", grid, placement, dict(neighbors=neighbors, ratio=.98))


def _scores(entries):
    profiles = {}
    grades = {}
    for i in range(9):
        orders = {}
        grades[f"grade{i}"] = dict(mode="xyz" if i < 2 else "aces", orders=orders)
        for item in entries:
            code = item["code"]
            table = {"stage": dict(counts={"arithmetic": 100}, setup={"counts": {}})}
            profiles[code] = {p: warp_cost.combine(table) for p in ("display", "open", "inverse")}
            value = .99 if code == "R01" else 1.
            orders[code] = {}
            for k in run.OBJECTIVES:
                parts = {p: {w: dict(loss=value if k == w else 2. - value, mean_delta_e=1., p95_delta_e=2.)
                             for w in run.OBJECTIVES} for p in ("fit", "holdout", "validation")}
                orders[code][k] = dict(**parts, loss=value, start=63, prefix_loss=1., passed=True,
                                      hits=["per_grade"], starts=[dict(stop="limit", iterations=1500)] * 64)
    return grades, profiles


def _ref():
    return search.candidate("f9-044", "Reference", model.BASELINE)


class F9ReportTest(unittest.TestCase):
    def test_boundaries_and_two_sided_grid(self):
        item = _candidate(model.Design(black="quadratic", ties=("midtones", "fade-tone", "highlights")))
        design = model.Design.read(item["design"])
        self.assertEqual(selection.supported(item, design), [])
        self.assertEqual(selection.complexity(design), (7, 2))
        self.assertTrue(selection.supported(dict(item, neighbors=item["neighbors"][:-1]), design))
        item["placement"]["locations"][5] = 100.
        self.assertEqual(selection.supported(item, design), ["Unresolved search boundary"])
        with self.assertRaises(ValueError):
            selection.summarize([_ref()], {}, {"f9-044": {}})

    def test_ablation_gates_and_confirmatory_check(self):
        chosen = _candidate(model.Design(black="spline", floor=.025, ranges=("contrast", "follow")))
        entries = selection.include_ablations([_ref(), chosen])
        self.assertEqual(len(entries), 5)
        for e in entries[2:]:
            design = model.Design.read(e["design"])
            self.assertEqual(list(design.locations), chosen["design"]["locations"])
            self.assertEqual(sum(design.fields()[k] != v for k, v in chosen["design"].items()), 1)
        targets, costs = _scores(entries)

        def first():
            return next(r for r in selection.summarize(entries, targets, costs)["ranking"] if r["code"] == "R01")

        self.assertTrue(first()["eligible"])
        self.assertEqual(set(first()["ablations"]), {"floor", "contrast", "follow"})
        for t in targets.values():
            for k in run.OBJECTIVES:
                t["orders"]["A01"][k]["validation"][k]["loss"] = .994
        self.assertFalse(first()["eligible"])
        self.assertIn("less than 0.5%", first()["failures"][0])
        for t in targets.values():
            for k in run.OBJECTIVES:
                t["orders"]["A01"][k]["validation"][k]["loss"] = .99 / .995
        self.assertTrue(first()["eligible"])
        bad = targets["grade0"]["orders"]["R01"]["photo"]["validation"]
        bad["uniform"]["loss"] = 500.
        self.assertTrue(first()["eligible"])
        bad["photo"]["loss"] = 1.051
        self.assertIn("512 regression exceeds 5% on grade0 / photo", first()["failures"])
        costs["R01"]["inverse"]["cpu"] = 111.
        self.assertIn("cpu_open exceeds 105% work", first()["failures"])
        costs["R01"]["inverse"]["cpu"] = 110.
        self.assertNotIn("cpu_open exceeds 105% work", first()["failures"])

    def test_recommendations_use_normalized_holdout(self):
        def row(code, loss, n, valid=True):
            return dict(code=code, eligible=valid, safe=valid, holdout=dict(joint_change_pct=loss),
                        constants=n, branches=2, mean_savings_pct=0.)

        rows = [row("bad", -30., 5, False), row("best", -10., 10),
                row("close", -9.1, 9), row("simple", -9.09, 8)]
        self.assertEqual(selection.recommend(rows), dict(best="best", balanced="close", simplest="simple",
                                                        retained="close"))
        self.assertFalse(any(selection.recommend(rows[:1]).values()))

    def test_both_leaders_require_rounded_supported_landmarks(self):
        d = model.Design(black="rational")
        p = dict(locations=list(d.locations), shapes=list(d.shapes), expanded=False, boundaries=[])
        rounded = _candidate(model.Design(ranges=("contrast",)))
        entries = selection.include_ablations([_ref(), search.candidate("continuous", "Continuous", d, p), rounded])
        targets, costs = _scores(entries)
        for grade in targets.values():
            for w in run.OBJECTIVES:
                grade["orders"]["continuous"][w]["holdout"][w]["loss"] = .95
                grade["orders"]["continuous"][w]["validation"][w]["loss"] = .94
                grade["orders"]["R01"][w]["validation"][w]["loss"] = 1.05
                grade["orders"]["A01"][w]["validation"][w]["loss"] = 1.02

        def result():
            return selection.summarize(entries, targets, costs)

        data = result()
        rows = {r["code"]: r for r in data["ranking"]}
        self.assertTrue(rows["continuous"]["safe"])
        self.assertFalse(rows["continuous"]["eligible"])
        self.assertEqual(rows["A01"]["grid_parent"], "R01")
        self.assertEqual(data["leaders"], dict(holdout="R01", validation="A01"))
        self.assertEqual(data["raw_leaders"], data["leaders"])
        choice = f9_report.retained(data)
        self.assertEqual(choice["mean_delta_e_squared"], dict(holdout=.99, validation=1.05))
        self.assertFalse(choice["eligible"])
        self.assertEqual(choice["code"], "R01")
        self.assertEqual(choice["design"], rounded["design"])
        self.assertIsNone(data["recommendations"]["balanced"])
        targets["grade1"]["orders"]["R01"]["photo"]["passed"] = False
        self.assertEqual(f9_report.retained(result())["code"], "A01")
        rounded["neighbors"].pop()
        self.assertIsNone(f9_report.retained(result()))
        self.assertEqual(result()["leaders"], dict(holdout=None, validation=None))

    def test_raw_mean_is_diagnostic(self):
        entries = [_ref(), _candidate(model.BASELINE), _candidate(model.Design(black="rational"), "R02")]
        targets, costs = _scores(entries)
        for w in run.OBJECTIVES:
            for code, loss in (("f9-044", 100.), ("R01", 99.), ("R02", 97.)):
                targets["grade0"]["orders"][code][w]["holdout"][w]["loss"] = loss
        data = selection.summarize(entries, targets, costs)
        self.assertEqual(data["raw_leaders"]["holdout"], "R02")
        self.assertEqual(data["leaders"]["holdout"], "R01")
        self.assertEqual(data["recommendations"]["best"], "R01")

    def test_fixed_and_boundary_rejection(self):
        spec = dict(name="baseline", fixed=False, continuous=False, design=model.BASELINE.fields())
        d = _candidate(model.BASELINE)
        d["placement"]["ratio"] = .98
        trial = dict(spec=spec, best=d, placements=[], errors=[])
        choices = search.choose(dict(next=[spec], screen=[]), [trial])
        result = search.shortlist(choices, [dict(source=d["design"], best=d, nearest=d)])
        self.assertEqual([i["code"] for i in result["next"]], ["f9-044", "continuous"])
        hit = replace(model.BASELINE, locations=(*model.LOCATIONS[:9], 0., model.LOCATIONS[10]))
        trial["best"] = dict(design=hit.fields(), placement=dict(boundaries=["black_fraction"], expanded=True))
        choices = search.choose(dict(next=[spec], screen=[]), [trial])
        self.assertEqual(choices["next"], [])
        self.assertEqual(search.shortlist(choices, [])["next"], [_ref()])

    def test_full_report(self):
        entries = [_ref(), _candidate(model.BASELINE)]
        targets, costs = _scores(entries)
        selected, short = selection.finalists(entries, targets, costs)
        self.assertEqual(selected, entries)
        with TemporaryDirectory() as directory:
            for i, r in enumerate(entries):
                code = r["code"]
                single = {g: dict(mode=t["mode"], orders={code: t["orders"][code]}) for g, t in targets.items()}
                run.save(Path(directory), dict(entry=r, phase="final", targets=single, costs=costs[code],
                                               chart="chart", validation="validation"), f"{i}.json")
            gathered = f9_collect.collect(dict(next=entries), Path(directory), "final")
            with self.assertRaises(ValueError):
                f9_collect.collect(dict(next=entries), Path(directory), "short")
        data = selection.summarize(entries, *gathered[:2])
        data.update(short=short, rounds=[], rejected=[], screen=[], families=1, interior=1)
        for r in data["ranking"]:
            r["convergence"] = f9_report.convergence(data, r["code"])
            self.assertEqual(r["convergence"]["hits"]["per_grade"], 18)
        self.assertIn("Review R01", f9_report.markdown(data))
        data["recommendations"] = selection.recommend([])
        targets = data["targets"]["grade0"]["orders"]["f9-044"]
        targets["uniform"]["screens"] = {"open_roundtrip": dict(passed=False, failures=4, tested=100,
                                                                   max_error=6.8e-8, tolerance=1.e-8)}
        text = f9_report.markdown(data)
        self.assertIn("Keep the current landmarks", text)
        self.assertIn("4 of 100 rows failed", text)

