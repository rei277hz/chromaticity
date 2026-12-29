"""B07 joint gates and the separation of training, holdout and validation."""
from copy import deepcopy
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b06_replay, b06_search, b07_model as model, b07_report as report, b07_screen, b07_search as search,
)


def _item(law="detail", pressure=32, overlap=.75, loss=2.):
    count = 2 if law in model.PAIRS else int(law != "off")
    controls = {str(i): {} for i in range(count)}
    s = dict(exact=2, near=4, starts_exact=4, repeats=1, other_flags=pressure - 2,
             strength=2.5 if law != "current" else 10., overlap=overlap, mutual=.8 if count == 2 else 0.,
             per_control=controls)
    return dict(reset=dict(passed=True), passed_fits=18, effective_design=dict(shadow_id=law),
                audit=dict(shadow=s, pressure=pressure, predictability=.8),
                scores=dict(holdout=dict(joint_change_pct=loss), validation=dict(joint_change_pct=0.)))


class BudgetTests(TestCase):
    def test_endpoints_are_inclusive_and_pair_has_only_one_budget(self):
        item = _item("double", overlap=.9, loss=10.)
        item["audit"]["shadow"].update(mutual=.9, other_flags=34)
        self.assertEqual(report.reasons(item, 2.5), [])
        for field, bad in dict(exact=3, near=5, starts_exact=5, repeats=2, other_flags=35, strength=2.4999,
                               overlap=.900001, mutual=.900001).items():
            case = deepcopy(item)
            case["audit"]["shadow"][field] = bad
            self.assertEqual(len(report.reasons(case, 2.5)), 1, field)
        item["audit"]["pressure"] = 44
        item["passed_fits"] = 17
        item["reset"]["passed"] = False
        item["scores"]["holdout"]["joint_change_pct"] = 10.0001
        self.assertEqual(len(report.reasons(item, 2.5)), 4)

    def test_ranking_excludes_diagnostics_weak_and_failed_candidates(self):
        items = dict(archive=_item("current", loss=0.), baseline=_item("current", loss=-8.),
                     removed=_item("off", pressure=20, loss=-10.), weak=_item(pressure=22, loss=-9.),
                     accurate=_item("double", loss=-4.), simple=_item(pressure=31),
                     ergonomic=_item("brightness", pressure=29))
        items["weak"]["audit"]["shadow"]["strength"] = .1
        result = report.ranking(items, "archive")
        self.assertEqual(result["best"], "accurate")
        self.assertEqual(result["simpler"], "simple")
        self.assertEqual(result["ergonomic"], "ergonomic")
        for i, m in enumerate(items.values()):
            m["scores"]["validation"]["joint_change_pct"] = (i - 3) * -100.
        self.assertEqual(report.ranking(items, "archive"), result)
        for m in items.values():
            m["audit"]["shadow"]["near"] = 5
        result = report.ranking(items, "archive")
        for key in ("best", "simpler", "ergonomic"):
            self.assertIsNone(result[key])

    def test_pressure_precedes_independence_then_predictability_then_size(self):
        cases = dict(ref=_item("current"), two=_item("double", overlap=.5), one=_item(overlap=.8))
        self.assertEqual(report.ranking(cases, "ref")["ergonomic"], "one")
        cases["two"]["audit"]["predictability"] += .01
        self.assertEqual(report.ranking(cases, "ref")["ergonomic"], "two")
        cases["one"]["audit"]["shadow"]["overlap"] -= .1
        self.assertEqual(report.ranking(cases, "ref")["ergonomic"], "one")
        cases["two"]["audit"]["pressure"] -= 1
        self.assertEqual(report.ranking(cases, "ref")["ergonomic"], "two")


class SearchTests(TestCase):
    def test_consistent_matched_starts_and_two_control_replay_bounds(self):
        designs = list(b07_screen.initial(model.Design()))
        for mode in ("xyz", "aces"):
            reference = b06_search.starts_for([designs[0]], mode, starts=2)
            for i in (1, 2, 4, 12, 20, 28, 36):
                d = designs[i]
                jobs = b06_search.starts_for([d], mode, starts=2)
                for (_, start, unit), (_, original, previous) in zip(jobs, reference, strict=True):
                    self.assertEqual(start, original)
                    np.testing.assert_allclose(unit[d.mask(mode)], previous[d.mask(mode)])
                    self.assertEqual(unit[-1], .5)
                if d.shadow_id in model.PAIRS:
                    z = d.origin.copy()
                    z[-1] = 1.
                    theta = model.decode(z, d.mask(mode), d)
                    self.assertTrue(b06_replay.check(d, theta, model=model)["passed"])
                    self.assertFalse(b06_replay.check(d, theta.at[-1].add(1.e-4), model=model)["passed"])

    def test_training_only_screen_and_placement_integrity(self):
        rows = []
        for d in b07_screen.initial(model.Design()):
            s = dict(exact=0, near=0, overlap=.8, mutual=0., strength=.2 if d.shadow_id == "split" else 8.)
            rows.append(dict(code=d.key, chart="x", design=d.fields(), initial=d.fields(),
                             boundaries=model.boundaries(d, expanded=True), ratio=1.2, ratios=[1.2] * 18,
                             limits=dict(pressure=31, shadow=s), sample=dict(iterations=30)))
        shortlist = search.shortlist(rows)
        selected = shortlist["selected"]
        self.assertEqual(len(selected), 10)
        self.assertEqual({r["design"]["shadow_id"] for r in selected}, set(model.BOUNDS) - {"split"})
        fitted = [dict(r, iterations=40) for r in selected]
        self.assertEqual(len(search.selection(shortlist, fitted)["next"]), 10)
        self.assertRaises(ValueError, search.selection, shortlist, fitted[::-1])
        self.assertRaises(ValueError, search.shortlist, rows[:-1] + [rows[0]])
        rows[-1]["sample"]["iterations"] += 1
        self.assertRaises(ValueError, search.shortlist, rows)
