"""Training-only B08 selection, matched starts and gates for pre-rounding."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b06_report, b06_search, b08_decision as decision, b08_layout, b08_model as model, b08_screen as screen,
    b08_report, b08_search as search, b08_shadow,
)
from color_tools.perceptual_grade_lut_fit.a02_highlights import A02_1000, CODE as A02


def _item(ending="peak", change=0.):
    regional = dict(exact=4, near=8, starts_exact=8, repeats=2, old_limit=4, other_flags=20)
    shadow = dict(exact=2, near=4, starts_exact=4, repeats=1, strength=6., overlap=.8)
    return dict(reset=dict(passed=True), passed_fits=18, effective_design=dict(ending=ending, crossover=False),
                audit=dict(pressure=25, regional=regional, shadow=shadow, predictability=.8),
                geometry=dict(bounds=[], peak=20., plateau=0. if ending == "peak" else .05, min_outer=.08),
                fitted=dict(max_curvature=19.), standardized=dict(max_curvature=20.), headroom=2.,
                scores=dict(holdout=dict(joint_change_pct=change), validation=dict(joint_change_pct=-50.)),
                count=13, constants=15)


def _row(d):
    return dict(initial=d.fields(), code=d.key, design=d.fields(), chart="train", ratio=1., ratios=[1.] * 18,
                sample=dict(iterations=30), proxy=dict(exact=0, near=0, headroom=2., curvature=20.),
                boundaries=b08_layout.boundaries(d, expanded=True))


class SearchTests(TestCase):
    def test_a02_confirmation_requires_a_matched_refit_and_preserves_the_short_archive(self):
        def pair(starts):
            return {w: dict(starts=[dict(start=i, iterations=model.budget(starts)[1]) for i in range(starts)])
                    for w in ("photo", "uniform")}

        labels = dict(mode="aces", validation_retained=100, validation_sha256="grade")
        charts = dict(chart="train", validation_chart="independent")
        old = dict(**labels, orders={A02: pair(2), b06_report.B04: {}})
        archive = dict(**charts, targets=dict(g=old))
        budget = model.budget(4)
        new = dict(**labels, values=pair(4))
        replay = dict(**charts, code=A02, design=A02_1000.fields(), targets=dict(g=new), budget=list(budget))
        compare = b08_report._references
        self.assertEqual(compare(archive, budget, replay)["g"]["orders"][A02], pair(4))
        self.assertEqual(compare(archive, model.budget(2), None)["g"]["orders"][A02], pair(2))
        for wrong in (None, dict(replay, budget=model.budget(2)), dict(replay, chart="other"),
                      dict(replay, targets=dict(g=dict(new, validation_sha256="other"))),
                      dict(replay, targets=dict(g=dict(new, values=pair(2))))):
            self.assertRaises(ValueError, compare, archive, budget, wrong)
        new["values"]["photo"]["starts"][0]["iterations"] += 1
        self.assertRaises(ValueError, compare, archive, budget, replay)

    def test_shadow_diagnostic_changes_only_the_intended_coordinate(self):
        ref = model.Design(seed=3)
        candidate = next(d for d in screen.initial(ref) if d.key == b08_shadow.CHALLENGER)
        models = {d.key: dict(effective_design=d.fields()) for d in (ref, candidate)}
        data = dict(short=dict(models=models), reference=ref.key, chart="matched")
        probes = []
        for i in range(4):
            d = b08_shadow.variant(ref, candidate, i)
            base = candidate if i >= 2 else ref
            self.assertEqual(replace(d, locations=base.locations), base)
            self.assertEqual(d.locations[1:], base.locations[1:])
            self.assertEqual(d.locations[0], (ref, candidate)[i % 2].locations[0])
            starts = b08_shadow.initial(d, "aces", ref.origin)
            active = d.mask("aces")
            original, _, shifted, _ = (np.asarray(model.decode(z, active, d)) for _, _, z in starts)
            self.assertAlmostEqual(shifted[9], 1.)
            np.testing.assert_allclose(np.delete(shifted, 9), np.delete(original, 9), atol=1.e-10)
            probes.append(dict(grade=b08_shadow.GRADE, chart="matched", design=d.fields(), base=d.key,
                               rows=dict.fromkeys(("local_0", "local_1", "one_nit", "transfer"))))
        self.assertEqual(b08_report.shadow_probe(probes, data), probes)
        self.assertRaises(ValueError, b08_report.shadow_probe, probes[:3], data)
        self.assertRaises(ValueError, b08_report.shadow_probe, probes[::-1], data)

    def test_shortlist_covers_each_endpoint_without_replacing_the_reference(self):
        prior = model.Design(seed=3)
        rows = [_row(d) for d in screen.initial(prior)]
        finalists = search.shortlist(rows, prior)
        self.assertEqual(len(finalists["selected"]), screen.FINALISTS)
        for end in ("peak", "plateau"):
            designs = [r["design"] for r in finalists["selected"] if r["design"]["ending"] == end]
            self.assertEqual(len(designs), 6)
            for key in ("full_span", "centered", "crossover"):
                self.assertEqual({r[key] for r in designs}, {True, False})
        placed = [dict(r, iterations=40) for r in finalists["selected"]]
        batch = search.selection(finalists, placed)
        self.assertEqual(batch["next"][0]["design"], prior.fields())
        self.assertRaises(ValueError, search.selection, finalists, placed[::-1])
        self.assertRaises(ValueError, search.shortlist, rows[:-1], prior)
        self.assertRaises(ValueError, search.shortlist, [rows[0], *rows[:-1]], prior)
        rows[0]["boundaries"].append("wrong")
        self.assertRaises(ValueError, search.shortlist, rows, prior)

    def test_matched_budget_extension_preserves_both_original_starts(self):
        for mode in ("aces", "xyz"):
            for d in (model.Design(), model.Design(odds=(True, False), crossover=True)):
                short = b06_search.starts_for([d], mode, starts=2)
                full = b06_search.starts_for([d], mode, starts=4)
                self.assertEqual([r[1] for r in full], list(range(4)))
                for (_, _, a), (_, _, b) in zip(short, full[:2], strict=True):
                    np.testing.assert_array_equal(a, b)
                for _, _, z in full:
                    self.assertTrue(np.all((0. <= z) & (z <= 1.)))
                    self.assertTrue(d.certified(d.warp_values(z)))

    def test_check_geometry_on_the_whole_crossover_slider(self):
        d = model.Design(ending="peak", full_span=True, crossover=True, saturation=(.1, .42, .64, .87, 1.))
        g = decision.geometry(d)
        self.assertGreater(g["peak"], b08_layout.peaks(d.saturation).max())
        self.assertGreaterEqual(g["min_width"], .05 - 1.e-12)
        self.assertLess(g["min_outer"], .08)
        self.assertFalse(g["bounds"])

    def test_eligibility_is_inclusive_but_rejects_shifted_limits_and_geometric_corners(self):
        ref, good = _item("legacy"), _item(change=5.)
        self.assertEqual(decision.reasons(good, ref, 2), [])
        for key, field, value in (
                ("geometry", "bounds", ["shadow_geometry_1"]), ("geometry", "plateau", .001),
                ("geometry", "peak", 20.01), ("geometry", "min_outer", .079),
                ("fitted", "max_curvature", 21.), ("audit", "pressure", 26),
                ("regional", "near", 9), ("regional", "repeats", 3), ("regional", "other_flags", 23),
                ("shadow", "strength", 1.), ("shadow", "overlap", .901)):
            item = deepcopy(good)
            (item if key in item else item["audit"])[key][field] = value
            self.assertTrue(decision.reasons(item, ref, 2), field)
        good["effective_design"]["crossover"] = True
        good["audit"]["regional"].update(crossover_active=0, crossover_strength=None, crossover_overlap=None)
        self.assertIn("inactive, redundant or weak crossover", decision.reasons(good, ref, 2))

    def test_confirmation_can_diagnose_near_misses_but_cannot_promote_one(self):
        models = dict(ref=_item("legacy"), a=_item("plateau", 10.), b=_item(change=11.), c=_item(change=12.))
        verdict = decision.ranking(models, "ref", 2)
        self.assertFalse(any(verdict["picks"].values()))
        short = dict(verdict, models=models, reference="ref", budget=[2, 60], chart="frozen")
        confirm = decision.confirmation(short)
        self.assertEqual([r["code"] for r in confirm["next"]], ["ref", "b", "a", "c"])
        models["b"]["scores"]["holdout"]["joint_change_pct"] = 1.
        models["b"]["scores"]["validation"]["joint_change_pct"] = 90.
        self.assertEqual(decision.ranking(models, "ref", 2)["picks"]["best"], "b")
