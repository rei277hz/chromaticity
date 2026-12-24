"""A02 placement, direct rounding, frozen trial slots and same-grid comparisons."""
from dataclasses import replace
from unittest import TestCase, mock

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_model as study, a02_place, a02_portfolio as portfolio, a02_round, alt_tone,
    f9_fit, f9_layout as layout, f9_model as model, f9_selection,
)


def _job(code, d):
    placement = dict(locations=list(d.locations), shapes=list(d.shapes), expanded=False, boundaries=[])
    trial = dict(design=d.fields(), neighbors=[dict(index=i, lower=1., upper=1.) for i in layout.independent(d)],
                 ratio=.98)
    return dict(name=code, placement=placement, nearest=trial, best=trial, placements=[], rejected=[])


def _jobs():
    return [_job(c, study.family(c)) for c in study.FAMILIES] + [_job("A02", study.A02), _job("R01", study.R01)]


def _freeze(jobs):
    def scores(_, code, reference, part):
        if part != "holdout" or reference != "f9-044":
            raise AssertionError("Expected matched 256 holdout scores")
        change = -2. if code.endswith("-nearest") else -1.
        return dict(joint_change_pct=change, worst_diagonal_grade_pct=1.)

    search = portfolio.shortlist(jobs)
    with mock.patch.object(portfolio.warp_report, "_scores", side_effect=scores), \
            mock.patch.object(f9_selection, "work", return_value={"cpu": dict(savings_pct=0.)}):
        return portfolio.finalists(search, {}, {}, "chart")


class A02PortfolioTest(TestCase):
    def test_layouts_and_tangent_range(self):
        self.assertEqual(len(f9_fit.experiments()), 41)
        self.assertEqual(len(set(map(study.family, study.FAMILIES))), 6)
        with self.assertRaises(ValueError):
            model.Design(ranges=("tangent", "tangent-3"))
        for code in study.FAMILIES:
            d = study.family(code)
            self.assertEqual(d.locations, study.A02.locations)
            self.assertEqual(len(layout.independent(d)), 7 if code[-2] == "S" else 8)
            self.assertEqual(layout.boundaries(d), [])
            for i in layout.independent(d):
                self.assertNotIn(None, layout.neighbors(d, i))
            for mode, count in (("xyz", 62), ("aces", 66)):
                self.assertEqual(d.mask(mode).sum(), count)
                for unit in (0., .5, 1.):
                    z = d.origin.copy()
                    z[alt_tone.FIT] = unit
                    theta = model.decode(z, d.mask(mode), d)
                    self.assertAlmostEqual(float(theta[alt_tone.FIT]), (2 * unit - 1) * int(code[-1]))
                    self.assertAlmostEqual(float(theta[0]), 0.)
                start = model.remap(study.A02.origin, study.A02, d)
                np.testing.assert_allclose(start, d.origin, atol=1.e-12)

    def test_refinement_rejects_a_better_boundary_fit(self):
        code = "A02-I4"
        d = study.family(code)
        seeds = [dict(family=code, indices=[i, i + 4],
                      trials=[dict(placement=dict(seed=j, ratio=10 - j)) for j in (i, i + 4)]) for i in range(4)]

        def refined(i, grid):
            placement = dict(seed=i, name=code, ratio=10 - i, expanded=False, boundaries=layout.boundaries(grid))
            return dict(family=code, indices=[i], trials=[dict(design=grid.fields(), placement=placement)])

        hard = replace(d, locations=(*d.locations[:5], 100., *d.locations[6:]))
        jobs = [refined(7, hard), refined(6, d)]
        winner, rejected = a02_round.refined(code, seeds, jobs)
        self.assertEqual(winner["placement"]["seed"], 6)
        self.assertEqual(rejected[0]["boundaries"], ["shadow_transition"])
        self.assertIsNone(a02_round.refined(code, seeds, [jobs[0], refined(6, hard)])[0])
        with self.assertRaises(ValueError):
            a02_round.refined(code, seeds, jobs[::-1])
        with self.assertRaises(ValueError):
            a02_place.seeds(seeds[:-1], code)

    def test_coincident_grid_keeps_independently_optimized_role(self):
        jobs = _jobs()
        self.assertEqual(len(portfolio.shortlist(jobs)["next"]), 7)
        frozen = _freeze(jobs)
        entries = frozen["next"]
        self.assertEqual(len(entries), 8)
        self.assertEqual(frozen["aliases"]["A02-S4"], "A02")
        self.assertEqual([portfolio._design(r) for r in entries[:5]], list(portfolio.fixed_designs()))
        self.assertEqual([r["kind"] for r in entries[:5]],
                         ["benchmark", "benchmark", "incumbent", "variant", "variant"])
        self.assertEqual(len({portfolio._design(r) for r in entries}), len(entries))

    def test_narrower_grid_only_competes_when_shortlisted(self):
        jobs = _jobs()
        jobs[0].update(best=None, nearest=None)
        d = study.family("A02-S3")
        other = replace(d, locations=(*d.locations[:5], 85., *d.locations[6:]))
        jobs[1]["nearest"] = _job("A02-S3", other)["nearest"]
        frozen = _freeze(jobs)
        rows = {r["code"]: r for r in frozen["next"]}
        self.assertNotIn("A02-S2", frozen["aliases"])
        self.assertEqual(rows["A02-S3"]["role"], "Nearest")
        self.assertEqual(portfolio._design(rows["A02-S3"]), other)
        for code, parent in (("A02-at-2", "A02"), ("A02-at-3", "A02"), ("A02-S3-at-2", "A02-S3")):
            self.assertEqual(rows[code]["kind"], "control")
            self.assertEqual(rows[code]["grid_parent"], parent)
            self.assertEqual(portfolio._design(rows[code]),
                             study.with_limit(portfolio._design(rows[parent]), int(code[-1])))

    def test_maximum_trial_counts(self):
        jobs = _jobs()
        for i, code in enumerate(study.FAMILIES):
            d = study.family(code)
            nearest = replace(d, locations=(*d.locations[:5], 60. + 5. * (i % 3), *d.locations[6:]))
            jobs[i]["nearest"] = _job(code, nearest)["nearest"]
        self.assertEqual(len(portfolio.shortlist(jobs)["next"]), 13)
        frozen = _freeze(jobs)
        self.assertEqual(len(frozen["next"]), 17)
        self.assertEqual(len(frozen["aliases"]), 6)
        self.assertEqual(len({portfolio._design(r) for r in frozen["next"]}), 17)
        jobs[0]["nearest"]["neighbors"].pop()
        with self.assertRaisesRegex(ValueError, "Unsupported rounded grid"):
            portfolio.shortlist(jobs)
