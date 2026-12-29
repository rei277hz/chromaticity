"""B06 short budget, shared coordinates, separation of ranking and validation."""
from itertools import product
import json
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_search, b05_model, b06_model as model, b06_replay, b06_report as report,
    b06_screen as screen, b06_search as search, control_appearance as app,
)


class SearchTests(TestCase):
    def test_distinct_designs_and_shortlist(self):
        def mock(spec):
            d = screen.initial(b05_model.Design(12), spec)
            return dict(spec=spec, design=d.fields(), code=d.key, ratio=1., ratios=[1.] * 18,
                        limits=dict(pressure=0), sample=dict(iterations=30),
                        boundaries=screen.boundaries(d, expanded=True))

        specs = [s for group in screen.GROUPS for s in group]
        self.assertEqual(len(screen.GROUPS), 30)
        self.assertEqual(len(set(specs)), 36)
        singles = [mock(spec) for spec in specs]
        groups, pending = search.crossing(singles)
        self.assertEqual(len(set(pending)), 20)
        self.assertEqual(len(set(specs) & set(product(*groups))), 7)
        self.assertEqual(set(pending) | set(specs), set(specs) | set(product(*groups)))
        cross = [mock(s) for s in pending]
        shortlist = search.shortlist(singles, cross)
        self.assertEqual(len(shortlist["screen"]), 56)
        chosen = {d["code"] for d in shortlist["selected"]}
        self.assertIn(model.Design().key, chosen)
        self.assertEqual(len(chosen), 8)
        # The report rebuilds the shortlist from a JSON checkpoint, in rank order.
        archived = json.loads(json.dumps(shortlist))
        ranked = archived["screen"]
        recovered = search.shortlist([r for r in ranked if tuple(r["spec"]) in specs],
                                     [r for r in ranked if tuple(r["spec"]) in pending])
        self.assertEqual(recovered, archived)
        self.assertRaises(ValueError, search.crossing, singles[1:])
        self.assertRaises(ValueError, search.shortlist, singles, cross[:-1] + cross[:1])
        self.assertRaises(ValueError, search.shortlist, singles, cross + cross[:1])
        cross[0]["sample"]["iterations"] = 31
        self.assertRaises(ValueError, search.shortlist, singles, cross)

    def test_heights_are_independent_and_pivot_has_only_one_owner(self):
        for key in ("base", "pivot"):
            d = model.Design(regional_id="h12", appearance_id=key)
            domain = screen.Domain(d)
            self.assertEqual(len(domain.unit()), 15 - int(key == "pivot"))
            values, jac = domain.unpack(domain.unit())
            self.assertEqual(np.linalg.matrix_rank(jac), len(domain.unit()))
            self.assertEqual(d.mask("xyz")[-3], key == "pivot")
            self.assertEqual(bool(np.any(jac[10])), key != "pivot")
            self.assertEqual(d.gaps, (.01, .01, .01, .12))
            np.testing.assert_allclose(values, domain.base, atol=1.e-13)
            np.testing.assert_array_equal(jac[:-5, -5:], 0.)
            np.testing.assert_array_equal(jac[-5:, :-5], 0.)
            for corner in product((0., 1.), repeat=5):
                edge = domain.unpack(np.r_[domain.unit()[:-5], corner])[0]
                self.assertTrue(domain.valid(edge))
                self.assertEqual(screen.updated(d, edge).gaps, d.gaps)

    def test_starts_and_control_domains(self):
        self.assertEqual(model.BUDGET, (2, 60))
        prior = b05_model.Design(12)
        for mode in ("aces", "xyz"):
            old = b02_search.starts_for([prior], mode, starts=8)[:2]
            fresh = search.starts_for([model.Design()], mode, starts=2)
            for (_, i, a), (design, j, b) in zip(old, fresh, strict=True):
                self.assertEqual(i, j)
                np.testing.assert_allclose(a, b, atol=1.e-12)
                self.assertIsInstance(design, model.Design)
            for d in (model.Design(tone_id="no-mid"),
                      model.Design(tone_id="peak", regional_id="odds3", appearance_id="pivot"),
                      model.Design(tone_id="signed", appearance_id="strength-only")):
                self.assertTrue(b06_replay.check(d, d.reset, reset=True)["passed"])
                for _, _, z in search.starts_for([d], mode, starts=2):
                    np.testing.assert_array_equal(z[~d.mask(mode)], d.origin[~d.mask(mode)])
                    self.assertTrue(b06_replay.check(d, model.decode(z, d.mask(mode), d))["passed"])
                bad = d.reset.copy()
                bad[app.FOLLOW] = d.limit + 1.
                self.assertFalse(b06_replay.check(d, bad)["passed"])

    def test_only_holdout_and_eligible_fits_choose_winners(self):
        def row(change, pressure, count, passed=18):
            return dict(scores=dict(holdout=dict(joint_change_pct=change)), passed_fits=passed,
                        audit=dict(pressure=pressure, problematic=pressure, predictability=.9),
                        count=count, reset=dict(passed=True))

        rows = dict(failed=row(-30., 0, 6, 17), accurate=row(-3., 12, 14), ergonomic=row(5., 4, 13),
                    simple=row(.3, 5, 12), outside=row(5.00001, 0, 8))
        choices = report.ranking(rows)
        for key, code in (("best", "accurate"), ("ergonomic", "ergonomic"), ("simpler", "simple")):
            self.assertEqual(choices[key], code)
        rows["failed"]["scores"]["validation"] = dict(joint_change_pct=-90.)
        self.assertEqual(choices, report.ranking(rows))
