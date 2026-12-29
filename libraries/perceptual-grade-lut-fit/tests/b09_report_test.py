"""Selected-fit gates and diagnostic-only B09 shortlisting."""
from unittest import TestCase

from color_tools.perceptual_grade_lut_fit import b09_decision as decision, b09_metrics, b09_report


def candidate(**fields):
    return dict(dict(reset=True, passed_fits=18, headroom=2., width=.1, curvature=20., pressure=0,
                     near=19, penalty=0., holdout=5., photo=5., worst=20., validation=400.), **fields)


class ReportTests(TestCase):
    def test_all_gates_and_no_validation_vote(self):
        self.assertEqual(decision.reasons(candidate()), [])
        for k, v in (("reset", False), ("passed_fits", 17), ("headroom", 1.999), ("width", .099),
                     ("curvature", 20.1), ("pressure", 1), ("holdout", 5.01), ("photo", 5.01), ("worst", 20.01)):
            with self.subTest(field=k):
                self.assertEqual(len(decision.reasons(candidate(**{k: v}))), 1)

    def test_diagnostics_cannot_win_and_confirmation_keeps_the_raw_parent(self):
        models = dict(a=candidate(pressure=1), b=candidate(pressure=2), c=candidate(pressure=3),
                      p=candidate(pressure=1, penalty=.001), q=candidate(pressure=0, penalty=.02, passed_fits=17),
                      ref=candidate(), peak=candidate())
        result = decision.rank(models, ("ref", "peak"))
        self.assertEqual(result["picks"], dict(raw=None, penalized=None))
        self.assertEqual(result["closest"], dict(raw="a", penalized="p"))
        entries = [dict(code=k, penalty=models[k]["penalty"], parent="c" if k in "pq" else k) for k in "abcpq"]
        shortlist = decision.confirmation(dict(chart="chart", budget=[2, 60], models=models,
                                               selection=dict(next=entries), **result))
        self.assertEqual({e["code"] for e in shortlist["next"]}, set("abcp"))
        models["p"]["pressure"] = 0
        self.assertEqual(decision.rank(models, ("ref", "peak"))["picks"]["penalized"], "p")

    def test_old_and_exact_hits_count_once(self):
        exact = dict(exact=True, blocked=False, old_exhausted=True, old_limit=True, status="exact",
                     problematic=True, near=True, repeat=False)
        near = dict(exact, exact=False, old_exhausted=False, status="near", problematic=False)
        cells = [exact, near, dict(exact, status="inactive"), dict(exact, status="neutral")]
        counts = b09_metrics.counts(cells)
        self.assertEqual(counts["problematic"], 1)
        self.assertEqual(counts["near_only"], 1)
        self.assertEqual(counts["active"], 2)

    def test_refuse_chart_budget_or_grade_mismatch(self):
        archive = dict(reference=b09_report.S3, budget=[2, 60], chart="a", validation_chart="b", targets={})
        for budget in ((2, 60), (4, 200)):
            with self.assertRaises(ValueError):
                b09_report.collect(dict(chart="a", next=[]), [{}, {}], archive, budget)

    def test_singular_linear_spread_must_be_rejected_before_publication(self):
        trial = dict(start=3, best_unit=[.5] * 9, feasibility=dict(passed=False))
        fit = dict(start=1, starts=[trial])
        targets = {"grade": dict(orders={"code": dict(photo=fit)})}
        self.assertEqual(list(b09_report.singular_spreads(targets)), [])
        trial["best_unit"][6] = 0.
        self.assertIn("yb_spread", next(b09_report.singular_spreads(targets)))
        fit["start"] = 3
        with self.assertRaises(ValueError):
            list(b09_report.singular_spreads(targets))

    def test_frozen_setting_ablation_must_use_the_same_budget_and_reference(self):
        metadata = dict(reference=b09_report.S3, budget=[2, 60], chart="a")
        data = dict(metadata, models={b09_report.S3: dict(effective_design={"seed": 3})})
        with self.assertRaises(ValueError):
            b09_report.attach_transport(data, dict(metadata, budget=[4, 200]))
        with self.assertRaises(ValueError):
            b09_report.attach_transport(data, dict(metadata, variants={"S3": dict(design={"seed": 2})}))
