"""Matched starts and isolation of the slope-only experiment."""
import unittest
from types import SimpleNamespace

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_toning_search, f9_model, f9_transition as study, f9_transition_report as report,
    f9_transition_run as runner, warp_cost,
)


class TransitionReportTest(unittest.TestCase):
    def test_starts_match_when_only_the_slope_axis_moves(self):
        for mode in ("xyz", "aces"):
            control, moved = (control_toning_search.tasks([d], mode, starts=32)
                              for d in (f9_model.BASELINE, study.design_at(50.)))
            for (_, i, a), (_, j, b) in zip(control, moved, strict=True):
                self.assertEqual(i, j)
                np.testing.assert_allclose(a, b, atol=1.e-14)

    def test_highlight_weight_and_mask(self):
        source = SimpleNamespace(pixels=np.array([[0., j, 0.] for j in (.99, 1., 1.3, 1.1)]))
        result = runner.highlights(source, np.ones((4, 3)), np.array([True, True, True, False]),
                                   np.array([2., 3., 5., 7.]))
        self.assertEqual(result["pixels"], 2)
        self.assertAlmostEqual(result["share"], .8)
        self.assertAlmostEqual(result["loss"], 3.)
        self.assertAlmostEqual(result["contribution"], 2.4)

    def test_full_scores(self):
        jobs = []
        cost = warp_cost.combine({"stage": dict(counts={"arithmetic": 100}, setup={"counts": {}})})
        for kind in (report.REFERENCE, *study.axis.KINDS):
            a = 70.
            if kind == "bridge6":
                jobs.append(dict(placement=dict(kind=kind, reason="Boundary", best=dict(a=100.)), result=None))
                continue
            placement = None if kind == report.REFERENCE else dict(kind=kind, reason=None, rounded=a,
                                                                   neighbors=[dict(a=k) for k in (65., 70., 75.)])
            value = .99 if kind == "smooth" else 1.
            scores = {w: dict(loss=value, mean_delta_e=1., p95_delta_e=2.) for w in ("photo", "uniform")}
            cell = dict(holdout=scores, validation=scores, validation_regions=dict(loss=value), passed=True)
            targets = {str(i): dict(mode="xyz" if i < 2 else "aces", values=dict(photo=cell, uniform=cell))
                       for i in range(9)}
            result = dict(targets=targets, chart="chart", validation_chart="validation",
                          design=study.design_at(a).fields(), response={"50": .5, "100": .9, "200": .98},
                          costs=dict.fromkeys(("display", "open", "inverse"), cost))
            jobs.append(dict(placement=placement, result=result))
        data = report.summarize(jobs)
        self.assertEqual(data["ranking"][0]["code"], "smooth")
        self.assertEqual(data["leaders"], dict(holdout="smooth", validation="smooth"))
        self.assertAlmostEqual(data["ranking"][0]["highlight_change_pct"], -1.)
        self.assertIn("Excluded bridge6", report.table(data))
        jobs[1]["placement"]["neighbors"].pop()
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            report.summarize(jobs)

