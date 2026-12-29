"""Matched start and effective crossover accounting in the B08 replay report."""
import json
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_validation, alt_order_run as run, b06_report, b08_layout as layout,
    b08_metrics as report, b08_model as model,
)


def _fixture(d, budget):
    count, steps = budget
    theta = d.reset.copy()
    theta[-1] = .9
    levels = np.asarray(d.effective_levels(theta)).tolist()
    reset = dict(passed=True, profile=dict(effective_levels=list(d.saturation)))
    names = [d.names()[i] for i in model.controls(d)]
    cell = dict(rms=.03, strength=.2, inactive=False, predictability=.8,
                overlap=dict(control=None, amount=0.),
                pairs={name: dict(overlap=.1) for name in names})
    controls = {name: dict(unit=.5, value=0., scope="appearance", status="interior",
                           exact=False, near=False, constrained=False, old_limit=False,
                           nominal_near=False, effective_near=False, strength=.2,
                           problematic=False, reset=cell, fitted=cell) for name in names}
    audit = dict(controls=controls, starts=[dict(start=i, controls=controls, feasible=True)
                                         for i in range(count)])
    trials = [dict(start=i, iterations=steps - i, feasibility=dict(passed=True)) for i in range(count)]
    half = dict(max_curvature=2., curvature_v=.5, curvature_guide=0, max_second_derivative=3.,
                second_derivative_v=.5, second_derivative_guide=0)
    profile = dict(passed=True, tone_inflections=[0] * 4, smooth=True, halves=[half] * 4,
                   effective_levels=levels)
    targets = {}
    for i in range(9):
        mode = "aces" if i < 7 else "xyz"
        checks = [*a02_validation.STAGES, "color"] + (["output"] if mode == "aces" else [])
        screens = {name: dict(passed=True, tolerance=.01, failures=0, tested=10,
                              analytic_outside_tone=True, max_error=0.) for name in checks}

        def order(candidate):
            def step(j):
                return dict(start=j, holdout=(1. + .01 * (j + 1)) if candidate else 1.)
            sensitivity = dict(omit=[step((j + 1) % count) for j in range(count)])
            if count == 4:
                sensitivity["single"] = [step(j) for j in range(count)]
            scores = {w: dict(loss=.96 if candidate else 1., mean_delta_e=1., p95_delta_e=2.)
                      for w in run.OBJECTIVES}
            fit = dict(passed=True, settings=dict(tonal_crossover=.9), starts=trials, start=0,
                       unconstrained_start=0, reset_feasibility=dict(passed=True), screens=screens,
                       profile=profile, diagnostics=dict(passed=True), audit=audit, sensitivity=sensitivity,
                       fit=scores, holdout=scores, validation=scores)
            return {w: fit for w in run.OBJECTIVES}

        orders = {key: order(False) for key in (b06_report.A02, b06_report.B04, "reference")}
        orders[d.key] = order(True)
        targets[str(i)] = dict(mode=mode, orders=orders)
    return d.key, d, reset, targets, "reference", budget


class MetricTests(TestCase):
    def test_matched_starts_and_displaced_half_peaks(self):
        d = model.Design(crossover=True, ending="peak", centered=True, full_span=True,
                         saturation=(.05, .25, .5, .75, 1.))
        for starts in (2, 4):
            item = report.metrics(*_fixture(d, model.budget(starts)))
            self.assertEqual(item["passed_fits"], 18)
            self.assertEqual(item["at_cap"], 18)
            self.assertEqual(item["constants"], 14)
            self.assertEqual(item["effective_design"], d.fields())
            self.assertEqual(item["audit"]["starts"]["count"], 18 * starts)
            self.assertAlmostEqual(item["scores"]["holdout"]["joint_change_pct"], -4.)
            np.testing.assert_allclose(item["single_start_pct"], np.arange(1, starts + 1))
            np.testing.assert_allclose(item["omission_pct"], np.roll(np.arange(1, starts + 1), -1))
            standard = item["standardized"]
            theta = d.reset.copy()
            theta[-1] = .9
            peaks = layout.peaks([d.saturation, np.asarray(d.effective_levels(theta))])
            np.testing.assert_allclose(standard["reset"], peaks[0])
            np.testing.assert_allclose([r["max_curvature"] for r in standard["halves"]], peaks.max(axis=0))
            self.assertAlmostEqual(standard["max_curvature"], peaks.max())
            self.assertGreater(standard["max_curvature"], peaks[0].max())
            self.assertIsNone(standard["halves"][0]["curvature_grade"])
            self.assertEqual(standard["halves"][-1]["curvature_grade"], "0")
            json.dumps(item, allow_nan=False)

    def test_reject_mismatched_budgets_profiles_or_sensitivity(self):
        d = model.Design(crossover=True)
        args = _fixture(d, model.budget(4))
        self.assertRaises(ValueError, report.metrics, *args[:-1], model.budget(2))
        fit = args[3]["0"]["orders"][d.key]["photo"]
        fit["settings"]["tonal_crossover"] = 0.
        self.assertRaises(ValueError, report.metrics, *args)
        fit["settings"]["tonal_crossover"] = .9
        fit["sensitivity"]["single"][0]["start"] = 1
        self.assertRaises(ValueError, report.metrics, *args)
