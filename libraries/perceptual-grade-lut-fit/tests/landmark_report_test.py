"""Offline replay, frozen sensitivity and final selection contracts."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_html, control_landmarks as model, control_landmark_html as html,
    control_landmark_replay as replay, control_landmark_report as report, optimizer,
)
from tests.toning_example import build_report


class ReportTest(unittest.TestCase):
    def test_reference_uses_only_training(self):
        def fit(training, holdout):
            return {"winner": {"fit": {"loss": training}, "holdout": {"loss": holdout}}}

        fixed, free = model.FIXED.key, model.BASELINE.key
        report_data = {
            "targets": {
                "one": {"designs": {fixed: fit(1., 4.), free: fit(2., 3.)}},
                "two": {"designs": {fixed: fit(2., 1.), free: fit(1., 2.)}},
            },
            "ranking": [{"design": free}],
        }
        report._reference_check(report_data)
        self.assertEqual(report_data["reference_by_grade"], {"one": fixed, "two": free})
        self.assertEqual(report_data["ranking"][0]["reference_holdout_pct"],
                         {"grades": {"one": -25., "two": 0.}, "mean": -12.5})

    def test_summary(self):
        base = model.BASELINE
        candidate = replace(base, intervals=(1,))
        designs = [model.FIXED, base, replace(base, probe=True), candidate,
                   replace(candidate, omit=(model.SHADOW,)), replace(candidate, omit=(model.FIT,))]
        selection = {"rounds": {"bends": [base.key], "ablation": [candidate.key]}}
        with TemporaryDirectory() as path:
            result = build_report(Path(path), designs, model, report, selection, replay.diagnostics)
            json.dumps(result, allow_nan=False)
            self.assertEqual(len(list(Path(path).rglob("fitted.exr"))), len(designs))
            self.assertEqual(len(result["removals"]), 3)
            self.assertEqual(len(result["tone_moves"]), 6)
            for r in result["ranking"]:
                d = model.Design.read({k: result["designs"][r["design"]][k] for k in base.fields()})
                self.assertEqual(r["fit_variables"]["xyz"] - r["controls"]["xyz"], int(d.free))
                self.assertEqual(r["practical"], d.free and not d.probe)
                self.assertEqual(r["transition"]["ev0-rgc-5219"]["frozen_60_pct"], 0.)
                self.assertIn("sources", r["overlap"]["input_midtones_nits"])
                self.assertEqual(r["folds"], [])
            page = control_html.page(result, extra=html.explore(result))
            self.assertIn("Shadow Slope Transition", page)
            self.assertIn("Fitted source nits and actual mapping", page)
            self.assertIn("Chosen loss", page)
            self.assertIn("original-bend2", page)
            self.assertNotIn("adaptance", page.lower())

    def test_transition(self):
        d = model.BASELINE
        theta = d.reset.copy()
        theta[model.TRANSITION] = 35.
        theta[replay.density.SHOULDER] = [1., .3, -.6]
        scene = np.array([[.01, .05, .2], [.25, .01, .02], [.18, .18, .18], [.01, .01, .1]])
        weights = np.arange(1., 5.)
        mask = np.arange(4) % 2 == 0
        for mode in ("xyz", "aces"):
            _, ref = model.render(theta, scene, mode=mode, design=d)
            residual = np.full_like(ref, .01)
            colored = model.tint(model.incoming(theta, scene, d), theta, d)
            sweep = replay.transition_sweep(theta, colored, mode, residual, weights, {"fit": mask, "holdout": ~mask})
            for row in sweep:
                varied = theta.copy()
                varied[model.TRANSITION] = row["j"]
                _, coords = model.render(varied, scene, mode=mode, design=d)
                self.assertAlmostEqual(row["holdout"], optimizer.replay_loss(
                    (residual + coords - ref)[~mask], weights[~mask]), places=8)
            self.assertGreater(next(p["fit"] for p in sweep if p["j"] == 60.), .0003)
