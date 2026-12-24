"""Cumulative qualification, conflict resolution and reuse across Tone implementations."""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import balance_combine as study


def replay(design, *, loss=1., work=100, implementation=None):
    fields = design.fields()
    code = design.key
    if implementation:
        fields.update(implementation=implementation, fit_key=code)
        code += "-" + implementation
    metric = dict(loss=loss, mean_delta_e=1., p95_delta_e=1.)
    fit = dict(passed=True, holdout=dict(photo=metric, uniform=metric))
    targets = {str(i): dict(mode="xyz" if i < 2 else "aces", values=dict(photo=fit, uniform=fit))
               for i in range(9)}
    units = {"cpu": work, "gpu": work}
    trace = dict(**units, setup=units, sensitivity={k: dict(half=work, double=work) for k in units})
    return dict(design=fields, code=code, costs=dict(display=trace, open=trace, inverse=trace),
                placement={"locations": fields["locations"]}, targets=targets,
                starts=8, max_iterations=250, chart="source")


def singles(parent, successes):
    prior = study.collect.merge([replay(study.exact.BASELINE)])
    prior["ranking"] = []
    for edits in [(), *study.exact.REDUCTIONS]:
        design = replace(parent, edits=edits)
        sliders, savings, loss = successes.get(edits, (69, 0., 7.))
        prior["ranking"].append(dict(
            code=design.key, fit_key=design.key, eligible=loss <= 5., passed=True, sliders=sliders,
            mean_savings_pct=savings, views={"cpu_open": {"within_budget": True, "limit_pct": 5.}},
            holdout={"joint_change_pct": loss, "worst_diagonal_grade_pct": loss}))
    return prior


class BalanceCombineTest(unittest.TestCase):
    def test_priority_rollback_and_independent_union(self):
        parent = study.exact.BASELINE
        a, b, c, d = "drop-exposure", "drop-shadow", "drop-follow", "comp-slope-zero"
        prior = singles(parent, {(a,): (59, 0., 3.), (b,): (65, 3., 1.),
                                 (c,): (65, 3., 2.), (d,): (65, 2., -4.)})
        calls = []

        def score(design):
            calls.append(set(design.edits))
            return replay(design, loss=1.06 if calls[-1] == {a, b} else 1.)

        out = study.combine(parent, prior, score)
        self.assertEqual(calls, [{a, b}, {a, c}, {a, c, d}, {a, b, c, d}])
        self.assertEqual(len(out["combinations"]), 4)
        history = out["history"]
        self.assertEqual(history["accepted"], sorted([a, c, d]))
        self.assertEqual(history["steps"][1]["reason"], "grade")
        self.assertTrue(history["union"]["eligible"])
        self.assertFalse(history["union"]["reused"])
        self.assertEqual(history["union"]["edits"], sorted([a, b, c, d]))

    def test_union_resolves_conflicts_and_reuses_a_failed_fit(self):
        parent = study.exact.BASELINE
        prior = singles(parent, {("threshold-only",): (64, 4., 1.), ("cmy-amount",): (64, 3., 1.),
                                 ("drop-shadow",): (65, 1., 1.)})
        out = study.combine(parent, prior, lambda design: replay(design, work=106))
        self.assertEqual(len(out["combinations"]), 1)
        history = out["history"]
        self.assertEqual(history["accepted"], ["threshold-only"])
        self.assertIn("incompatible", history["steps"][1]["reason"])
        self.assertEqual(history["union"]["edits"], ["drop-shadow", "threshold-only"])
        self.assertTrue(history["union"]["reused"])
        self.assertEqual(history["union"]["reason"], "work")

    def test_already_fitted_pair_never_runs_again(self):
        parent = study.exact.BASELINE
        a, b = "drop-midpoint-density", "drop-midpoint-hue"
        for success in (True, False):
            prior = singles(parent, {(a,): (60, 0., 1.), (b,): (60, 2., 1.),
                                     (a, b): (54, 2., 1. if success else 6.)})
            out = study.combine(parent, prior, lambda _: self.fail("Duplicate fit"))
            self.assertEqual(out["combinations"], [])
            self.assertEqual(out["history"]["accepted"], [a, b] if success else [b])
            self.assertEqual(out["history"]["union"]["eligible"], success)

    def test_integrated_variants_share_a_fit_and_use_a_qualifying_implementation(self):
        parent = study.integrated.Design()
        prior = singles(parent, {("drop-shadow",): (65, 3., 1.), ("drop-follow",): (65, 2., 2.)})
        first = next(r for r in prior["ranking"] if r["eligible"])
        prior["ranking"].insert(0, dict(first, eligible=False, passed=False, mean_savings_pct=20.))

        def score(design):
            self.assertIsInstance(design, study.integrated.Design)
            return {"variants": [replay(design, implementation="paired-table", work=90, loss=1.06),
                                 replay(design, implementation="inverse-table", work=101)]}

        out = study.combine(parent, prior, score)
        self.assertEqual(len(out["combinations"]), 1)
        self.assertEqual(len(out["combinations"][0]["variants"]), 2)
        self.assertEqual(out["history"]["accepted"], ["drop-follow", "drop-shadow"])
        self.assertTrue(out["history"]["union"]["code"].endswith("-inverse-table"))
        self.assertTrue(out["history"]["union"]["reused"])

    def test_no_eligible_reduction_and_missing_trials(self):
        parent = study.exact.BASELINE
        prior = singles(parent, {})
        out = study.combine(parent, prior, lambda _: self.fail("No eligible reductions"))
        self.assertEqual(out["history"]["steps"], [])
        self.assertIsNone(out["history"]["union"])
        prior["ranking"].pop()
        with self.assertRaisesRegex(ValueError, "all of its individual"):
            study.combine(parent, prior, lambda _: self.fail("Incomplete input"))

    def test_trials_have_matched_budget_and_temporary_lifetime(self):
        inputs = [(f"{i}.exr", "xyz" if i < 2 else "aces", "profile") for i in range(9)]
        args = argparse.Namespace(input=inputs)
        self.assertEqual(study._workers(inputs, 64), [4] * 2 + [8] * 7)
        self.assertEqual(sum(study._workers(inputs, 63)), 63)
        for backend, scorer in ((study.exact, study.balance_replay), (study.integrated, study.balance_lookup)):
            design = backend.Design(edits=("drop-shadow", "drop-follow"))

            def read_trials(options, initial):
                self.assertIsNone(options.validation)
                self.assertEqual(initial, design)
                for grade, mode, _ in inputs:
                    trial = study.run.read(options.trials / (Path(grade).stem + ".json"))
                    self.assertEqual((trial["mode"], trial["starts"], trial["limit"]), (mode, 8, 250))
                    self.assertEqual(trial["design"], design.fields())
                return options.trials

            with (patch.object(study.warp_fit.search, "tasks"),
                  patch.object(study.run, "inputs", return_value=({},)),
                  patch.object(study.warp_fit, "fit", return_value={}) as fit,
                  patch.object(scorer, "score", side_effect=read_trials)):
                trials = study.measure(args, SimpleNamespace(digest="source"), design, 4)
                self.assertFalse(trials.exists())
                self.assertEqual(fit.call_count, 9)
                for call in fit.call_args_list:
                    self.assertEqual(call.args[3:], (1, 8, 250))
                    self.assertIs(call.kwargs["model"], backend)
