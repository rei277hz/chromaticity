"""Regression tests for the paired fractional-code quality gate."""

import unittest
from copy import deepcopy
from dataclasses import asdict
from dataclasses import replace
import hashlib
import json

import numpy as np

from tools.perceptual_grade.adaptance_quality import admission, baseline, policy
from tools.perceptual_grade.reports import cases, full_cases
from tools.perceptual_grade.reports.hdr_metrics import CODE_MAX, DISPLAY, VIEW


class IdentityDisplay:
    def codes(self, rgb, space):
        return np.array(rgb, copy=True)


class PolicyTests(unittest.TestCase):
    def compare(self, movement, **changes):
        reference = np.array([[4., 5., 6.]])
        expected = dict(rgb=reference, well_conditioned=np.array([True]), valid=np.array([True]),
                        margin=np.array([1.]), to_scene=np.eye(3))
        rgba = np.column_stack((reference, [.5]))
        baseline = dict(rgb=reference + 2., valid=np.array([1.]), margin=np.array([1.]),
                        alpha=rgba[:, 3], saturated=np.array([0.]))
        candidate = dict(baseline, rgb=reference + 2. + movement)
        candidate.update(changes)
        return policy.compare_outputs(IdentityDisplay(), rgba, expected, baseline,
                                      candidate, "Linear Rec.2020")

    def test_signed_worsening_limit_includes_one_fractional_code(self):
        exact = self.compare(1.)
        self.assertTrue(exact['passed'])
        self.assertFalse(exact['scene_linear_diagnostic']['candidate']['passed'])
        self.assertEqual(exact['hdr']['candidate']['worsening']['max'], 1.)
        self.assertFalse(self.compare(1.0001)['passed'])
        self.assertTrue(self.compare(-1.5)['passed'])

    def test_large_improvements_do_not_count_as_worsening(self):
        self.assertTrue(self.compare(-2.5)['passed'])

    def test_unmodified_hdr_result_cannot_hide_changed_semantics(self):
        for field, value in (('alpha', .25), ('saturated', 1.), ('valid', 0.)):
            with self.subTest(field=field):
                result = self.compare(0., **{field: np.array([value])})
                self.assertFalse(result['passed'])
                self.assertFalse(result['safety_passed'])
        self.assertFalse(self.compare(0., rgb=np.array([[1026., 3., 1.]]))['safety_passed'])

    def test_nonfinite_cannot_pass_a_comparison(self):
        result = self.compare(0., margin=np.array([np.nan]))
        self.assertFalse(result['passed'])
        self.assertFalse(result['safety']['finite'])
        self.assertIsNone(result['hdr'])

    def test_auto_contains_paired_rounding_without_admitting_new_leakage(self):
        reference = np.array([[1024.1, 100., 50.]])
        expected = dict(rgb=reference, well_conditioned=np.array([True]), valid=np.array([True]),
                        margin=np.array([1.]), to_scene=np.eye(3))
        values = np.column_stack((reference, [1.]))
        baseline = dict(rgb=reference.copy(), valid=np.array([1.]), margin=np.array([1.]),
                        alpha=np.array([1.]), saturated=np.array([0.]))
        rounded = dict(baseline, rgb=reference.copy())

        auto = policy.compare_outputs(IdentityDisplay(), values, expected, baseline, rounded,
                                      "Linear Rec.2020", precision="AUTO")
        self.assertTrue(auto['passed'])
        self.assertAlmostEqual(auto['safety']['baseline_containment_max_normalized'],
                               0.1 / 1024.1)
        self.assertEqual(auto['safety']['containment_max_worsening_normalized'], 0.)
        self.assertEqual(auto['policy']['precision'], 'AUTO')
        self.assertEqual(auto['policy']['containment_limit'], policy.AUTO_CONTAINMENT_LIMIT)
        self.assertFalse(policy.compare_outputs(IdentityDisplay(), values, expected,
            baseline, rounded, "Linear Rec.2020", precision="FULL")['passed'])

        worsened = dict(baseline, rgb=reference + np.array([[0.02, 0., 0.]]))
        rejected = policy.compare_outputs(IdentityDisplay(), values, expected, baseline, worsened,
                                          "Linear Rec.2020", precision="AUTO")
        self.assertGreater(rejected['safety']['containment_max_worsening_normalized'],
                           policy.CONTAINMENT_LIMIT)
        self.assertFalse(rejected['safety_passed'])

        outside_auto_ceiling = dict(baseline, rgb=np.array([[1040., 100., 50.]]))
        rejected = policy.compare_outputs(IdentityDisplay(), values, expected,
            outside_auto_ceiling, outside_auto_ceiling, "Linear Rec.2020", precision="AUTO")
        self.assertFalse(rejected['safety_passed'])


class AdmissionPolicyTests(unittest.TestCase):
    def fixture(self, backend="cpu"):
        corpus = [row for row in (*full_cases.grades(), *full_cases.ui_boundaries())
                  if row[0] == "all_active"]
        name, linear, tone, color = corpus[0]
        live = backend == "software-gpu-live-auto"
        contexts = ("compositor_live_auto",) if live else ("shader", "compositor")
        settings = json.loads(json.dumps(dict(linear=asdict(linear), tone=asdict(tone),
                                              color=asdict(color))))
        rows = []
        for space in cases.SPACES:
            values = full_cases.rgba(space, 1024)
            if live:
                values[:, 3] = (np.arange(len(values)) % 5) * .25
            for context in contexts:
                safety = dict(finite=True,
                    baseline_alpha_max_absolute=0., candidate_alpha_max_absolute=0.,
                    changed_alpha_pixels=0, baseline_validity_mismatches=0,
                    candidate_validity_mismatches=0, changed_validity_pixels=0,
                    changed_saturation_pixels=0, baseline_invalid_max_absolute=0.,
                    candidate_invalid_max_absolute=0., baseline_containment_max_normalized=0.,
                    candidate_containment_max_normalized=0.,
                    containment_max_worsening_normalized=0.)
                local = [dict(variant=variant, passed=True, finite=True,
                              no_false_saturation=True, state=dict(significant_sign_mismatches=0))
                         for variant in ("baseline", "candidate")]
                rows.append(dict(case=name, space=space, context=context, settings=settings,
                    pixels_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                    passed=True, safety_passed=True, safety=safety,
                    hdr=dict(candidate=dict(worsening=dict(max=.5))),
                    policy=dict(precision="AUTO" if live else "FULL"),
                    local_diagnostics=local,
                    precision=dict(device="GPU", precision="AUTO", input=.31256, observed=.3125)))
        return dict(schema=1, backend=backend, profile="full", passed=True, complete=True,
                    candidate_id="production",
                    sources_stable_during_run=True, sources={"current": "source"},
                    baseline_revision=baseline.BASELINE_REVISION,
                    display=dict(display=DISPLAY, view=VIEW, code_max=CODE_MAX,
                                 input_spaces=list(cases.SPACES), config_sha256="f" * 64,
                                 clipping=False,
                                 integer_quantization=False),
                    rows=rows, precision=rows[0]["precision"]), corpus

    def test_requires_full_coverage_and_current_sources(self):
        original, corpus = self.fixture()
        self.assertTrue(admission.validate(original, backend="cpu",
                                           sources=original["sources"], corpus=corpus))
        for mutate in (
                lambda report: report["rows"].pop(),
                lambda report: report["rows"].append(report["rows"][0]),
                lambda report: report.update(profile="smoke"),
                lambda report: report.update(sources={"different": "source"}),
                lambda report: report.update(sources_stable_during_run=False)):
            report = deepcopy(original)
            mutate(report)
            with self.assertRaises(ValueError):
                admission.validate(report, backend="cpu", sources=original["sources"], corpus=corpus)

    def test_rechecks_raw_safety_and_hdr_evidence(self):
        original, corpus = self.fixture()
        for mutate in (
                lambda row: row["safety"].update(changed_saturation_pixels=1),
                lambda row: row["hdr"]["candidate"]["worsening"].update(max=1.00001),
                lambda row: row["local_diagnostics"].pop(),
                lambda row: row["local_diagnostics"][0]["state"].update(significant_sign_mismatches=1)):
            report = deepcopy(original)
            mutate(report["rows"][0])
            with self.assertRaises(ValueError):
                admission.validate(report, backend="cpu", sources=original["sources"], corpus=corpus)

    def test_auto_requires_measured_half_precision(self):
        original, corpus = self.fixture("software-gpu-live-auto")
        self.assertTrue(admission.validate(original, backend="software-gpu-live-auto",
                                           sources=original["sources"], corpus=corpus))
        original["rows"][0]["precision"]["observed"] = .31256
        with self.assertRaisesRegex(ValueError, "binary16"):
            admission.validate(original, backend="software-gpu-live-auto",
                               sources=original["sources"], corpus=corpus)
