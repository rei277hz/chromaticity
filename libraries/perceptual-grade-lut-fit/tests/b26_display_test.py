"""Verify ACES pairing, frozen scoring and display isolation from model selection."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_model, b26_display as study


class DisplayTests(TestCase):
    def setUp(self):
        self.args = SimpleNamespace(selection="choice", a02_replay="train", a02_validation="independent",
                                    chart="chart", validation_chart="check", profile="profile", input=[])
        self.train = dict(code=study.b25_a02.CODE, design=study.b25_a02.DESIGN.fields(),
                          budget=list(study.b25_fit.BUDGET), grades=[], inputs=[])
        self.validation = dict(code=self.train["code"], design=self.train["design"], grades={})
        self.entry = dict(variant="original", design=b25_model.design().fields(), inputs=[])
        self.files = dict(choice=dict(next=[self.entry]), train=self.train, independent=self.validation)
        self.d = study.b26_fit.design(self.entry)
        for i in range(9):
            name, mode = f"grade{i}", "aces" if i < 7 else "xyz"
            info = dict(grade=name, mode=mode, objective="photo", photo_count=100, recipe="photo",
                        weights_sha256="w", corpus_sha256="p", chart_sha256="a", grade_sha256=name)
            self.train["inputs"].append(info)
            self.train["grades"].append(dict(grade=name, mode=mode, normalizer=3., fit=2., holdout=1. + i,
                                             uniform_fit=4., uniform_holdout=10.))
            self.validation["grades"][name] = dict(inputs=dict(info, chart_sha256="b", grade_sha256="v" + name),
                                                   validation=8., uniform_validation=4.)
            if mode == "xyz":
                self.entry["inputs"].append(info)
            else:
                grade = Path(name + ".exr")
                fit = Path(name + ".json")
                self.args.input.insert(0, (grade, Path("validation") / grade, fit))
                self.files[fit] = dict(inputs=info, design=self.d.fields(), code=self.d.key, mode=mode,
                                       budget=[4, 200], fit=dict(normalizer=3.))

    def evaluate(self, *, changed=False):
        def replay(d, fit, mode, chart, grade, profile, info, *, engine):
            self.assertEqual((d, mode, engine), (self.d, "aces", study.b26_model))
            return dict(grade=grade.stem, unit=[.42], fit=1., holdout=2., uniform_fit=2., uniform_holdout=10.)

        def inputs(chart, grade, profile, mode, objective, size):
            self.assertEqual((chart, mode, objective, size), ("check", "aces", "photo", 512))
            info = self.validation["grades"][grade.stem]["inputs"]
            return SimpleNamespace(pixels=np.ones((2, 3))), None, None, dict(info, grade_sha256="other") if changed else info

        def settings(d, mode, unit, *, engine):
            self.assertEqual((d, mode, unit, engine), (self.d, "aces", [.42], study.b26_model))
            return None

        external = dict(validation=10., uniform_validation=3.)
        with patch.object(study.run, "read", side_effect=self.files.__getitem__), patch.object(study.run, "pin"), \
                patch.object(study.b25_replay, "replay", side_effect=replay), \
                patch.object(study.b22_fit, "inputs", side_effect=inputs), \
                patch.object(study.b25_replay, "settings", side_effect=settings), \
                patch.object(study.b25_replay, "errors", return_value=external):
            return study.evaluate(self.args)

    def test_skip_without_open_winner(self):
        with patch.object(study.run, "read", return_value={"next": []}) as reader:
            result = study.evaluate(self.args)
        reader.assert_called_once_with("choice")
        self.assertTrue(result["skipped"])
        self.assertIn("Skipped", "\n".join(study.summary(result)))

    def test_pairing_and_equal_weight_mean_of_percentages(self):
        result = self.evaluate()
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["grades"]), 7)
        self.assertEqual(result["mean"]["fit"], -50.)
        self.assertAlmostEqual(result["mean"]["holdout"], 100. * (np.mean(2. / np.arange(1., 8.)) - 1.))
        self.assertEqual(result["mean"]["validation"], 25.)
        self.assertEqual(result["mean"]["uniform_validation"], -25.)
        self.assertEqual(result["grades"][-1]["delta"]["holdout"], 100.)
        self.assertIn("**Mean**", "\n".join(study.summary(result)))

    def test_reject_changed_grade_mode_budget_or_pilot(self):
        first = self.files[self.args.input[0][2]]
        for k, value in (("inputs", {}), ("mode", "xyz"), ("budget", [3, 200]), ("fit", {"normalizer": 9.})):
            with self.subTest(field=k), patch.dict(first, {k: value}), self.assertRaisesRegex(ValueError, "Unmatched"):
                self.evaluate()
        with self.assertRaisesRegex(ValueError, "independent"):
            self.evaluate(changed=True)
        self.args.input[0] = self.args.input[1]
        with self.assertRaisesRegex(ValueError, "paired"):
            self.evaluate()

    def test_reject_chart_reuse_and_changed_weights(self):
        info = self.validation["grades"]["grade1"]["inputs"]
        for k, value in (("chart_sha256", "a"), ("weights_sha256", "other"), ("photo_count", 26)):
            with patch.dict(info, {k: value}), self.assertRaisesRegex(ValueError, "A02 ACES"):
                study.references(self.train, self.validation)

    def test_joint_placement_matches_training_and_audits_aces_grades_on_both_charts(self):
        self.entry["inputs"] = list(self.train["inputs"])
        with patch.object(study.xyz, "load_chart", return_value=SimpleNamespace(pixels=np.zeros((1, 3)))), \
                patch.object(study.b25_audit, "audit", return_value={"roundtrip_failures": 0}) as audit:
            result = self.evaluate()
        self.assertEqual(result["audit"], audit.return_value)
        design, rows, scene = audit.call_args.args
        self.assertEqual((design, rows), (self.d, result["grades"]))
        self.assertEqual(scene.shape, (3, 3))
        self.assertIs(audit.call_args.kwargs["engine"], study.b26_model)
        self.entry["inputs"][1] = dict(self.entry["inputs"][1], grade_sha256="changed")
        with self.assertRaisesRegex(ValueError, "ACES training inputs"):
            self.evaluate()

    def test_reject_invalid_reference_error(self):
        for value in (0., -1., np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "positive"):
                study.compare({"fit": 1.}, {"fit": value})
