"""Freeze long OpenDRT fits on 256 before scoring the independent 512 chart."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_round_replay as study


class RoundReplayTests(TestCase):
    def setUp(self):
        place = study.b26_place
        names = [(g, "xyz") for g in place.GRADES] + [(f"display{i}", "aces") for i in range(7)]
        self.args = SimpleNamespace(chart=256, profile="profile", host="host", index=0, model="rounded",
                                    fits=Path("fits"), selection="layouts", replay="frozen",
                                    input=[(Path(g + ".exr"), mode) for g, mode in names])
        self.inputs = {g: dict(grade=g, mode=mode, photo_count=100, objective="photo", recipe="photo",
                               corpus_sha256="scenes", weights_sha256="mass", chart_sha256="a",
                               grade_sha256=g) for g, mode in names}
        self.external = {g: dict(info, chart_sha256="b", grade_sha256=g + "-512")
                         for g, info in self.inputs.items()}
        base = replace(place.b25_model.design(), saturation=(.04, .27, .5, .75, 1.),
                       regional_peak=place.control_landmarks.neutral(80000.))
        self.d = study.b26_model.design_from(base, "precision")
        self.entry = dict(design=self.d.fields(), legal=True, label="rounded", view=study.view.VIEW,
                          steps=place.ROUND_STEPS, inputs=list(self.inputs.values()))
        self.expanded = ["regional_peak:upper"]
        self.files = dict(layouts=dict(view=study.view.VIEW, inputs=self.entry["inputs"],
                                       next=[self.entry], expanded=self.expanded))
        self.fits(self.d)
        self.pixels = np.array([[-1., 0., .5], [.1, .25, .8]])
        stack = ExitStack()
        self.addCleanup(stack.close)
        mock = stack.enter_context
        mock(patch.object(study.run, "read", side_effect=self.files.__getitem__))
        self.read_chart = mock(patch.object(study.b22_fit, "inputs", side_effect=self.chart))
        mock(patch.object(study.b25_replay, "settings", return_value="theta"))
        mock(patch.object(study.b25_replay, "errors", side_effect=self.scores))
        mock(patch.object(study.view, "controls", return_value={}))
        self.a02 = mock(patch.object(study.b25_a02, "controls", return_value={}))
        mock(patch.object(study.view, "render_ap1", return_value="post-output"))
        self.host = mock(patch.object(study.b26_host, "verify", return_value={"verified": True}))
        self.audit = mock(patch.object(study.b25_audit, "audit", return_value={"failures": []}))
        self.inverse = mock(patch.object(study.b25_audit, "_roundtrip", return_value=({"failures": 2}, None)))

    def fits(self, d):
        a02 = self.args.model == "a02"
        for g, info in self.inputs.items():
            mode = info["mode"]
            poses = study.b25_a02.starts(mode) if a02 else study.b25_replay.b25_fit.starts(d, mode)
            starts = [dict(start=i, initial_unit=z.tolist(), best_unit=z.tolist(), iterations=500,
                           objective=1. + i, loss=1.) for _, i, z in poses]
            fit = dict(normalizer=1., penalty_weight=study.b22_fit.TRAVEL_WEIGHT, starts=starts,
                       unit=starts[0]["best_unit"], reset_loss=5., start=0, loss=1.)
            self.files[self.args.fits / (g + ".json")] = dict(
                view=study.view.VIEW, model=self.args.model, code=study.b25_a02.CODE if a02 else d.key,
                design=d.fields(), budget=[4, 500], inputs=info, mode=mode, fit=fit)

    def chart(self, chart, grade, profile, mode, objective, size):
        self.assertEqual((chart, profile, objective), (size, "profile", "photo"))
        info = (self.inputs if size == 256 else self.external)[grade.stem]
        return SimpleNamespace(pixels=self.pixels, size=size), None, None, info

    def scores(self, d, theta, mode, source, target, mass, *, engine):
        self.assertIs(engine, study.view)
        if source.size == 512:
            return dict(validation=3., uniform_validation=4.)
        return dict(fit=1., holdout=2., uniform_fit=3., uniform_holdout=4.)

    def test_long_replay_validates_starts_and_applies_expanded_bounds_to_signed_audit(self):
        frozen = study.evaluate(self.args)
        self.assertEqual(len(frozen["grades"]), 9)
        self.assertEqual([bool(r["host"]) for r in frozen["grades"]], [False] * 2 + [True] * 7)
        self.assertEqual(self.host.call_count, 7)
        self.assertEqual(self.host.call_args.args[:2], ("host", "post-output"))
        self.assertIs(self.audit.call_args.kwargs["engine"], study.b26_model)
        domain = self.audit.call_args.kwargs["domain_factory"](self.d)
        self.assertTrue(domain.valid(domain.base))
        np.testing.assert_allclose(self.audit.call_args.args[2], self.pixels @ study.linear.XYZ_D65_TO_AP1.T)
        self.inverse.assert_not_called()
        self.files[Path("fits/display0.json")]["fit"]["starts"][1]["iterations"] = 501
        with self.assertRaisesRegex(ValueError, "Unmatched start"):
            study.evaluate(self.args)

    def test_validation_uses_frozen_controls_and_keeps_all_round_trip_failures(self):
        self.args.model = "continuous"
        self.entry["expanded"] = self.files["layouts"].pop("expanded")
        self.fits(self.d)
        self.files["frozen"] = study.evaluate(self.args)
        self.args.chart = 512
        self.host.reset_mock()
        with patch.object(study.b25_replay, "replay", side_effect=AssertionError("Re-selected on 512")):
            results = study.validate(self.args)["grades"]
        self.assertEqual(len(results), 9)
        self.assertEqual(self.host.call_count, 7)
        self.assertEqual(self.inverse.call_count, 9)
        self.assertIs(self.inverse.call_args.kwargs["engine"], study.b26_model)
        for name, row in results.items():
            self.assertEqual(row["roundtrip"]["failures"], 2)
            self.assertEqual(bool(row["validation_host"]), self.inputs[name]["mode"] == "aces")
            self.assertEqual((row["validation"], row["uniform_validation"]), (3., 4.))

    def test_a02_uses_its_own_starts_and_controls_without_precision_audit(self):
        self.args.selection, self.args.model = None, "a02"
        self.fits(study.b25_a02.DESIGN)
        frozen = self.files["frozen"] = study.evaluate(self.args)
        self.assertEqual(self.a02.call_count, 9)
        self.assertNotIn("audit", frozen)
        self.args.chart = 512
        results = study.validate(self.args)["grades"]
        self.assertEqual(self.host.call_count, 14)
        self.assertNotIn("roundtrip", results["display0"])
        self.inverse.assert_not_called()
        self.audit.assert_not_called()

    def test_unused_slot_never_opens_charts(self):
        self.args.index = 1
        self.files["frozen"] = study.evaluate(self.args)
        self.assertEqual(study.validate(self.args), {"unused": True})
        self.read_chart.assert_not_called()

    def test_reject_changed_view_budget_profile_and_reused_chart(self):
        first = self.files[Path("fits/display0.json")]
        for key, value in (("view", "aces"), ("budget", [4, 200]), ("model", "continuous")):
            with patch.dict(first, {key: value}), self.assertRaisesRegex(ValueError, "Unmatched long fit"):
                study.evaluate(self.args)
        self.files["frozen"] = study.evaluate(self.args)
        self.args.chart = 512
        for key, value in (("weights_sha256", "other"), ("photo_count", 26), ("chart_sha256", "a")):
            with patch.dict(self.external["display0"], {key: value}), self.assertRaisesRegex(ValueError, "validation"):
                study.validate(self.args)
