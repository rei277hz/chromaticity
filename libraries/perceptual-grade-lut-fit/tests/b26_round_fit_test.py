"""Check budgets, chart routing and frozen layout identity for B26 rounding."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import b26_round_fit as fit


class RoundFitTests(unittest.TestCase):
    def setUp(self):
        self.d = fit.b26_model.design_from(fit.b26_model.b25_model.design(), "precision")
        self.meta = dict(photo_count=100)
        self.entry = dict(design=self.d.fields(), steps=300, inputs=[self.meta],
                          expanded=[], legal=True, view=fit.b26_view.VIEW)
        self.record = dict(next=[self.entry], view=fit.b26_view.VIEW, inputs=[self.meta], expanded=[])

    def test_reject_unmatched_view_steps_and_blocked_layout(self):
        self.assertEqual(fit.candidate("continuous", self.record, 0), self.d)
        self.assertEqual(fit.candidate("rounded", self.record, 0), self.d)
        self.assertIsNone(fit.candidate("rounded", self.record, 1))
        for field in (dict(blocked={"1": "boundary"}), dict(view="aces")):
            with self.assertRaises(ValueError):
                fit.candidate("continuous", dict(self.record, **field), 0)
        with patch.dict(self.entry, steps=100), self.assertRaises(ValueError):
            fit.candidate("continuous", self.record, 0)
        with patch.dict(self.entry, legal=False), self.assertRaises(ValueError):
            fit.candidate("rounded", self.record, 0)
        with patch.dict(self.entry["design"], law="original"), self.assertRaises(ValueError):
            fit.candidate("rounded", self.record, 0)

    def test_all_models_use_the_same_long_budget_and_matched_pilot(self):
        for kind in ("a02", "continuous", "rounded"):
            for mode in ("xyz", "aces"):
                args = SimpleNamespace(index=0, selection=None if kind == "a02" else "selection",
                                       lane=0, lanes=9, chart=None, profile=None, grade=None,
                                       reference=None, mode=mode, model=kind)
                pilot = dict(pilot=dict(loss=.125))
                if mode == "aces":
                    pilot["view"] = fit.b26_view.VIEW
                with self.subTest(model=kind, mode=mode), patch.object(fit.run, "pin", return_value=1), \
                        patch.object(fit.run, "read", return_value=self.record), \
                        patch.object(fit.b26_view, "training", return_value=((), pilot, self.meta)), \
                        patch.object(fit.b10_fit, "solve", return_value={mode: {}}) as solve:
                    result = fit.fit(args)
                    self.assertEqual((result["budget"], result["mode"]), ((4, 500), mode))
                    call = solve.call_args
                    self.assertEqual(call.args[1:6], (mode, {mode: ((), .125)}, 1, (4, 500), .008))
                    self.assertEqual([j[1] for j in call.args[6]()], list(range(4)))
                    self.assertIs(call.kwargs["backend_factory"], fit.b26_view.Backend)
                    self.assertIs(call.kwargs["reserve_factory"],
                                  fit.b25_a02.reserve if kind == "a02" else fit.b13_fit.grade_reserve)
