"""Full fixed-control sensitivity uses the selected B26 layout, view and legal ticks."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_grid as grid, b25_layout as layout, b26_place as place
from color_tools.perceptual_grade_lut_fit import b26_sensitivity as sensitivity, b26_view as view, control_landmarks


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        base = replace(place.b25_model.design(), saturation=(.04, .27, .5, .75, 1.))
        initial = place.b26_model.design_from(base, "precision")
        v = place.Domain(initial).base
        v[0], v[6] = control_landmarks.neutral(grid.WHITE * 2.**-14.25), 315.
        initial = layout.updated(initial, v)
        expanded = ["black_endpoint:upper"]
        domain = sensitivity.rounding.Domain(initial, expanded)
        g = grid.Grid(initial, 1, domain=domain)
        point = g.nearest()
        d = layout.updated(initial, g.native(point))
        selection = dict(design=d.fields(), level=1, v=g.native(point).tolist(), legal=True,
                         **grid._record(point, 1))
        selection["neighbors"] = grid.neighbors(initial, selection, SimpleNamespace(score=lambda v: 2.),
                                                domain=domain)
        self.inputs = [dict(grade=g, mode="xyz") for g in place.GRADES]
        self.inputs.extend(dict(grade=f"display{i}", mode="aces") for i in range(7))
        seeds = [dict(seed=i, variant="precision", view=view.VIEW, design=initial.fields(), expanded=expanded,
                      inputs=self.inputs, steps=place.ROUND_STEPS) for i in range(place.STARTS)]
        placement = dict(variant="precision", view=view.VIEW, inputs=self.inputs, seeds=seeds, next=seeds[:1],
                         blocked=None)
        scene = np.array([[0., 0., 0.], [1., 1., 1.]])
        data = (scene, np.zeros_like(scene), np.array([.25, .75]))
        self.rows = [(r["mode"], d.origin, data, 1.) for r in self.inputs]
        controls = {mode: view.controls(d, view.decode(d.origin, d.mask(mode), d), mode) for mode in ("xyz", "aces")}
        grades = [dict(r, normalizer=1., fit=2.25, controls=controls[r["mode"]], unit=d.origin.tolist())
                  for r in self.inputs]
        self.row = dict(design=d.fields(), selection=selection, grades=grades, inputs=self.inputs, model="rounded",
                        budget=sensitivity.b26_round_fit.BUDGET, failures=[], view=view.VIEW)
        self.decision = dict(selected="A", ranking=["A"], models=dict(A=self.row), view=view.VIEW,
                             inputs=self.inputs, placement=placement)

    def evaluate(self):
        def render(theta, scene, *, mode, design, knots, shapes):
            return None, scene * (knots[3][0] / design.locations[6] if mode == "aces" else 1.)

        with patch.object(view, "render", side_effect=render):
            return sensitivity.evaluate(self.decision, self.rows, self.inputs)

    def test_full_training_weights_and_only_eligible_ticks(self):
        probes = self.evaluate()["probes"]
        self.assertEqual(len(probes), 14)
        self.assertNotIn("lower", probes["tone_low_midtones"])
        upper = probes["black_endpoint"]["upper"]
        self.assertEqual(upper["value"], 317.5)
        self.assertEqual(len(upper["changes"]), 9)
        self.assertAlmostEqual(upper["mean"], 100. * ((317.5 / 315.)**2 - 1.) * 7. / 9.)
        self.assertTrue(all(p["legal"] and p["in_domain"] for pair in probes.values() for p in pair.values()))
        d = place.b26_model.Design.read(self.row["design"])
        domain = sensitivity.rounding.Domain(d, ["black_endpoint:upper"])
        limited = sensitivity.prior.probes(d, self.row["selection"], domain=domain, minimum_endpoint=312.)
        self.assertEqual([side for name, side, *_ in limited if name == "black_endpoint"], ["upper"])
        with patch.dict(self.decision, selected=None):
            self.assertEqual(self.evaluate()["probes"], {})

    def test_mismatched_view_replay_or_probe_is_rejected(self):
        with patch.dict(self.decision, view="aces"), self.assertRaisesRegex(ValueError, "OpenDRT"):
            self.evaluate()
        fit = self.row["grades"][0]
        for changes in (dict(normalizer=.5), dict(fit=1.), dict(controls=None)):
            with patch.dict(fit, changes), self.assertRaises(ValueError):
                self.evaluate()
        probe = self.row["selection"]["neighbors"]["black_endpoint"]["upper"]
        with patch.dict(probe, value=320.), self.assertRaisesRegex(ValueError, "neighbor"):
            self.evaluate()
