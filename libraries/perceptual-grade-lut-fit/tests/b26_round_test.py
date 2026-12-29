"""B26 photographic rounding uses matched view pilots and the final placement domain."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_round as rounding
from color_tools.perceptual_grade_lut_fit import b25_grid as grid, b25_layout as layout
from color_tools.perceptual_grade_lut_fit import b26_place as place, b26_view as view, control_landmarks


class Screen:
    def __init__(self, domain):
        self.domain = domain

    def score(self, v):
        if not self.domain.interior(v):
            raise ValueError("Attempted to score a boundary or invalid placement")
        return float(1. + np.sum(((v - self.domain.base) / np.maximum(self.domain.base, 1.))**2))

    def scores(self, values):
        return [self.score(v) for v in values]

    adjust = score


class RoundingTests(unittest.TestCase):
    def setUp(self):
        base = replace(place.b25_model.design(), saturation=(.04, .27, .5, .75, 1.))
        self.d = place.b26_model.design_from(base, "precision")
        self.inputs = [dict(grade=g, mode="xyz", photo_count=100) for g in place.GRADES]
        self.inputs[1:1] = [dict(grade=f"display{i}", mode="aces", photo_count=100) for i in range(7)]

    def test_screen_requires_matching_nine_grade_pilots_and_full_placement(self):
        args = SimpleNamespace(chart=None, profile=None,
                               input=[(r["grade"] + ".exr", r["mode"], "pilot") for r in self.inputs])
        pilot = dict(pilot=dict(loss=.25), fit=dict(unit=self.d.origin))
        with patch.object(view, "training", side_effect=[((), pilot, r) for r in self.inputs]):
            rows, inputs = rounding.training(args)
        self.assertEqual(inputs, self.inputs)
        self.assertEqual([r[3] for r in rows], [.25] * 9)
        with patch.object(view, "training", return_value=((), dict(pilot, view=view.VIEW), inputs[0])):
            with self.assertRaisesRegex(ValueError, "pilot"):
                rounding.training(args)
        seeds = [dict(seed=i, steps=place.ROUND_STEPS, inputs=inputs, variant="precision", expanded=[],
                      design=self.d.fields(), view=view.VIEW) for i in range(place.STARTS)]
        reference = dict(inputs=inputs, variant="precision", blocked=None, view=view.VIEW,
                         seeds=seeds, next=[seeds[0]])
        self.assertEqual(rounding.placement(reference, inputs), (self.d, seeds[0]))
        for altered in (dict(reference, view=None), dict(reference, seeds=seeds[:-1]),
                        dict(reference, blocked={"1": "contact"})):
            with self.assertRaises(ValueError):
                rounding.placement(altered, inputs)
        seeds[-1]["steps"] = place.STEPS
        with self.assertRaisesRegex(ValueError, "trials"):
            rounding.placement(reference, inputs)

    def test_expanded_bounds_repair_direct_snap_and_block_ineligible_neighbors(self):
        v = place.Domain(self.d).base
        v[6], v[15] = 319., control_landmarks.neutral(80000.)
        d = layout.updated(self.d, v)
        expanded = ["black_endpoint:upper", "regional_peak:upper"]
        domain = rounding.Domain(d, expanded)
        self.assertFalse(rounding.Domain(d, []).valid(v))
        self.assertTrue(domain.interior(v))
        g = grid.Grid(d, 0, domain=domain)
        self.assertFalse(g.legal(g.direct()))
        screen = Screen(domain)
        study = grid.search(d, 0, screen, domain=domain)
        direct, = (p for p in study["candidates"] if p["direct"])
        self.assertFalse(direct["legal"])
        self.assertIsNone(direct["ratio"])
        nearest, = (p for p in study["candidates"] if p["nearest"])
        self.assertEqual(nearest["v"][6], 315.)
        self.assertGreater(nearest["v"][15], place.Domain(d).upper)
        probes = grid.neighbors(d, nearest, screen, domain=domain)
        self.assertEqual(len(probes), 14)
        self.assertEqual(probes["black_endpoint"]["upper"]["value"], 317.5)
        for sides in probes.values():
            for probe in sides.values():
                self.assertEqual(probe["legal"], probe["ratio"] is not None)

    def test_fixed_and_warm_scores_use_dynamic_knots_in_the_same_view(self):
        v = place.Domain(self.d).base
        v[6] = 200.
        z = self.d.origin
        points = [(mode, z, (), .5) for mode in ("xyz", "aces")]
        sample = SimpleNamespace(source=self.d, points=points, rows=points, transfer=lambda z, v: z,
                                 scales=None, workers=1, travel=None)
        with patch.object(rounding.b25_round, "Screen", return_value=sample):
            screen = rounding.Screen(self.d, (), (), 1, ["black_endpoint:upper"])
        with patch.object(rounding.f9_place, "_loss", return_value=.75) as loss:
            self.assertEqual(screen.score(v), 1.5)
            self.assertEqual([c.args[3] for c in loss.call_args_list], ["xyz", "aces"])
            self.assertTrue(all(c.kwargs["backend"] is view.Backend for c in loss.call_args_list))
        info = dict(ratio=1.2, scales=[.1], boundaries=[])
        with patch.object(rounding.f9_place, "joint", return_value=(None, info)) as joint:
            self.assertEqual(screen.adjust(v), 1.2)
            args, opts = joint.call_args
            self.assertEqual(args[1].locations[6], 200.)
            self.assertEqual(args[2], 30)
            self.assertTrue(opts["fixed"])
            self.assertIs(opts["program"], self.d)
            self.assertIs(opts["loss_fn"].keywords["backend"], view.Backend)
            self.assertIs(opts["curvature_fn"].keywords["backend"], view.Backend)
            self.assertFalse(opts["layout_module"].boundaries(args[1]))
            screen.adjust(v)
            self.assertEqual(joint.call_args.kwargs["scales"], info["scales"])

    def test_shortlist_and_local_refinement_require_consistent_studies(self):
        domain = rounding.Domain(self.d, [])
        screen = Screen(domain)
        metadata = dict(inputs=self.inputs, continuous=self.d.fields(), view=view.VIEW, expanded=[])
        studies = [dict(grid.search(self.d, i, screen, domain=domain), **metadata) for i in (0, 1)]
        picks = rounding.shortlist(studies, self.d, screen, metadata)["next"]
        self.assertEqual(len({tuple(p["v"]) for p in picks}), 6)
        self.assertTrue(all(len(p["neighbors"]) == 14 and p["design"]["law"] == "precision" for p in picks))
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            rounding.shortlist([studies[0], dict(studies[1], expanded=["regional_peak:upper"])],
                               self.d, screen, metadata)
        decision = dict(selected=None, inputs=self.inputs, view=view.VIEW, ranking=["A", "B"],
                        models=dict(A=picks[0], B=picks[1]))
        with self.assertRaisesRegex(ValueError, "failed"):
            rounding.refinement(dict(decision, selected="A"), 0, self.inputs)
        centers = [rounding.refinement(decision, i, self.inputs) for i in range(2)]
        self.assertEqual([d.fields() for d in centers], [p["design"] for p in picks[:2]])
        refined = [dict(grid.search(d, 2, screen, domain=rounding.Domain(d, [])), **metadata) for d in centers]
        local = rounding.shortlist(refined, self.d, screen, metadata)["next"]
        self.assertTrue(all(p["refined"] and p["legal"] for p in local))
