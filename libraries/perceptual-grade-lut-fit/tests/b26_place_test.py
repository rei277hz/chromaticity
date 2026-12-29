"""B26 placement requires complete, interior, curvature-safe results for the requested grades."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_place as place


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.d = replace(place.b25_model.design(), saturation=(.04, .27, .5, .75, 1.))
        self.sharp = replace(self.d, saturation=(.04, .27, .5, .61, 1.))
        self.inputs = [dict(grade=g, mode="xyz", photo_count=100) for g in place.GRADES]

    def proposal(self, landmark, unit, widening=()):
        domain = place.Domain(self.d, widening=widening)
        u = domain.unit()
        u[domain.active.index(place.layout.NAMES.index(landmark))] = unit
        return place.layout.updated(self.d, domain.unpack(u)[0])

    def trials(self, changed=None, *, widening=(), target=place.TARGET):
        result = []
        for i in range(place.STARTS):
            d = (changed or {}).get(i, self.d)
            result.append(dict(seed=i, design=d.fields(), inputs=self.inputs, source=self.d.fields(),
                               variant="original", steps=place.STEPS, objective=float(i), target=target,
                               expanded=list(widening), curvature=place.b09_layout.peaks(d).tolist()))
        return result

    def collect(self, trials, previous=None):
        with patch.object(place.run, "read", side_effect=trials):
            return place.collect(range(len(trials)), previous)

    def test_four_distinct_native_seeds_and_fourteen_coordinate_jacobian(self):
        draws = [place.seed(self.d, i) for i in range(4)]
        self.assertEqual(draws[0], self.d)
        self.assertEqual(len(set(draws)), 4)
        for widening in ((), ("black_endpoint:lower", "regional_peak:upper")):
            domain = place.Domain(self.d, widening=widening)
            u = domain.unit()
            values, jac = domain.unpack(u)
            np.testing.assert_allclose(values, domain.base, rtol=0., atol=1.e-12)
            self.assertEqual(jac.shape, (16, 14))
            self.assertEqual(np.linalg.matrix_rank(jac), 14)
            steps = 1.e-6 * np.eye(len(u))
            numeric = np.stack([(domain.unpack(u + h)[0] - domain.unpack(u - h)[0]) / 2.e-6 for h in steps]).T
            np.testing.assert_allclose(numeric, jac, rtol=1.e-7, atol=1.e-7)

    def test_xyz_training_rejects_changed_profile_or_extra_display_data(self):
        args = SimpleNamespace(variant="original", chart=None, profile=None, continuous=Path("seed"),
                               input=[(g + ".exr", "xyz", "pilot") for g in place.GRADES])
        prior = dict(inputs=self.inputs, next=[dict(design=self.d.fields())])
        pilot = dict(fit=dict(unit=self.d.origin), pilot=dict(loss=.25))
        with patch.object(place.run, "read", return_value=prior):
            with patch.object(place.b25_fit, "training", side_effect=[((), pilot, i) for i in self.inputs]):
                engine, d, rows, inputs = place.training(args)
                self.assertEqual((engine, d, inputs), (place.b25_model, self.d, self.inputs))
                self.assertEqual([r[0] for r in rows], ["xyz", "xyz"])
                self.assertEqual([r[3] for r in rows], [.25, .25])
            with patch.object(place.b25_fit, "training", return_value=((), pilot, dict(self.inputs[0], photo_count=26))):
                with self.assertRaisesRegex(ValueError, "weights"):
                    place.training(args)
            args.input.append(("display.exr", "aces", "pilot"))
            with self.assertRaisesRegex(ValueError, "XYZ"):
                place.training(args)

    def test_joint_training_preserves_precision_edits_and_requires_all_nine_inputs(self):
        self.inputs[1:1] = [dict(grade=f"display{i}", mode="aces", photo_count=100) for i in range(7)]
        paths = [(r["grade"] + ".exr", r["mode"], "pilot") for r in self.inputs]
        args = SimpleNamespace(variant="precision", chart=None, profile=None, continuous=Path("seed"), input=paths)
        prior = dict(inputs=self.inputs, next=[dict(design=self.d.fields())])
        pilot = dict(fit=dict(unit=self.d.origin), pilot=dict(loss=.25))
        with patch.object(place.run, "read", return_value=prior), patch.object(
                place.b25_fit, "training", side_effect=[((), pilot, r) for r in self.inputs]):
            engine, design, rows, inputs = place.training(args, all_grades=True)
            self.assertIs(engine, place.b26_model)
            self.assertEqual(inputs, self.inputs)
            self.assertEqual([row[0] for row in rows], [r["mode"] for r in self.inputs])
            for mode, unit, _, _ in rows:
                np.testing.assert_allclose(design.warp_values(unit), self.d.warp_values(self.d.origin))
                self.assertEqual(design.mask(mode).sum(), 63 if mode == "aces" else 60)
            for invalid in (paths[:-1], paths[:2] + paths[1:2] + paths[3:]):
                args.input = invalid
                with self.assertRaisesRegex(ValueError, "seven distinct"):
                    place.training(args, all_grades=True)
        trials = self.trials()
        with patch.object(place.run, "read", side_effect=trials):
            self.assertEqual(place.collect(range(4), all_grades=True)["next"], [trials[0]])
        with self.assertRaisesRegex(ValueError, "XYZ"):
            self.collect(trials)

    def test_placement_cannot_mix_display_views_across_starts_or_passes(self):
        self.inputs[1:1] = [dict(grade=f"display{i}", mode="aces", photo_count=100) for i in range(7)]
        view = SimpleNamespace(VIEW="opendrt-1.1.0-standard")
        design = place.b26_model.design_from(self.d, "precision").fields()
        trials = [dict(r, view=view.VIEW, variant="precision", source=design, design=design) for r in self.trials()]
        with patch.object(place.run, "read", side_effect=trials):
            first = place.collect(range(4), all_grades=True, view=view)
        with patch.object(place.run, "read", side_effect=trials), self.assertRaisesRegex(ValueError, "view"):
            place.collect(range(4), first, all_grades=True)
        del trials[-1]["view"]
        with patch.object(place.run, "read", side_effect=trials), self.assertRaisesRegex(ValueError, "view"):
            place.collect(range(4), all_grades=True, view=view)

    def test_curvature_gates_selection_without_requiring_every_seed_to_pass(self):
        first = self.collect(self.trials({0: self.sharp}))
        self.assertEqual(first["next"], [first["seeds"][1]])
        self.assertFalse(first["curvature_retry"])
        with patch.object(place, "training", side_effect=AssertionError("Unexpected new fits")):
            noops = [place.place(SimpleNamespace(index=i), first) for i in range(4)]
        self.assertEqual(self.collect(noops, first), first)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.collect(self.trials(), first)

    def test_retry_softens_curvature_of_all_four_starts(self):
        result = self.collect(self.trials(dict.fromkeys(range(4), self.sharp)))
        self.assertEqual(result["next"], [])
        self.assertTrue(result["curvature_retry"])
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            self.collect(self.trials(), result)
        retry = self.collect(self.trials(target=place.RETRY_TARGET), result)
        self.assertEqual(retry["next"], [retry["seeds"][0]])
        v = place.Domain(self.sharp).base
        v[11] = .025
        v[2] = 1.5
        v[4] = 96.
        def cost(x):
            return place.regularizer(self.sharp, x, target=place.RETRY_TARGET)
        value, grad = cost(v)
        self.assertGreater(value, place.layout.regularizer(self.sharp, v)[0])
        steps = 2.e-6 * np.eye(len(v))
        numeric = [(cost(v + h)[0] - cost(v - h)[0]) / 4.e-6 for h in steps]
        np.testing.assert_allclose(grad, numeric, rtol=1.e-5, atol=1.e-8)

    def test_contacts_on_nonwinners_trigger_full_rerun_and_model_limits_block(self):
        for name in ("black_endpoint", "regional_peak"):
            key = name + ":upper"
            first = self.collect(self.trials({3: self.proposal(name, 1.)}))
            self.assertEqual(first["next"], [])
            self.assertEqual(first["widening"], [key])
            self.assertTrue(first["blocked"]["3"][key]["can_widen"])
            retry = self.collect(self.trials(widening=[key]), first)
            self.assertIsNone(retry["blocked"])
            self.assertEqual(retry["previous"], first)
            repeat = self.collect(self.trials({3: self.proposal(name, 1., [key])}, widening=[key]), first)
            self.assertEqual(repeat["next"], [])
            self.assertFalse(repeat["blocked"]["3"][key]["can_widen"])
        for name in ("tone_low_midtones", "regional_peak", "saturation_low", "saturation_lower_bend"):
            result = self.collect(self.trials({3: self.proposal(name, 0.)}))
            self.assertEqual(result["next"], [])
            self.assertEqual(result["blocked"]["3"][name + ":lower"]["kind"], "model")
            self.assertEqual(result["widening"], [])

    def test_selection_rejects_missing_or_changed_trials(self):
        trials = [dict(r, steps=place.ROUND_STEPS) for r in self.trials()]
        with patch.object(place.run, "read", side_effect=trials):
            result = place.collect(range(4), steps=place.ROUND_STEPS)
        self.assertEqual(result["next"][0]["steps"], 300)
        with self.assertRaisesRegex(ValueError, "budget"):
            self.collect(self.trials(), result)
        with self.assertRaisesRegex(ValueError, "four"):
            self.collect(self.trials()[:3])
        for key, value in (("target", 13.), ("steps", 50), ("variant", "other"), ("objective", np.nan),
                           ("curvature", [0.] * 4)):
            trials = self.trials()
            trials[-1][key] = value
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                self.collect(trials)
