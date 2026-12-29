"""The Follow search has nine independent landmarks and gates every start."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_follow_model as model
from color_tools.perceptual_grade_lut_fit import b25_follow_place as place, control_landmarks, control_toning


class FollowPlacementTests(unittest.TestCase):
    def proposal(self, landmark, unit_value, widening=()):
        domain = place.Domain(model.design(), widening=widening)
        u = domain.unit()
        index = place.NAMES.index(landmark)
        u[domain.active.index(index)] = unit_value
        values, _ = domain.unpack(u)
        return place.updated(model.design(), values)

    def trials(self, last=None, widening=()):
        source = model.design()
        return [dict(seed=i, design=(last if i == 3 and last else source).fields(),
                     source=source.fields(), steps=place.STEPS, inputs=[], expanded=list(widening),
                     objective=float(i)) for i in range(place.STARTS)]

    def collect(self, trials, previous=None):
        with patch.object(place.run, "read", side_effect=trials):
            return place.collect(range(place.STARTS), previous)

    def test_native_map_has_only_nine_active_coordinates(self):
        domain = place.Domain(model.design())
        self.assertEqual(domain.active, (0, 1, 2, 3, 4, 6, 7, 8, 10))
        u = domain.unit()
        values, jacobian = domain.unpack(u)
        self.assertEqual(jacobian.shape, (11, 9))
        self.assertEqual(jacobian.shape[1], np.linalg.matrix_rank(jacobian))
        np.testing.assert_allclose(values, domain.base, rtol=0., atol=1.e-12)
        np.testing.assert_array_equal(jacobian[[5, 9]], 0.)
        eye = 1.e-6 * np.eye(len(u))
        numeric = np.array([(domain.unpack(u + e)[0] - domain.unpack(u - e)[0]) / 2.e-6 for e in eye]).T
        np.testing.assert_allclose(numeric, jacobian, rtol=1.e-7, atol=1.e-7)

    def test_travel_is_the_only_shared_regularizer(self):
        design = model.design()
        v = place.Domain(design).base
        self.assertEqual(place.regularizer(design, v)[0], 0.)
        # The current reset minimum already leaves three stops of travel.
        # Probe below it to exercise the cost independently of the solver box.
        v[0] = control_landmarks.neutral(4. * design.source_floor)
        travel = np.log2(control_toning.nits(v[0]) / design.source_floor)
        cost, grad = place.regularizer(design, v)
        self.assertGreater(cost, 0.)
        self.assertAlmostEqual(cost, .035 * (3. - travel)**2)
        self.assertLess(grad[0], 0.)
        np.testing.assert_array_equal(grad[1:], 0.)

    def test_model_limits_block_even_when_only_nonwinning_start_hits(self):
        boundary = self.proposal("tone_low_midtones", 0.)
        result = self.collect(self.trials(boundary))
        self.assertEqual(result["next"], [])
        hit = result["blocked"]["3"]["tone_low_midtones:lower"]
        self.assertEqual(hit["kind"], "model")
        self.assertIn("0.01-nit", hit["cause"])
        self.assertFalse(hit["can_widen"])
        self.assertEqual(result["widening"], [])

    def test_widening_requires_fresh_results_from_all_four_starts(self):
        result = self.collect(self.trials(self.proposal("black_endpoint", 1.)))
        key = "black_endpoint:upper"
        self.assertEqual(result["next"], [])
        self.assertTrue(result["blocked"]["3"][key]["can_widen"])
        self.assertEqual(result["widening"], [key])
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            self.collect(self.trials(), previous=result)
        interior = self.collect(self.trials(widening=[key]), previous=result)
        self.assertEqual(interior["next"], [interior["seeds"][0]])
        self.assertIsNone(interior["blocked"])
        self.assertEqual(interior["previous"], result)
        repeated = self.collect(self.trials(self.proposal("black_endpoint", 1., [key]), [key]), previous=result)
        self.assertEqual(repeated["next"], [])
        self.assertFalse(repeated["blocked"]["3"][key]["can_widen"])
        self.assertEqual(repeated["blocked"]["3"][key]["kind"], "search")

    def test_passes_through_successful_collection_without_retry(self):
        result = self.collect(self.trials())
        unused = []
        for i in range(place.STARTS):
            with patch.object(place, "training", side_effect=AssertionError("Unexpected training")):
                unused.append(place.place(SimpleNamespace(index=i), result))
        self.assertEqual(self.collect(unused, previous=result), result)

    def test_b22_starts_reset_follow_and_inactive_regional_slot(self):
        design = model.design()
        old = design.origin.copy()
        old[[model.FOLLOW, model.HIGHLIGHT]] = .21, .76
        data = (object(),)
        with patch.object(place.b25_place, "training", return_value=([("xyz", old, data, 2.)], [{}])):
            d, rows, _ = place.training(SimpleNamespace(continuous=None, fits=None))
        unit = rows[0][1]
        np.testing.assert_array_equal(unit[[model.FOLLOW, model.HIGHLIGHT]],
                                      d.origin[[model.FOLLOW, model.HIGHLIGHT]])
        self.assertEqual(rows[0][2:], (data, 2.))

    def test_fixed_follow_starts_keep_fitted_follow(self):
        design = model.design()
        fit_unit = design.origin.copy()
        fit_unit[model.FOLLOW] = .71
        info = {"grade": "example"}
        previous = {"inputs": [info], "next": [{"design": place.b25_model.design().fields()}]}
        fit = dict(inputs=info, mode="xyz", code=design.key, design=design.fields(),
                   budget=list(place.b25_fit.BUDGET), fit=dict(
                       unit=fit_unit.tolist(), penalty_weight=place.b22_fit.TRAVEL_WEIGHT, normalizer=2.))
        with patch.object(place.b25_place, "training",
                          return_value=([("xyz", design.origin, (), 2.)], [info])), \
                patch.object(place.run, "read", side_effect=[previous, fit]):
            _, rows, _ = place.training(SimpleNamespace(continuous=Path("seed"), fits=Path("fits")))
        np.testing.assert_array_equal(rows[0][1], fit_unit)
