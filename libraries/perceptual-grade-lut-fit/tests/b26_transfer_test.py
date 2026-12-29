"""B26 warm donor provenance and separation of response reserve costs."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_transfer as transfer, f9_model


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.d = transfer.b25_model.design()
        donor = transfer.b26_bridge.design(self.d, 18)
        trials = []
        for _, i, unit in transfer.b25_fit.starts(donor, "xyz"):
            # Start 0 wins on raw fit. Start 1 wins on penalized fit.
            trials.append(dict(start=i, iterations=200, initial_unit=unit.tolist(), best_unit=unit.tolist(),
                               loss=1. + i, penalty_cost=3. if i == 0 else 0., objective=4. if i == 0 else 1. + i))
        fit = dict(starts=trials, normalizer=3., penalty_weight=transfer.b22_fit.TRAVEL_WEIGHT,
                   unit=trials[1]["best_unit"], start=1, loss=2., reset_loss=10.)
        self.source = dict(grade=transfer.GRADE, cell=18, fit=fit, inputs={"chart": "training"},
                           design=donor.fields())

    def test_selects_penalized_training_winner_without_evaluation_data(self):
        z = transfer.start(self.d, self.source, self.source["inputs"], 3.)
        np.testing.assert_array_equal(z, self.source["fit"]["unit"])
        self.assertNotEqual(z[0], self.d.origin[0])

    def test_rejects_changed_winner_or_layout(self):
        with self.assertRaisesRegex(ValueError, "source"):
            transfer.start(self.d, dict(self.source, cell=17), self.source["inputs"], 3.)
        with self.assertRaisesRegex(ValueError, "source"):
            transfer.start(self.d, self.source, {"chart": "other"}, 3.)
        self.source["fit"]["start"] = 0
        with self.assertRaisesRegex(ValueError, "training winner"):
            transfer.start(self.d, self.source, self.source["inputs"], 3.)

    def test_no_response_preserves_the_base_travel_cost(self):
        costs = transfer.penalties(self.d, 3.)
        z = self.d.origin.copy()
        z[f9_model._PROTECTION] = .13
        travel = costs["travel_only"].penalty(z)[0]
        native = costs["native"].penalty(z)[0]
        self.assertGreater(travel, 0.)
        self.assertGreater(native, travel)
        reserve = costs["native"]
        self.assertAlmostEqual(native - travel, reserve.scale * reserve.response_cost(z)[0])
        with self.assertRaises(ValueError):
            transfer.penalties(self.d, float("nan"))
