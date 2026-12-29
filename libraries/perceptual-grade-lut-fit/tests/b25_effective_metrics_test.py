"""Check additive frozen-split scores, support and concentration diagnostics."""
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_effective_metrics as metrics


class EffectiveMetricsTests(unittest.TestCase):
    def setUp(self):
        self.before = np.array([[-23., 0., 0.], [0., 1., 0.], [100., 0., -3.]])
        self.target = np.zeros((3, 3))
        self.outputs = dict(b25=[[0., 0., 1.], [2., 0., 0.], [0., 0., 1.]],
                            a02=[[1., 0., 0.], [0., 1., 0.], [0., 0., 2.]])
        self.weights = np.array([1., 1., 2.])
        self.onset = metrics.saturation(self.before)[-1]
        self.result = metrics.score(self.before, self.target, self.outputs, self.weights, onset=self.onset)

    def test_total_and_components(self):
        json.dumps(self.result, allow_nan=False)
        self.assertEqual(self.result["total"]["a02"]["mse"], 2.5)
        self.assertEqual(self.result["total"]["b25"], dict(
            mse=1.75, lightness=1., chromatic=.75,
            delta=-.75, delta_lightness=.75, delta_chromatic=-1.5, percent=-30.))
        self.assertEqual(self.result["count"], 3)
        self.assertAlmostEqual(self.result["effective_samples"], 16. / 6.)
        self.assertEqual(metrics.score(self.before, self.target, self.outputs, 2. * self.weights,
                                       onset=self.onset), self.result)

    def test_every_partition_reconstructs_paired_errors(self):
        for axis, bins in self.result["bins"].items():
            with self.subTest(axis=axis):
                self.assertEqual(sum(row["count"] for row in bins), 3)
                self.assertAlmostEqual(sum(row["mass"] for row in bins), 1.)
                for name, values in self.result["total"].items():
                    for field, value in values.items():
                        self.assertAlmostEqual(sum(row["scores"][name][field] for row in bins), value)
        dark, seam = self.result["bins"]["lightness"][:2]
        self.assertEqual(dark["scores"]["b25"]["percent"], 0.)
        self.assertEqual(seam["scores"]["b25"]["percent"], 30.)
        # The seam is q=1 even though a candidate changed its output hue.
        self.assertEqual(self.result["bins"]["saturation"][-1]["scores"]["b25"]["percent"], 30.)
        self.assertEqual(self.result["histogram"]["mass"][-1], .25)
        self.assertAlmostEqual(sum(self.result["histogram"]["mass"]), 1.)
        below, above = self.result["bins"]["onset"]
        self.assertEqual(below["mass"], .75)  # Equality stays on the uncompressed side.
        self.assertEqual(above["scores"]["b25"]["percent"], 30.)

    def test_signed_lightness_hue_wrap_and_neutrals(self):
        angles = np.deg2rad([0., 30., 90., 150., 210., 270., 330., -1.e-20])
        j = [-5., 0., 1., 10., 25., 50., 80., 150.]
        before = np.column_stack((j, np.cos(angles), np.sin(angles)))
        before[0, 1:] = 0.
        record = metrics.score(before, np.zeros_like(before), {"a02": before}, np.ones(len(before)), onset=.5)
        self.assertEqual([row["count"] for row in record["bins"]["hue"]], [1, 1, 1, 1, 1, 1, 2])
        self.assertEqual([row["count"] for row in record["bins"]["lightness"]], [1] * 7 + [0, 1])

    def test_sparse_joint_cells_identify_dark_saturated_tail(self):
        outputs = dict(self.outputs, no_gain=self.target, no_follow=self.target, projected_fixed=self.target)
        rows = metrics.score(self.before, self.target, outputs, self.weights, onset=self.onset)["joint"]
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(sum(row["mass"] for row in rows), 1.)
        for row in rows:
            self.assertEqual(row["count"], 1)
            self.assertEqual(set(row["scores"]), {"a02", "b25", "no_follow", "projected_fixed"})
        self.assertEqual((rows[0]["ja_bin"], rows[0]["q_bin"], rows[0]["hue"]), (0, 0, "Neutral"))
        self.assertEqual((rows[1]["ja_bin"], rows[1]["q_bin"], rows[1]["hue"]), (0, 4, "Red"))
        self.assertEqual(rows[1]["scores"]["b25"]["percent"], 30.)
        self.assertAlmostEqual(sum(row["scores"]["b25"]["percent"] for row in rows), -30.)

    def test_largest_weighted_changes_can_reverse_the_comparison(self):
        tails = self.result["tails"]["b25"]
        self.assertEqual(tails["top_1"]["delta"], -1.5)
        self.assertEqual(tails["top_1"]["mass"], .5)
        self.assertAlmostEqual(tails["top_1"]["absolute_share"], 2. / 3.)
        self.assertAlmostEqual(tails["top_1"]["remaining_percent"], 150.)
        self.assertEqual(tails["peak"]["ja"], 100.)
        self.assertEqual(tails["peak"]["hue"], 270.)
        self.assertIsNone(tails["top_100"]["remaining_percent"])
        self.assertIsNone(self.result["tails"]["a02"]["peak"])

    def test_reject_bad_split_or_reference(self):
        for weights in ([], [1., 0., 2.], [1., 1., np.nan], self.weights[:2]):
            with self.assertRaises(ValueError):
                metrics.score(self.before, self.target, self.outputs, weights, onset=self.onset)
        for outputs in ({}, {"a02": self.target}, {"a02": [1., 1., 2.]}, {"a02": np.full((3, 3), np.inf)}):
            with self.assertRaises(ValueError):
                metrics.score(self.before, self.target, outputs, self.weights, onset=self.onset)
