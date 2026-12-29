"""B26 winner selection and matched support diagnostics."""
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_confirm as confirm


class ConfirmTests(TestCase):
    def test_protection_measures_actual_ucs_motion_on_both_sides(self):
        points = np.zeros((2, 3))
        ends = np.array([[[3., 4., 0.], [0., 0., 0.]], [[0., 0., 0.], [0., 1., 0.]]])
        measured = confirm.protection(points, ends, np.array([1., 4.]))
        np.testing.assert_allclose(measured["shares"], [5. / 7., 2. / 7.])
        self.assertEqual(confirm.protection(points, ends * 0., np.ones(2))["shares"], [0., 0.])

    def test_skip_requires_no_selected_model(self):
        self.assertIsNone(confirm.select(dict(next=[], winner=None)))
        self.assertIn("Skipped", "\n".join(confirm.summary(dict(skipped=True))))
        with self.assertRaisesRegex(ValueError, "placement"):
            confirm.select(dict(next=[], winner="unexpected"))

    def test_only_the_selected_layout_can_be_replayed(self):
        entry = dict(variant="original", label="test", design=confirm.b25_model.design().fields(), inputs=[])
        d = confirm.b26_fit.design(entry)
        row = dict(name="test", design=d.fields(), inputs=[], grades=dict.fromkeys(confirm.b25_effective.GRADES))
        selection = dict(next=[entry], winner="test", models=[row])
        self.assertEqual(confirm.select(selection)[0], d)
        row["design"]["law"] = "precision"
        with self.assertRaisesRegex(ValueError, "placement"):
            confirm.select(selection)

    def test_old_and_new_hotspots_use_identical_coordinates(self):
        # The first and second rows differ only in AP1 sign. At J_A=80
        # yellow is still in the sector but outside the middle interval.
        before = np.array([[50., 0., 1.], [50., 0., 1.], [80., 0., 1.], [10., 0., 0.]])
        scene = np.ones_like(before)
        scene[1, 0] = -.01
        target = np.tile([5., 1., 0.], (4, 1))
        predictions = {k: target.copy() for k in ("a02", "b25", "winner")}
        predictions["a02"][:, 0] += 1.
        predictions["b25"][0, 0] += 2.
        predictions["winner"][1, 1] = -1.
        predictions["winner"][2, 1] += 1.
        result = confirm.compare(before, scene, target, predictions, np.array([1., 2., 3., 4.]), .5)
        rows = {r["label"]: r for r in result["focus"]}
        self.assertAlmostEqual(rows["AP1 nonnegative yellow"]["mass"], .4)
        self.assertAlmostEqual(rows["AP1 nonnegative yellow · J_A 50–80"]["mass"], .1)
        self.assertAlmostEqual(rows["AP1 negative channel"]["winner"]["parts"]["hue"], 80.)
        for key in ("b25", "winner"):
            self.assertAlmostEqual(sum(r[key]["percent"] for r in result["joint_ap1"]), rows["All"][key]["percent"])
        labels = result["highlight"]
        self.assertTrue(any("negative channel" in k and "New losses" in v for k, v in labels.items()))
        self.assertTrue(any("nonnegative" in k and "Old losses" in v for k, v in labels.items()))
