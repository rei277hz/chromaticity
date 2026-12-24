"""Compare the offline Tone plots with the fitted stage on neutral rays."""
import json
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, alt_tone, balance_curves, balance_integrated, balance_model, tone,
)


_LAYOUT = (9., 49., *balance_model.LOCATIONS[2:7], 180., *balance_model.LOCATIONS[8:])


class BalanceCurvesTest(unittest.TestCase):
    def test_fitted_mapping_and_spacing_guard(self):
        for model in (balance_model, balance_integrated):
            with self.subTest(model=model.__name__):
                design = model.Design(locations=_LAYOUT)
                theta = design.reset.copy()
                # Exercise the minimum shadow–midtone gap and the narrowest
                # allowed white–highlight interval in both coordinate systems.
                theta[9:12] = [1., 1.001, 203.6]
                theta[alt_tone.FIT], theta[alt_tone.SHADOW] = 1.35, 1.25
                theta = jnp.asarray(theta)
                curve = balance_curves.sample(design, theta)
                json.dumps(curve, allow_nan=False)
                self.assertEqual(curve["points"][0], [0., 0., None, None])
                points = np.asarray(curve["points"], dtype=float)
                knots = np.asarray(curve["knots"])
                np.testing.assert_array_equal(knots[:, 2], [0., 9., 49., 100., 180.])
                self.assertAlmostEqual(knots[2, 0] - knots[1, 0], .1)
                self.assertAlmostEqual(knots[3, 0], 100.)
                self.assertAlmostEqual(knots[-1, 1], 180.)
                self.assertTrue(np.all(np.diff(points[:, :2], axis=0) > 0.))
                np.testing.assert_array_equal(points[np.searchsorted(points[:, 0], knots[:, 0]), :2], knots[:, :2])
                np.testing.assert_array_equal(points[-1, :2], knots[-1, :2])
                if model is balance_model:
                    np.testing.assert_allclose(knots[:, 1], knots[:, 2], atol=1.e-10)
                else:
                    self.assertGreater(abs(knots[1, 1] - knots[1, 2]), .1)

                # Probe between vertices with the actual forward Tone stage.
                levels = alt_order_knots.knots(design.locations)
                x = np.linspace(knots[:-1, 0], knots[1:, 0], 307).ravel()
                rays = jnp.asarray(np.column_stack((x, np.zeros((len(x), 2)))))
                y = np.asarray(model.advance("T", theta, rays, levels, design))[:, 0]
                np.testing.assert_allclose(np.interp(x, points[:, 0], points[:, 1]), y, rtol=0., atol=.015)
                stops = points[points[:, 2] >= -16.]
                self.assertEqual(stops[0, 2], -16.)
                self.assertAlmostEqual(stops[0, 0], 100. * float(tone._neutral_j(203. * 2.**-16)))
                visible = x >= stops[0, 0]
                ev = np.log2(tone._nits_from_j(jnp.array([x[visible], y[visible]]) / 100.) / 203.)
                np.testing.assert_allclose(np.interp(ev[0], stops[:, 2], stops[:, 3]), ev[1], rtol=0., atol=.003)

    def test_report_uses_frozen_units_and_one_curve_per_fit(self):
        exact = balance_model.Design(edits=("drop-tangent",))
        original = balance_integrated.Design(locations=_LAYOUT)
        designs = {exact.key: exact.fields(), "split": {}}
        for implementation in ("inverse-table", "paired-table"):
            designs[original.key + "-" + implementation] = dict(
                original.fields(), fit_key=original.key, implementation=implementation, table={})
        ranking = [{"code": key} for key in designs if key != "split"]
        orders = {}
        for row in ranking:
            design = exact if row["code"] == exact.key else original
            high = design.origin.copy()
            high[11] = 1.
            orders[row["code"]] = {"photo": {"unit": design.origin.tolist()}, "uniform": {"unit": high.tolist()}}
        targets = {mode: {"mode": mode, "orders": orders} for mode in ("xyz", "aces")}
        data = balance_curves.curves({"ranking": ranking, "designs": designs, "targets": targets})
        self.assertEqual(set(data), {exact.key, original.key})
        self.assertNotIn("unit", json.dumps(data, allow_nan=False))
        for design in (exact, original):
            for mode in targets:
                rows = data[design.key][mode]
                self.assertAlmostEqual(rows["photo"]["knots"][-1][0], design.locations[7])
                self.assertAlmostEqual(rows["uniform"]["knots"][-1][0], 100. * float(tone._neutral_j(10000.)))
                self.assertEqual(rows["uniform"]["knots"][-1][2], design.locations[7])
