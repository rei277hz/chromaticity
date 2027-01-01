"""Cross-stage contracts for JMh placement, warm transfer, confirmation and replay."""
from types import SimpleNamespace
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, b22_fit, jmh_grid, jmh_place, jmh_replay, jmh_result, jmh_round, jmh_screen, jmh_train,
    linear, ok_model, ok_pair, ok_place, ok_train, pg01_matrix, pg01_model, pg01_solver,
)


def settings(d, mode="xyz"):
    unit = d.origin.copy()
    unit[:9] = pg01_matrix.to_unit(linear.DEFAULTS)
    unit[alt_black.LEVEL] = .21
    theta = pg01_solver.physical(unit, d.mask(mode), d, evaluator=ok_model)
    return unit, np.asarray(theta)


class PlacementTests(unittest.TestCase):
    def test_projected_jacobian_and_spacing_cost(self):
        d = ok_place.seed(ok_model.design("jmh"), 3, 0)
        fixed = jmh_place.Layout(0, True).Domain(d)
        x = fixed.unit()
        values, jac = fixed.unpack(x)
        self.assertTrue(fixed.valid(values))
        self.assertEqual(np.linalg.matrix_rank(jac), 11)
        np.testing.assert_array_equal(jac[list(jmh_train.PEAKS)], 0.)
        columns = [(fixed.unpack(x + delta)[0] - fixed.unpack(x - delta)[0]) / 2.e-6
                   for delta in np.eye(11) * 1.e-6]
        np.testing.assert_allclose(jac, np.asarray(columns).T, rtol=2.e-6, atol=1.e-7)
        values[9:13] = [.1, .16, .225, .89]
        cost, grad = jmh_place.smooth(values)
        self.assertGreater(cost, 0.)
        slopes = [(jmh_place.smooth(values + e)[0] - jmh_place.smooth(values - e)[0]) / 2.e-6
                  for e in np.eye(14) * 1.e-6]
        np.testing.assert_allclose(grad, slopes, atol=1.e-10)

    def test_restart_all_seeds_if_even_a_losing_seed_touches_a_limit(self):
        def seeds(n):
            return [dict(id="free", format=jmh_train.FORMAT, inputs=["x"], seed=i, expansion=n,
                         objective=1. + i, artificial=["Black endpoint maximum"] if i == 3 and n < 2 else [])
                    for i in range(4)]
        record = jmh_place.select("free", seeds(0), seeds)
        self.assertEqual(record["history"], [seeds(0), seeds(1)])
        self.assertEqual(record["seeds"], seeds(2))
        self.assertEqual(record["best"], seeds(2)[0])
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            jmh_place.select("free", seeds(0)[:-1], seeds)

    def test_physical_starts_and_peak_contract(self):
        d = ok_model.design("jmh")
        for mode in ("xyz", "aces"):
            for z, start in zip(jmh_train.starts(d, mode), jmh_train.STARTS, strict=True):
                theta = np.asarray(ok_model.decode(z, d.mask(mode), d))
                self.assertAlmostEqual(theta[0], start[0])
                if mode == "aces":
                    np.testing.assert_allclose(theta[[pg01_model.STRENGTH, pg01_model.DENSITY]], start[1:], atol=1.e-12)
                else:
                    np.testing.assert_array_equal(z[~d.mask(mode)], d.origin[~d.mask(mode)])
        record = dict(format=jmh_train.FORMAT, id="fixed", best=dict(layout=list(d.layout)), next=[])
        self.assertEqual(jmh_train.candidate("fixed", record), d)
        self.assertIsNone(jmh_train.candidate("round-3", record))
        record["best"]["layout"][6] += 1.
        with self.assertRaisesRegex(ValueError, "1,000"):
            jmh_train.candidate("fixed", record)
        with self.assertRaisesRegex(ValueError, "shipped"):
            jmh_train.candidate("pg", record)

    def test_warm_screen_and_dynamic_tick_equivalence(self):
        source = ok_model.design("jmh")
        v = jmh_grid._native(jmh_grid._direct(jmh_grid._point(source.layout), 0))
        v[0] = float(ok_model.neutral(1., "jmh"))
        v[7] = 45.
        d = ok_model.design("jmh", v)
        unit, theta = settings(source)
        warm = jmh_screen.transfer(unit, source.layout, v)
        changed = pg01_solver.physical(warm, d.mask("xyz"), d, evaluator=ok_model)
        np.testing.assert_allclose(changed[9:12], theta[9:12])
        self.assertAlmostEqual(ok_model.controls(d, changed, "xyz")["grade"]["merged_black_level"],
                               ok_model.controls(source, theta, "xyz")["grade"]["merged_black_level"])
        with self.assertRaisesRegex(ValueError, "Black lift"):
            jmh_screen.transfer(unit, source.layout, v[:7] + [1.] + v[8:])
        scene = np.array([[.25, .03, -.002], [.4, .21, .42], [1., 2., 3.]])
        xyz = scene @ linear.AP1_TO_XYZ_D65.T
        mass = np.array([3., 1., 2.])
        mse = ok_train.normalization(xyz, xyz * .94, mass)
        goal = np.asarray(ok_train.normalized(ok_train.features(xyz * .94), mse))
        dynamic = float(jmh_replay._loss(jnp.asarray(theta), jnp.asarray(v), scene, goal, mass,
                                        jnp.asarray(mse), mode="xyz", d=source))
        direct = ok_train.normalized(ok_train.features(ok_train.predict(changed, scene, "xyz", d)), mse)
        self.assertAlmostEqual(dynamic, np.average(np.sum((direct - goal)**2, axis=1), weights=mass))
        samples = np.column_stack((scene, np.broadcast_to(mse, scene.shape)))
        rows = [("xyz", unit, (samples, goal, mass), 1.)]
        screen = jmh_screen.Screen(source.layout, [unit], rows, [ok_place.travel(source, .001)], 0, 1)
        self.assertAlmostEqual(screen.scores([v])[0], dynamic)
        self.assertLess(screen.adjust(v), dynamic)


class ConfirmationTests(unittest.TestCase):
    def test_reconstruct_and_reject_leaked_validation(self):
        d = ok_model.design("jmh")
        unit, theta = settings(d)
        info = dict(grade="one", mode="xyz")
        selected = dict(matrix=pg01_matrix.matrix_from_values(theta[:9]), nonlinear=unit[9:])
        optimizer = dict(pilot_steps=b22_fit.PILOT_STEPS, fit_steps=500, pilot=dict(work=[{}]*4),
                         fit=dict(work=[{}]*4, unit=unit, loss=.5, penalty_weight=b22_fit.TRAVEL_WEIGHT),
                         linear=dict(selected=selected))
        controls, _ = ok_train.check_settings(d, "xyz", optimizer)
        losses = dict(train=dict(mix=.5), holdout=dict(mix=.6), uniform_holdout=dict(mix=.9))
        provenance = jmh_train.stamp(d, info, (1., 2., 3.), "fixed")
        row = dict(info, controls=controls, losses=losses, optimizer=optimizer, steps=500)
        data = dict(provenance=provenance, fit=row)
        self.assertEqual(len(jmh_round.fit_row(d, "fixed", data, info, {})["travel"]), 61)
        losses["validation"] = dict(mix=.1)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            jmh_round.fit_row(d, "fixed", data, info, {})
        del losses["validation"]
        optimizer["fit"]["work"].pop()
        with self.assertRaisesRegex(ValueError, "budget"):
            jmh_round.fit_row(d, "fixed", data, info, {})

    def test_merge_independent_replays_requires_matched_weight(self):
        chart = SimpleNamespace(holdout=np.ones(2, bool), region=np.array([0, 1]), regions=["dark", "light"])
        scene = np.array([[-.1, 0., 1.], [1., 2., 3.]])
        records = {}
        for key in ("pg", "fixed"):
            scores = {key: np.array([.5, 1.])}
            probes = dict(inverse={key: {}}, inverse64={key: {}})
            grades, inputs = {}, {}
            for i in range(9):
                mode = "xyz" if i < 2 else "aces"
                inputs[i] = dict(training=dict(mode=mode))
                parts = {s: ok_pair.compare_pixels(chart, scene, np.array([1., 3.]), scores, scores, s, reference=None)
                         for s in ok_pair.SPLITS}
                grades[i] = dict(mode=mode, **parts, **probes)
            records[key] = dict(replay=dict(grades=grades, **probes), inputs=inputs)
        merged = jmh_result.merge_replays(records)
        self.assertAlmostEqual(merged["totals"]["validation"]["balanced"]["double"]["fixed"], .875)
        self.assertEqual(merged["grades"][1]["holdout"]["regions"]["dark"]["pg"], .125)
        grades[1]["holdout"]["signed"]["weight"] = .01
        with self.assertRaisesRegex(ValueError, "weights"):
            jmh_result.merge_replays(records)
