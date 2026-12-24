"""Settled Toning knots, interpolation shape, opponent coordinates and signed replay."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_model as fit, alt_toning as tint, alt_toning_checks as checks


def neutral(levels):
    return jnp.column_stack((np.asarray(levels), np.zeros((len(levels), 2))))


PAIRS = np.array([[8., -6.], [8., -10.], [-2., -12.], [10., 7.], [3., -5.]])
POINTS = jnp.array([[0., 0., 0.], [0., 3., 7.], [-.001, 8., -4.], [-45., 0., 3.],
                    [7., 10., 4.], [100., 0., 0.], [500., -13., 100.]])


class ToningTest(unittest.TestCase):
    def test_masks_and_signed_points(self):
        changes = {"tint-white": -2, "tint-extend": -2, "tint-shared": -1, "tint-peak": 1}
        for design in [fit.BASELINE, *fit.initial("toning")]:
            options = design.ids
            with self.subTest(options=options):
                mask = design.mask("xyz")
                self.assertEqual(int(mask.sum() - fit.BASELINE.mask("xyz").sum()), changes.get(design.key, 0))
                reset = fit.decode(design.origin, mask, design)
                np.testing.assert_allclose(reset, design.reset, atol=1.e-11)
                np.testing.assert_allclose(tint.apply(options, reset, POINTS), POINTS, atol=1.e-12)
                theta = reset.at[tint.PAIRS].set(PAIRS)
                mapped = tint.apply(options, theta, POINTS)
                np.testing.assert_allclose(tint.apply(options, theta, mapped, inverse=True), POINTS, atol=1.e-11)
                np.testing.assert_array_equal(mapped[:, 0], POINTS[:, 0])
                np.testing.assert_allclose(mapped[:2], POINTS[:2], atol=1.e-13)
                if not options or design.key not in changes:
                    actual = tint.apply(options, theta, neutral(tint.KNOTS[1:]))
                    np.testing.assert_allclose(actual[:, 1:], PAIRS, atol=1.e-12)
                if not options:
                    np.testing.assert_array_equal(mapped, fit.apply("toning", design, theta, POINTS))
                grad = jax.grad(lambda t: tint.apply(options, t, POINTS).sum())
                for settings in (reset, theta):
                    self.assertTrue(np.isfinite(grad(settings)).all())

    def test_shapes_and_reduced_tails(self):
        theta = jnp.asarray(fit.BASELINE.reset).at[tint.PAIRS].set(PAIRS)
        x = tint.KNOTS
        for key, weight in (("tint-log", np.log1p(x[1] / 4.) / np.log1p(x[1])),
                            ("tint-root", .5), ("tint-smooth", .15625), ("tint-quadratic", .0625)):
            sample = neutral([x[1] / 4.])
            np.testing.assert_allclose(tint.apply((key,), theta, sample)[0, 1:], weight * PAIRS[0])
        tail = neutral([2. * x[-1] - x[-2]])
        for key, amount in (("tint-linear-tail", 1.), ("tint-damped-tail", .5)):
            np.testing.assert_allclose(tint.apply((key,), theta, tail)[0, 1:],
                                       PAIRS[-1] + amount * (PAIRS[-1] - PAIRS[-2]))
        rise = (PAIRS[-2] - PAIRS[-3]) * (x[-1] - x[-2]) / (x[-2] - x[-3])
        for key, amount in (("tint-white", 0.), ("tint-extend", 1.), ("tint-shared", -.4)):
            values = theta.at[tint.AMOUNT].set(amount)
            np.testing.assert_allclose(tint.apply((key,), values, tail)[0, 1:], PAIRS[-2] + amount * rise)
        for unit, peak in ((0., 105.), (1., 300.)):
            design = fit.Design.make({"toning": ["tint-peak"]})
            z = design.origin.copy()
            z[tint.PEAK] = unit
            values = fit.decode(z, design.mask("xyz"), design).at[tint.PAIRS].set(PAIRS)
            self.assertEqual(values[tint.PEAK], peak)
            np.testing.assert_allclose(tint.apply(design.ids, values, neutral([peak]))[0, 1:], PAIRS[-1])

    def test_composition_and_influence(self):
        self.assertFalse(fit.compatible("toning", ("tint-white", "tint-damped-tail")))
        self.assertFalse(fit.compatible("toning", ("tint-pchip", "tint-smooth")))
        theta = jnp.asarray(fit.BASELINE.reset).at[tint.PAIRS].set(PAIRS)
        for options in (("tint-pchip",), ("tint-pchip", "tint-root", "tint-damped-tail")):
            for i, (left, right) in enumerate(zip(tint.KNOTS[:-1], tint.KNOTS[1:], strict=True)):
                low, high = np.sort([PAIRS[i - 1] if i else [0., 0.], PAIRS[i]], axis=0)
                y = tint.apply(options, theta, neutral(np.linspace(left, right, 101)))[:, 1:]
                self.assertTrue(np.all(y >= low - 1.e-10) and np.all(y <= high + 1.e-10))
        summary = checks.screen((), theta, neutral(tint.KNOTS), weights=[0., 1., 0., 3., 0., 0.])
        self.assertTrue(summary["passed"], summary)
        np.testing.assert_allclose(summary["mean_pair_sensitivity"], [.25, 0., .75, 0., 0.])
        self.assertEqual(summary["pair_labels"][-1], "Highlights")
        self.assertIsNone(summary["mean_amount_sensitivity"])
        self.assertIsNone(summary["peak_amount_sensitivity"])
        options = ("tint-cone", "tint-shared", "tint-pchip")
        summary = checks.screen(options, theta.at[tint.AMOUNT].set(.5), POINTS)
        self.assertTrue(summary["passed"], summary)
        self.assertEqual(summary["pair_labels"][-1], "White")
        self.assertEqual(len(summary["peak_pair_sensitivity"]), 4)
        self.assertGreater(summary["peak_amount_sensitivity"], 0.)
        self.assertEqual(len(checks.curves(options, theta)), 2)

    def test_shared_highlight_amount_sensitivity(self):
        theta = jnp.asarray(fit.BASELINE.reset).at[tint.PAIRS].set(PAIRS).at[tint.AMOUNT].set(0.)
        mid, white, highlights = tint.KNOTS[-3:]
        step = highlights - white
        rise = np.linalg.norm(PAIRS[-2] - PAIRS[-3]) * step / (white - mid)
        levels = [white, white + .5 * step, -highlights, highlights + step]
        # The last row would have twice the response, but carries no image weight.
        record = checks.screen(("tint-shared", "tint-linear-tail"), theta, neutral(levels), weights=[2., 2., 1., 0.])
        self.assertTrue(record["passed"], record)
        self.assertAlmostEqual(record["mean_amount_sensitivity"], .4 * rise)
        self.assertAlmostEqual(record["peak_amount_sensitivity"], rise)
