"""Matched origins, radial contrast monotonicity and inverse coverage at slider limits."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_appearance as law, alt_appearance_checks as checks, alt_model as fit, stages,
)


def chart():
    j, c = np.meshgrid([-250., -65., -.001, 0., .001, 20., 65., 250.], [0., .05, 5., 90., 400.])
    return jnp.asarray(np.stack((j, .6 * c, -.8 * c), axis=-1).reshape(-1, 3))


def settings(design, side, slope):
    z = design.origin.copy()
    z[[law.A, law.P, law.Q, law.K, law.S]] = [side, 1. - side, 1., side, slope]
    if "sat-split" in design.ids:
        z[law.HIGH] = 1. - side
    return fit.decode(z, design.mask("xyz"), design)


def designs():
    return [*fit.initial("appearance"), *(fit.Design.make({"appearance": pair}) for pair in (
        ("sat-none", "comp-off"), ("sat-gain", "comp-asinh"), ("sat-dual", "comp-strength-only"),
        ("sat-shared", "comp-round", "compression-first"), ("sat-fixed-10", "comp-soft", "compression-first")))]


class AppearanceTest(unittest.TestCase):
    def test_matched_origins_and_signed_inverse(self):
        changes = {"sat-split": 1, "sat-unified": -1, "sat-shared": -1, "sat-none": -2, "sat-gain": -1,
                   "sat-smooth-fixed": -1, "sat-low": -1, "sat-high": -1, "comp-off": -3,
                   "comp-slope-zero": -1, "comp-strength-only": -2}
        points = chart()
        for design in [fit.BASELINE, *designs()]:
            options = design.ids
            with self.subTest(options=options):
                active = design.mask("xyz")
                delta = sum(-1 if k.startswith(("sat-fixed-", "comp-knee-")) else changes.get(k, 0)
                            for k in options)
                self.assertEqual(int(active.sum() - fit.BASELINE.mask("xyz").sum()), delta)
                reset = fit.decode(design.origin, active, design)
                np.testing.assert_allclose(reset, design.reset, atol=1.e-11)
                np.testing.assert_allclose(law.apply(options, reset, points), points, atol=1.e-12)
                grad = jax.grad(lambda t: law.apply(options, t, points).sum())
                self.assertTrue(np.isfinite(grad(reset)).all())
                if active[law.Q]:
                    self.assertNotEqual(float(grad(reset)[law.Q]), 0.)
                for side in (0., 1.):
                    for slope in (0., .5, 1.):
                        theta = settings(design, side, slope)
                        power = next((law.compression._POWER[k] for k in options if k in law.compression._POWER), 1.)
                        self.assertEqual(theta[law.Q], 8.**power if active[law.Q] else 0.)
                        np.testing.assert_array_equal(theta[~active], design.reset[~active])
                        mapped = law.apply(options, theta, points)
                        if not options:
                            np.testing.assert_array_equal(mapped, fit.apply("appearance", design, theta, points))
                        np.testing.assert_array_equal(np.sign(mapped[:, 0]), np.sign(points[:, 0]))
                        np.testing.assert_allclose(law.apply(options, theta, mapped, inverse=True),
                                                   points, atol=1.e-8, rtol=1.e-8)
                        self.assertTrue(np.isfinite(grad(theta)).all())

    def test_pivot_and_radial_order(self):
        for design in fit.initial("appearance"):
            options = design.ids
            with self.subTest(options=options):
                for side in (0., 1.):
                    theta = settings(design, side, .5)
                    pivot = checks._pivot(options, theta)
                    p = 100. * stages.chroma_slope.raw_saturation(pivot)
                    c = np.unique(np.r_[0., np.geomspace(1.e-5, 1.e4, 801), p])
                    points = jnp.column_stack((np.full_like(c, 100.), c, np.zeros_like(c)))
                    mapped = law.radial(options, theta, points)
                    self.assertTrue(np.all(np.diff(mapped[:, 1]) > 0.))
                    if "sat-muted-vivid" not in options and not design.key.startswith("sat-gain"):
                        self.assertAlmostEqual(float(mapped[np.searchsorted(c, p), 1]), p)
                    np.testing.assert_allclose(law.radial(options, theta, mapped, inverse=True),
                                               points, atol=1.e-8, rtol=1.e-8)

    def test_slopes_and_replay(self):
        self.assertFalse(fit.compatible("appearance", ("sat-compressed", "sat-unified")))
        points = chart()
        for design in designs():
            with self.subTest(options=design.ids):
                z = design.origin.copy()
                z[[law.A, law.P, law.Q, law.K, law.S]] = [.4, .25, .6, .4, .7]
                theta = fit.decode(z, design.mask("xyz"), design)
                result = checks.screen(design.ids, theta, points, weights=np.arange(len(points)))
                self.assertTrue(result["passed"], result)
                count = int(design.mask("xyz")[[*law.prior.APPEARANCE_INDICES, law.HIGH]].sum())
                self.assertEqual(len(result["overlap"]), count)
                self.assertTrue(all(x is None or 0. <= x <= 1. for x in result["overlap"].values()))
                self.assertGreater(result["neutral_slope"], 0.)
                if design.key in ("sat-compressed", "sat-rational"):
                    self.assertAlmostEqual(result["pivot_slope"], float(theta[law.A]), places=4)
                self.assertEqual(len(checks.curves(design.ids, theta)), 2 if design.key == "sat-unified" else 3)

    def test_reversed_order(self):
        design = fit.Design.make({"appearance": ["comp-root", "sat-gain", "compression-first"]})
        theta = settings(design, 1., .8)
        rows = chart()
        expected = law.radial(design.ids, theta, law.compression.apply(design.ids, theta, rows))
        np.testing.assert_allclose(law.apply(design.ids, theta, rows), expected)
        self.assertFalse(fit.compatible("appearance", ("sat-none", "compression-first")))
        self.assertFalse(fit.compatible("appearance", ("sat-shared", "comp-knee-zero")))

        invalid = jnp.array([[0., 100., 0.]])
        theta = jnp.asarray(fit.BASELINE.reset).at[law.Q].set(1.)
        self.assertFalse(np.isfinite(law.apply(("sat-unified",), theta, invalid, inverse=True)).all())
