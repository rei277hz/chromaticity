"""Matched physical starts, signed inverses and differentiation of the response study."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_appearance as study, control_curvature as curvature, control_protection as prior,
    control_toning_search as search, stages,
)


class AppearanceTest(unittest.TestCase):
    def test_baseline_and_matched_starts(self):
        self.assertEqual(len(study.INITIAL), 14)
        scene = np.array([[0., 0., 0.], [.01, .05, .2], [.25, .01, .02], [-.03, .12, .09]])
        for mode in ("xyz", "aces"):
            old = study.FIXED
            jobs = search.tasks([old], mode, starts=study.STARTS)
            for (design,) in study.INITIAL:
                active = design.mask(mode)
                self.assertEqual(design, study.Design.read(design.fields()))
                self.assertEqual(active.sum(), old.count(mode) + design.appearance_count - 5
                                 + int(design.follow == "split"))
                np.testing.assert_allclose(study.decode(design.origin, active, design), design.reset, atol=1.e-11)
                for (_, _, z), (_, _, original) in zip(search.tasks([design], mode, starts=8), jobs, strict=True):
                    self.assertTrue(np.all((0. <= z) & (z <= 1.)))
                    theta = np.asarray(study.decode(z, active, design))
                    before = prior.decode(original, old.mask(mode), old)
                    match = active.copy()
                    match[study.EXPANSION] = False
                    if design.uniform or design.appearance == "muted-vivid":
                        match[[study.CONTRAST, study.PIVOT]] = False
                    if design.appearance == "gain":
                        match[study.SLOPE] = False
                    if design.appearance == "algebraic":
                        self.assertAlmostEqual(theta[study.STRENGTH], float(before[study.STRENGTH]**2))
                        match[study.STRENGTH] = False
                    np.testing.assert_allclose(theta[match], before[match], atol=1.e-11)
                    if design.follow == "split":
                        self.assertEqual(theta[study.FOLLOW], theta[study.EXPANSION])
                if design == study.BASELINE:
                    np.testing.assert_allclose(study.predict(theta, scene, mode=mode, design=design),
                                               prior.predict(before, scene, mode=mode, design=old), atol=1.e-10)

    def test_signed_inverse(self):
        j, c = np.meshgrid([-250., -65., -.001, 0., .001, 20., 65., 250.], [0., .05, 5., 90., 400.])
        points = jnp.array(np.stack((j, .6 * c, -.8 * c), axis=-1).reshape(-1, 3))
        for law in study.APPEARANCES:
            d = study.Design(law)
            np.testing.assert_allclose(study.appearance(points, d.reset, d), points)
            for side in (0., 1.):
                for slope in (0., .5, 1.):
                    z = d.origin.copy()
                    z[list(study.APPEARANCE_INDICES)] = [side, 1. - side, 1., side, slope]
                    theta = study.decode(z, d.mask("xyz"), d)
                    mapped = study.appearance(points, theta, d)
                    np.testing.assert_array_equal(np.sign(mapped[:, 0]), np.sign(points[:, 0]))
                    np.testing.assert_allclose(study.appearance(mapped, theta, d, inverse=True),
                                               points, atol=1.e-8, rtol=1.e-8)
            grad = jax.grad(lambda t: study.appearance(points, t, d).sum())(jnp.array(d.reset))
            self.assertTrue(np.isfinite(grad).all())
            self.assertNotEqual(grad[study.STRENGTH], 0.)
        for law in ("scaled", "algebraic"):
            invalid = stages._shoulder(points[:1, 0], jnp.array([[401., 0.]]), (4., 0., 0.),
                                       compression=law, inverse=True)
            self.assertFalse(np.isfinite(invalid).all())

    def test_follow_inverse(self):
        e = jnp.array([0., .01, .5, 1., 2., 100., 1.e6])
        points = jnp.array([[0., 0., 0.], [0., 17., 1.], [-3., 1., 1.], [65., 17., -1.],
                            [200., 100., 0.], [45., 0., 0.], [-12., -2., -5.]])
        for law in study.FOLLOWS:
            d = study.Design(follow=law)
            theta = d.reset.copy()
            theta[study.FOLLOW], theta[study.EXPANSION] = 1., -.5
            adjusted = study.follow(points, e, theta, law)
            np.testing.assert_allclose(study.follow(adjusted, e, theta, law, inverse=True), points, atol=1.e-11)
            np.testing.assert_allclose(study.parent.brightness(points), study.parent.brightness(adjusted))
            np.testing.assert_array_equal(study.follow_gain(e, d.reset, law), np.ones_like(e))
            gain = study.follow_gain(e, theta, law)
            self.assertEqual(gain[3], 1.)
            if law != "split":
                np.testing.assert_allclose(gain[1:3] * gain[5:3:-1], 1.)
            else:
                self.assertLess(gain[4], 1.)

    def test_laws_and_bounds(self):
        points = jnp.array([[100., 100., 0.], [50., 100., 0.], [0., 100., 0.]])
        for law, expected in (("algebraic", 100. / np.sqrt(5.)),
                              ("scaled", 100. / (1. + 200. / np.array([100., 75., 50.])))):
            d = study.Design(law)
            theta = d.reset.copy()
            theta[study.KNEE], theta[study.STRENGTH] = 0., 4. if law == "algebraic" else 2.
            np.testing.assert_allclose(study.appearance(points, theta, d)[:, 1], expected)
        for law, index in (("extended-contrast", study.CONTRAST), ("extended-strength", study.STRENGTH)):
            d = study.Design(law, "extended")
            theta = study.decode(np.ones_like(d.origin), d.mask("xyz"), d)
            self.assertEqual(theta[index], 8.)
            self.assertEqual(theta[study.FOLLOW], 2.)
        smooth = study.Design("smooth")
        theta = smooth.reset.copy()
        theta[study.CONTRAST] = 3.
        p = points[:, 0] * stages._decode_saturation(theta[study.PIVOT])
        np.testing.assert_allclose(study.radial(points, theta, smooth)[:, 1],
                                   100. * (p + 300.) / (3. * p + 100.))
        theta[study.FOLLOW] = 1.
        self.assertAlmostEqual(float(study.follow_gain(3., theta, "rational")), 1.4)
        self.assertAlmostEqual(float(study.follow_gain(3., theta, "stronger")), 2.**.8)
        self.assertAlmostEqual(float(study.follow_gain(3., theta, "current")), np.sqrt(2.))
        with self.assertRaises(ValueError):
            study.Design("gain", "split")

    def test_gradients_and_scaled_curvature(self):
        d = study.Design("muted-vivid", "rational")
        z = d.origin.copy()
        z[list(study.APPEARANCE_INDICES)] = [.55, .4, .2, .3, .8]
        z[9:11] = [.2, .4]
        scene = np.array([[0., 0., 0.], [.01, .05, .2], [.25, .01, .02], [-.03, .12, .09]])
        weights = np.ones(len(scene))
        blocks = search._blocks((scene, scene, weights), len(scene))
        score = lambda p: search.compiled(p, blocks, mode="xyz", design=d, model=study)
        value, grad = score(z)
        diag = curvature.curvature(z, scene, weights, design=d, mode="xyz", diagonal=True, model=study)
        self.assertTrue(np.isfinite(value) and np.isfinite(grad).all() and np.isfinite(diag).all())
        np.testing.assert_array_equal(diag[~d.mask("xyz")], 0.)
        for index in (*study.APPEARANCE_INDICES, study.FOLLOW):
            self.assertGreater(diag[index], 0.)
            h = np.eye(len(z))[index] * 1.e-6
            np.testing.assert_allclose(grad[index], (score(z + h)[0] - score(z - h)[0]) / 2.e-6,
                                       rtol=1.e-5, atol=1.e-6)
