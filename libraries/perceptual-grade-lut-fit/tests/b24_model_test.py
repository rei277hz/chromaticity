"""C2 fitter contract, including derivatives through the signed RGB split."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, b22_model, b24_capacity as output
from color_tools.perceptual_grade_lut_fit import b24_model as model, chart, linear


class C2ModelTests(unittest.TestCase):
    def test_physical_controls(self):
        d = model.design()
        self.assertEqual(d.key, model.CODE)
        self.assertNotEqual(d.key, b22_model.design().key)
        self.assertEqual(model.Design.read(d.fields()), d)
        self.assertEqual((model.DENSITY_MIN, model.DENSITY_MAX), (-.626, 1.))
        for mode, count in (("xyz", 60), ("aces", 63)):
            active = d.mask(mode)
            self.assertEqual(active.sum(), count)
            np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10)
            for z, limit in ((0., model.DENSITY_MIN), (1., model.DENSITY_MAX)):
                unit = d.origin.copy()
                unit[model.OUTPUT] = z
                controls = model.controls(d, model.decode(unit, active, d), mode)
                self.assertEqual(len(controls["grade"]), 60)
                if mode == "xyz":
                    self.assertIsNone(controls["output"])
                else:
                    params = controls["output"]
                    self.assertEqual(list(params), ["compression_strength", "compression_knee", "compression_density"])
                    np.testing.assert_allclose(list(params.values()), [z, z * model.KNEE_MAX, limit],
                                               rtol=0., atol=1.e-15)

    def test_split_and_no_positive_signal_in_each_gamut(self):
        rgb = np.array([[-.3, .04, 1.], [-.1, .04, 1.], [0., .04, 1.],
                        [-.4, -.3, -.2], [0., 0., 0.], [.3, .3, .3]])
        for gamut in output.GAMUTS:
            matrix = ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65
            scene = rgb @ np.linalg.inv(matrix).T
            apply = jax.jit(lambda s: output.compress(scene, s, .65, .35, gamut))
            np.testing.assert_array_equal(apply(0.), scene)
            for strength in (.72, 1.):
                mapped = np.asarray(apply(strength)) @ matrix.T
                np.testing.assert_allclose(mapped[:2] - mapped[2], (1. - strength) * np.minimum(rgb[:2], 0.),
                                           atol=1.e-11)
                np.testing.assert_allclose(mapped[3], (1. - strength) * rgb[3] + strength * rgb[3].max(),
                                           atol=1.e-11)
                np.testing.assert_allclose(mapped[4:], rgb[4:], atol=1.e-11)

    def test_signed_blue_recovery_and_density(self):
        # Public fairground sample and positive-XYZ blue with negative J_A.
        xyz = np.array([[2.29702234, -.165475994, 17.48924255], [.00419, .00321, .11743]])
        scene = xyz @ linear.XYZ_D65_TO_AP1.T
        self.assertTrue(np.all(chart.reference_enter(scene)[:, 0] < 0.))
        visible = chart.reference_state(chart.reference_enter(np.maximum(scene, 0.))).q
        apply = jax.jit(lambda d: output.compress(scene, 1., .65, d))
        for density in (0., -.35, .35):
            actual = chart.reference_enter(np.asarray(apply(density)))
            self.assertTrue(np.all(actual[:, 0] > 0.))
            height = chart.reference_state(actual).q[:, 0]
            if density == 0.:
                np.testing.assert_allclose(height, visible[:, 0], rtol=1.e-10)
            else:
                self.assertTrue(np.all((height - visible[:, 0]) * density < 0.))

    def test_split_gradients_at_reset_and_extremes(self):
        scene = jnp.array([[0., 0., 0.], [-1., -.3, -.7], [-.04, 0., 1.], [.25, .25, .25],
                           [.1, .5, .04], [.05, .01, 3.]])
        def loss(pixels, z):
            return output.compress(pixels, *z).sum()

        grad = jax.jit(jax.grad(loss, argnums=(0, 1)))
        for settings in ([0., .65, 0.], [.75, 0., model.DENSITY_MIN], [1., model.KNEE_MAX, 1.]):
            dx, dz = grad(scene, jnp.array(settings))
            self.assertTrue(np.isfinite(dx).all() and np.isfinite(dz).all())
            if settings[0] == 0.:
                np.testing.assert_allclose(dx, 1., atol=1.e-10)
                self.assertGreater(abs(dz[0]), 1.e-8)
                np.testing.assert_array_equal(dz[1:], 0.)
                slope = (loss(scene, [1.e-6, .65, 0.]) - scene.sum()) / 1.e-6
                np.testing.assert_allclose(dz[0], slope, rtol=1.e-5)

    def test_output_after_open_grade_and_fitting_derivatives(self):
        d = model.design()
        backend = model.Backend(d)
        scene = np.array([[.6, .5, .02], [.05, .15, 1.], [.25, .25, .25]])
        unit = d.origin.copy()
        unit[0] += .05
        unit[model.OUTPUT] = [.72, .55, .65]
        active = d.mask("aces")
        theta = backend.decode(unit, active, d)
        opened = model.grade(theta, scene, design=d)
        np.testing.assert_array_equal(opened, b22_model.grade(theta, scene, design=b22_model.design()))
        with self.assertRaisesRegex(ValueError, "inverse"):
            model.grade(theta, scene, design=d, display=True, inverse=True)
        expected = output.compress(opened, *theta[jnp.array(model.OUTPUT)])
        np.testing.assert_allclose(model.grade(theta, scene, design=d, display=True), expected)

        def loss(z):
            theta = backend.decode(z, active, d)
            _, ucs = backend.predict(theta, scene, mode="aces", design=d)
            return jnp.sum(ucs**2)

        grad = jax.jit(jax.grad(loss))
        delta = np.asarray(grad(unit))
        self.assertTrue(np.isfinite(delta).all())
        self.assertTrue(np.all(np.abs(delta[model.OUTPUT]) > 1.e-8))
        reset = np.asarray(grad(d.origin))
        self.assertTrue(np.isfinite(reset).all())
        self.assertGreater(abs(reset[model.STRENGTH]), 1.e-8)
