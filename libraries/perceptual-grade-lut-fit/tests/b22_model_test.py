"""Fitter contract for the B22 Grade and its one forward Output stage."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b16_model, b22_capacity, b22_model as model, b22_spec


class CurrentModelTests(unittest.TestCase):
    def test_active_sliders_and_reset(self):
        d = model.design()
        self.assertEqual(d.path, "shared")
        self.assertEqual(d, model.Design.read(d.fields()))
        self.assertEqual([d.names()[i] for i in model.OUTPUT],
                         ["compression_strength", "compression_knee", "compression_density"])
        for mode, count in (("xyz", 60), ("aces", 63)):
            active = d.mask(mode)
            self.assertEqual(active.sum(), count)
            self.assertFalse(active[b16_model.OUTPUT[2:4]].any())
            np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10)
            for z, limit in ((0., b22_spec.DENSITY_MIN), (1., b22_spec.DENSITY_MAX)):
                unit = d.origin.copy()
                unit[b16_model.OUTPUT] = z
                theta = np.asarray(model.decode(unit, active, d))
                controls = model.controls(d, theta, mode)
                self.assertEqual(len(controls["grade"]), 60)
                if mode == "xyz":
                    self.assertIsNone(controls["output"])
                    np.testing.assert_allclose(theta, d.reset, atol=1.e-10)
                else:
                    self.assertEqual(controls["output"], dict(
                        compression_strength=z, compression_knee=z * b22_spec.KNEE_MAX, compression_density=limit))

    def test_display_only_and_trainable(self):
        d = model.design()
        active = d.mask("aces")
        scene = np.array([[.6, .5, .02], [.05, .15, 1.], [.25, .25, .25]])
        unit = d.origin.copy()
        unit[model.OUTPUT] = [.72, .55, .65]
        theta = model.decode(unit, active, d)
        reference = b16_model.design("original")
        np.testing.assert_array_equal(model.grade(theta, scene, design=d),
                                      model.grade(theta, scene, design=reference))
        with self.assertRaisesRegex(ValueError, "inverse"):
            model.grade(theta, scene, design=d, display=True, inverse=True)
        points = np.array([[50., 70., 110.], [15., -55., 25.]])
        expected = b22_capacity.compress(points, theta[model.KNEE], theta[model.DENSITY], theta[model.STRENGTH])
        np.testing.assert_array_equal(d.finish_chart(theta, points, None), expected)

        def loss(z):
            _, ucs = model.predict(model.decode(z, active, d), scene, mode="aces", design=d)
            return jnp.sum(ucs**2)

        grad = jax.jit(jax.grad(loss))
        delta = np.asarray(grad(unit))
        self.assertTrue(np.isfinite(delta).all())
        self.assertTrue(np.all(np.abs(delta[model.OUTPUT]) > 1.e-8))
        np.testing.assert_array_equal(delta[b16_model.OUTPUT[2:4]], 0.)
        reset_grad = np.asarray(grad(d.origin))
        self.assertTrue(np.isfinite(reset_grad).all())
        self.assertGreater(abs(reset_grad[model.STRENGTH]), 1.e-8)
