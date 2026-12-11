import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import cube, joint, linear, metric, objective, optimizer, oracle


class JointFitTests(unittest.TestCase):
    def test_forward_and_native_gradient(self):
        scene = linear.cineon_to_ap1(cube.coordinates(5))
        theta = joint.DEFAULTS + np.array([
            -.4, .005, -.003, .02, -.04, 10., -1., 2., -1., 2., 5., -13., 180., .1, .45, -50.])
        codes, target = oracle.replay(theta, scene)
        np.testing.assert_allclose(objective.shape(theta, scene), codes**2.4, atol=5e-5)
        np.testing.assert_allclose(metric.ucs(objective.shape(theta, scene)), target, atol=.01)

        # Use interior display samples for a centered derivative of every slider.
        ap1 = np.array([[.15, .21, .14], [.29, .35, .40], [1.3, 1.04, .64],
                        [.12, .16, .20], [.61, .47, .31]])
        target = metric.reference_ucs(np.full_like(ap1, .18))
        _, gradients = objective.slider_gradients(theta, ap1, target)
        steps = np.array([.01, .0001, .0001, .01, .01, .1, .1, .1, .1,
                          .01, .1, .1, 1., .005, .001, .1]) * .01
        import jax
        forward = jax.jit(objective.loss)
        finite = [float(forward(theta + d, ap1, target) - forward(theta - d, ap1, target))
                  for d in np.diag(steps)]
        np.testing.assert_allclose(list(gradients.values()), finite / (2 * steps), rtol=4e-4, atol=3e-5)

    def test_joint_starts_and_previous_linear_seed(self):
        starts = optimizer.initial_points("linear-tone")
        self.assertEqual(starts.shape, (32, 16))
        self.assertTrue(np.all((0 <= starts) & (starts <= 1)))
        np.testing.assert_allclose(joint.from_unit(starts[0]), joint.DEFAULTS, atol=1e-10)
        seed = np.asarray(joint.from_unit(starts[1]))
        np.testing.assert_allclose(seed[:9], optimizer.BASELINE_LINEAR, atol=1e-10)
        np.testing.assert_allclose(seed[9:], joint.DEFAULTS[9:], atol=1e-10)
