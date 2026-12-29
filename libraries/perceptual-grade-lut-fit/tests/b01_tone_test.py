"""B01 parity with Blender's integrated Tone and sensitivities for continuous placement."""
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.b01_trial.reference import ToneSettings, prepare_tone
from color_tools.b01_trial.tone_lookup import build_lookup
from color_tools.b01_trial.tone_profile import build_profile
from color_tools.perceptual_grade_lut_fit import alt_tone, b01_tone as tone, control_appearance
from color_tools.perceptual_grade_lut_fit.a02_highlights import A02_1000


_TARGET = np.array([0., *A02_1000.locations[:2], 100., A02_1000.locations[7]])
_SLOTS = np.array([9, 10, 11, alt_tone.FIT, alt_tone.SHADOW, control_appearance.FOLLOW])
_PREPARE = jax.jit(tone.prepare)
_LEVELS = np.r_[0., np.geomspace(1.e-9, 1.e5, 800)]


def _settings(ev, fit, shadow, follow):
    settings = ToneSettings(input_ev=ev, tone_tangent_stops=fit,
                            shadow_contrast=shadow, color_follows_contrast=follow)
    theta = A02_1000.reset.copy()
    theta[_SLOTS] = (*settings.input_nits, fit, shadow, follow)
    return settings, theta


def _response(controls):
    theta = jnp.asarray(A02_1000.reset).at[_SLOTS].set(controls[:6])
    target = jnp.asarray(_TARGET).at[np.array([1, 2, 4])].set(controls[6:])
    profile = tone.prepare(theta, target)
    points = jnp.array([[0., 0., 0.], [-2., .25, -.33], [0., 5., -1.],
                        [24., -16., 0.], [85., 45., -28.], [234., 0., 0.]])
    return jnp.sum(tone.apply(theta, points, profile))


class B01ToneTests(TestCase):
    def test_blender_parity_and_inverse(self):
        rows = np.array([[0., 0., 0.], [-30., 6., -3.], [0., -8., 1.], [35., 0., 0.],
                         [300., 80., 0.], [1.e-9, 0., 0.]])
        for case in (((0., 0., 0.), 0., 0., 1.), ((.5, 1.5, 2.), .25, 1., .85),
                     ((-2., 1., .5), -4., -2., -1.), ((2., -2., -.8), 4., 2., .25)):
            with self.subTest(case=case):
                settings, theta = _settings(*case)
                original = prepare_tone(settings)
                state = _PREPARE(theta, _TARGET)
                np.testing.assert_allclose(tone.edges(state), original.profile.edges, atol=1.e-11)
                np.testing.assert_allclose(tone.coefficients(state), original.profile.coefficients,
                                           atol=1.e-11, rtol=1.e-11)
                np.testing.assert_allclose(tone.amount(_LEVELS, state), original.follow_amount(_LEVELS),
                                           atol=1.e-11, rtol=1.e-11)
                np.testing.assert_allclose(tone.remap(_LEVELS, state), original.remap(_LEVELS), rtol=1.e-10)
                np.testing.assert_allclose(tone.remap(_LEVELS, state, inverse=True),
                                           original.inverse(_LEVELS), rtol=1.e-10)
                result = tone.apply(theta, rows, state)
                np.testing.assert_allclose(result, original.apply(rows), atol=1.e-10, rtol=1.e-10)
                restored = tone.apply(theta, result, state, inverse=True)
                np.testing.assert_allclose(restored, rows, atol=1.e-9, rtol=1.e-9)

    def test_moving_output_landmarks_and_shadow_support(self):
        settings, theta = _settings((.5, .1, .4), .7, -2., 1.)
        source = prepare_tone(settings).source * 100.
        target = np.array([0., 11.2, 66.3, 100., 173.7])
        profile = build_profile(source, target, .7, -2.)
        expected = build_lookup(profile, source[-1])
        state = _PREPARE(theta, target)
        np.testing.assert_allclose(tone.remap(_LEVELS, state), expected.map(_LEVELS), rtol=1.e-10)
        np.testing.assert_allclose(tone.amount(_LEVELS, state), profile.amount(_LEVELS), atol=1.e-11)
        np.testing.assert_array_equal(tone.remap(source[[0, -1]], state), target[[0, -1]])
        _, derivative = jax.jvp(lambda x: tone.remap(x, state),
                                (state[2][0],), (jnp.ones_like(state[2][0]),))
        np.testing.assert_allclose(derivative, state[2][2], rtol=1.e-10)
        theta[alt_tone.SHADOW] = 2.
        edited = _PREPARE(theta, target)
        upper = np.linspace(100., 300., 201)
        np.testing.assert_array_equal(tone.remap(upper, state, inverse=True),
                                      tone.remap(upper, edited, inverse=True))
        np.testing.assert_array_equal(tone.amount(upper, state), tone.amount(upper, edited))

    def test_active_face_derivative(self):
        gram = jnp.eye(5).at[0, 1].set(.5).at[1, 0].set(.5)
        rhs = jnp.array([2., 0., 0., -2., .5])
        c = tone._project(gram, rhs)
        np.testing.assert_allclose(c, [15./17., -7.5/17., 0., -15./17., .5])
        jac = jax.jacrev(tone._project, 1)(gram, rhs)
        np.testing.assert_allclose(jac, np.diag([0., 1., 1., 0., 1.]))

    def test_forward_and_reverse_gradients(self):
        evaluate = jax.jit(_response)
        grad = jax.jit(jax.grad(_response))
        forward = jax.jit(jax.jacfwd(_response))
        for ev, fit, shadow in (((0., 0., 0.), 0., 0.), ((.5, .1, .4), .7, -.2),
                                ((2., -2., -.8), 4., 2.)):
            _, theta = _settings(ev, fit, shadow, .7)
            inputs = np.r_[theta[_SLOTS], _TARGET[[1, 2, 4]]]
            g = np.asarray(grad(inputs))
            self.assertTrue(np.all(np.isfinite(g)))
            self.assertGreater(np.linalg.norm(g[:3]), 0.)
            np.testing.assert_allclose(g, forward(inputs), atol=1.e-8, rtol=1.e-8)
            if fit == .7:
                for i, delta in enumerate(np.eye(len(inputs)) * 1.e-6):
                    diff = (float(evaluate(inputs + delta)) - float(evaluate(inputs - delta))) / 2.e-6
                    np.testing.assert_allclose(g[i], diff, atol=5.e-6, rtol=1.e-5)
