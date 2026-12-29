"""B07 local support, edit direction, exact anchors, derivatives and signed inverse."""
from dataclasses import dataclass, replace
from functools import partial
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, alt_tone, b02_tone, b07_tone as tone, control_toning,
)
from color_tools.perceptual_grade_lut_fit.a02_highlights import A02_1000


@dataclass(frozen=True)
class Spec:
    shadow_id: str
    geometry_values: tuple = ()
    beta: float = 2.
    smooth: bool = False
    locations: tuple = A02_1000.locations


_SPECS = [Spec("current"), Spec("off"), Spec("adaptive"), Spec("brightness", (.35, .85))]
_SPECS.extend(Spec(key, fractions, smooth=smooth) for key, fractions in (
    ("local", (.85, .3)), ("detail", (.4, .75)), ("split", (.5, .25)), ("double", (.25, .3, .37))
) for smooth in (False, True))
_TARGET = alt_order_knots.knots(A02_1000.locations)[0]
_SIGNED = jnp.array([[0., 0., 0.], [.2, 1., -.1], [-3., .05, -.2], [2.4, .1, .1],
                     [0., -1., 6.], [40., 100., 4.], [100., 0., 0.], [2000., 500., 25.]])
_RESET = jnp.asarray(np.r_[A02_1000.reset, 0., 0., 0.])


def settings(q, other=0., mid=-1.):
    theta = _RESET.at[9:12].set(control_toning.nits([11., 67., 184.]))
    return theta.at[alt_tone.SHADOW].set(q).at[-1].set(other).at[alt_tone.FIT].set(mid)


@partial(jax.jit, static_argnums=0)
def _roundtrip(spec, theta):
    p = tone.prepare(theta, _TARGET, spec)
    probes = tone.probes(spec, theta)
    rows = tone.apply(theta, _SIGNED, p)
    restored = tone.apply(theta, rows, p, inverse=True)
    return probes, restored


class ShadowToneTests(TestCase):
    def test_exact_reset_tails_join_derivatives_and_inversion(self):
        for spec in _SPECS:
            for sign in (-1., 1.):
                with self.subTest(spec=spec, sign=sign):
                    q = 0. if spec.shadow_id == "off" else sign * 3.
                    other = -sign * (2. if spec.shadow_id == "brightness" else 3.)
                    theta = settings(q, other, sign * 3.)
                    (error, jump, slope, recovered), rows = _roundtrip(spec, theta)
                    self.assertLess(error, 1.e-8)
                    self.assertLess(jump, 1.e-7)
                    self.assertGreater(slope, 0.)
                    self.assertLess(recovered, 2.e-8)
                    np.testing.assert_allclose(rows, _SIGNED, atol=1.e-9, rtol=1.e-9)
            p = tone.prepare(_RESET, _TARGET, spec)
            h = jnp.geomspace(1.e-6, 350., 513)
            np.testing.assert_allclose(tone.remap(h, p), h, atol=1.e-12)

    def test_current_and_disabled_controls(self):
        h = jnp.linspace(0., 200., 501)
        theta = settings(2.5)
        for key, baseline in (("current", theta), ("off", settings(0.))):
            expected = b02_tone.remap(h, b02_tone.prepare(baseline, _TARGET, 12), 12)
            actual = tone.remap(h, tone.prepare(theta, _TARGET, Spec(key)))
            np.testing.assert_array_equal(actual, expected)

    def test_confined_response_and_independent_directions(self):
        for spec in _SPECS:
            p = tone.prepare(settings(0.), _TARGET, spec)
            spans = tone.supports(spec, _TARGET)
            for i, (lo, pivot, hi) in enumerate(spans):
                with self.subTest(spec=spec, slider=i):
                    sample = jnp.r_[jnp.linspace(.01, .99, 81) * (pivot - lo) + lo,
                                    jnp.linspace(.01, .99, 81) * (hi - pivot) + pivot,
                                    .5 * lo, hi + 10.]
                    h = b02_tone.remap(sample, p[:4], 12, inverse=True)
                    mask, sign = tone.intent(p, h, second=bool(i))
                    before = tone.remap(h, p)
                    for amount in (-1.5, 1.5):
                        theta = settings(0., amount) if i else settings(amount)
                        result = tone.remap(h, tone.prepare(theta, _TARGET, spec))
                        np.testing.assert_allclose(result[~mask], before[~mask], atol=1.e-11)
                        self.assertTrue(jnp.all((amount * sign * (result - before))[mask] > 0.))
                    self.assertEqual(int(mask.sum()), 162)
                    if spec.shadow_id == "brightness" and i == 1:
                        self.assertTrue(jnp.all(sign[mask] > 0.))
                    else:
                        self.assertTrue(jnp.all(sign[:81] < 0.))
                        self.assertTrue(jnp.all(sign[81:162] > 0.))

    def test_continuous_geometry_differentiation(self):
        h = jnp.geomspace(.11, 90., 200)
        for spec in _SPECS:
            if not spec.geometry_values:
                continue
            with self.subTest(spec=spec):
                values = jnp.r_[.9, -.8, jnp.array(spec.geometry_values)]
                def evaluate(v):
                    prepared = tone.prepare(settings(v[0], v[1]), _TARGET, spec, geometry=v[2:])
                    return jnp.sum(tone.remap(h, prepared))

                derivative = np.asarray(jax.grad(evaluate)(values))
                self.assertTrue(np.all(np.isfinite(derivative)))
                for i, delta in enumerate(1.e-6 * np.eye(len(values))):
                    finite = (evaluate(values + delta) - evaluate(values - delta)) / 2.e-6
                    np.testing.assert_allclose(derivative[i], finite, atol=2.e-5, rtol=1.e-5)

    def test_smooth_edit_has_zero_curvature_at_pivot_and_edges(self):
        spec = Spec("local", (.5, .7), smooth=True)
        for q in (-3., 3.):
            edit, = tone.prepare(settings(q), _TARGET, spec)[4]
            second = jax.grad(jax.grad(lambda x: tone._edit(x, edit)))
            np.testing.assert_allclose(jax.vmap(second)(edit.source), 0., atol=1.e-12)
            self.assertRaises(ValueError, tone.prepare, settings(q), _TARGET,
                              replace(spec, shadow_id="brightness"))
