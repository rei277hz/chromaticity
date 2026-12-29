"""B07 slider budgets, continuous geometry, real Grade rendering and allowed inverses."""
from dataclasses import replace
from itertools import product
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_tone, b02_replay, b06_model, b07_model as model, b07_screen as screen,
    control_appearance as app, f9_place,
)


_SCENE = np.geomspace(.000001, 21., 257)[:, None] * np.array([.56, .13, .29])
_SEEDS = tuple(screen.initial(model.Design()))


class ModelTests(TestCase):
    def test_geometry_roundtrip_and_boundaries(self):
        self.assertEqual(len({d.key for d in _SEEDS}), len(_SEEDS))
        self.assertEqual({d.shadow_id for d in _SEEDS}, model.BOUNDS.keys())
        for d in _SEEDS:
            self.assertEqual(model.Design.read(d.fields()), d)
            domain = model.Domain(d)
            point = domain.unit()
            n = len(d.geometry_values)
            self.assertEqual(len(point), 15 + n)
            native, jac = domain.unpack(point)
            np.testing.assert_allclose(native, domain.base, atol=1.e-12)
            self.assertTrue(domain.valid(native))
            self.assertEqual(np.linalg.matrix_rank(jac), len(point))
            if not n:
                continue
            np.testing.assert_array_equal(jac[:-n, -n:], 0.)
            np.testing.assert_array_equal(jac[-n:, :-n], 0.)
            self.assertEqual(np.linalg.matrix_rank(jac[-n:, -n:]), n)
            for corner in product((0., 1.), repeat=n):
                edge, _ = domain.unpack(np.r_[point[:-n], corner])
                self.assertTrue(domain.valid(edge))
                changed = model.updated(d, edge)
                bounds = model.boundaries(changed, expanded=True)
                for i in range(n):
                    self.assertIn(f"shadow_geometry_{i}", bounds)
                np.testing.assert_allclose(model.Domain(changed).base, edge, atol=1.e-12)
            for bad in ((), (1.1,) * n, (np.nan,) * n):
                self.assertRaises(ValueError, replace, d, geometry_values=bad)
        self.assertRaises(ValueError, model.Design, shadow_id="brightness", geometry_values=(.5, 1.), smooth=True)

    def test_active_controls_start_and_physical_endpoints(self):
        for d in _SEEDS:
            ids = list(d.shadow_indices)
            self.assertEqual(len(ids), 0 if d.shadow_id == "off" else 2 if d.shadow_id in model.PAIRS else 1)
            self.assertEqual(len(model.controls(d)), 12 + len(ids))
            for mode, total in (("xyz", 62), ("aces", 66)):
                active = d.mask(mode)
                self.assertTrue(active[ids].all())
                self.assertEqual(int(active.sum()), total + len(ids))
                self.assertEqual(len(set(np.array(d.names())[active])), total + len(ids))
                np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-11)
                z = d.origin.copy()
                z[[alt_tone.SHADOW, -1, alt_tone.FIT]] = [0., 1., .23]
                warm = screen.warm(d, mode, z)
                self.assertEqual(warm[alt_tone.FIT], .23)
                np.testing.assert_array_equal(warm[[alt_tone.SHADOW, -1]], .5)
            for u in (0., 1.):
                theta = model.decode(np.full_like(d.origin, u), d.mask("aces"), d)
                if not ids:
                    self.assertEqual(float(theta[alt_tone.SHADOW]), 0.)
                for i in ids:
                    bound = 2. if d.names()[i] == "shadow_brightness" else 3.
                    self.assertEqual(float(theta[i]), bound * (2. * u - 1.))

    def test_current_and_off_match_b06_grade(self):
        prior = b06_model.Design()
        for d in (model.Design(), model.Design(shadow_id="off")):
            z = prior.origin.copy()
            z[list(model.controls(prior))] = np.linspace(.15, .9, len(model.controls(prior)))
            for mode in ("xyz", "aces"):
                theta = model.decode(z, d.mask(mode), d)
                original = b06_model.decode(z, prior.mask(mode), prior)
                if d.shadow_id == "off":
                    original = original.at[alt_tone.SHADOW].set(0.)
                np.testing.assert_allclose(theta, original)
                expected = b06_model.predict(original, _SCENE, mode=mode, design=prior)
                actual = model.predict(theta, _SCENE, mode=mode, design=d)
                np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=1.e-10)

    def test_dynamic_geometry_reaches_frozen_pixels(self):
        for name, smooth in (("brightness", False), ("double", True)):
            d = next(d for d in _SEEDS if d.shadow_id == name and d.smooth == smooth)
            domain = model.Domain(d)
            point = domain.unit()
            n = len(d.geometry_values)
            point[-n:] = np.linspace(.31, .6, n)
            point[-n - 4] += .015
            native, _ = domain.unpack(point)
            frozen = model.updated(d, native)
            z = d.origin.copy()
            z[[alt_tone.SHADOW, -1, app.FOLLOW, -2]] = [.29, .86, .75, .21]
            encoded = jnp.asarray(f9_place.hue.encode_destinations(z, f9_place.hue.study.CENTERS))

            def evaluate(v):
                return f9_place._coordinates(encoded, v, _SCENE, "xyz", d, model)

            def loss(v):
                return jnp.sum(evaluate(v)**2)

            theta = model.decode(z, frozen.mask("xyz"), frozen)
            expected = model.predict(theta, _SCENE, mode="xyz", design=frozen)[1]
            np.testing.assert_allclose(evaluate(native), expected, rtol=1.e-9, atol=1.e-9)
            grad = jax.jit(jax.grad(loss))(native)
            self.assertTrue(np.all(np.isfinite(grad)))
            self.assertGreater(np.min(np.abs(grad[-n:])), 1.e-6)

    def test_inverse_loops_are_only_in_smooth_tone(self):
        seen = set()
        for d in _SEEDS:
            if (d.shadow_id, d.smooth) not in seen:
                seen.add((d.shadow_id, d.smooth))
                expected = ("T",) if d.smooth else ()
                self.assertEqual(b02_replay._iterative_inverses(d), expected, d.key)
