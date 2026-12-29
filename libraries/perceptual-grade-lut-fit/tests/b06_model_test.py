"""B06 physical controls, matched replay, exact Tone knots and signed Black Level."""
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_black, alt_order_knots, alt_tone, b02_model, b02_tone, b05_model, b06_model as model,
    control_appearance as app, control_landmarks, f9_model,
)


def _decoded(d, z, mode="xyz"):
    return model.decode(z, d.mask(mode), d)


class ModelTests(TestCase):
    def test_control_budgets_and_reset(self):
        designs = ([model.Design(tone_id=k) for k in model.TONES]
                   + [model.Design(regional_id=k) for k in model.REGIONAL_LIMITS]
                   + [model.Design(appearance_id=k) for k in model.APPEARANCES]
                   + [model.Design(tone_id="swap-peak", regional_id="odds2", appearance_id="pivot")])
        for d in designs:
            with self.subTest(key=d.key):
                self.assertEqual(model.Design.read(d.fields()), d)
                self.assertTrue(((0. <= d.origin) & (d.origin <= 1.)).all())
                indices = model.controls(d)
                delta = int(d.tone_id in ("black", "white", "peak")) - int(d.tone_id == "no-mid")
                delta += {"pivot": 1, "fixed-knee": -1, "fixed-density": -1,
                          "strength-only": -2}.get(d.appearance_id, 0)
                self.assertEqual(len(indices), 13 + delta)
                self.assertEqual(len(set(d.names()[i] for i in indices)), len(indices))
                self.assertIn(app.FOLLOW, indices)
                self.assertIn(len(d.origin) - 2, indices)
                for mode, count in (("xyz", 63), ("aces", 67)):
                    active = d.mask(mode)
                    self.assertTrue(active[list(indices)].all())
                    self.assertEqual(int(active.sum()), count + delta)
                    np.testing.assert_allclose(_decoded(d, d.origin, mode), d.reset, atol=1.e-11, rtol=1.e-11)

    def test_base_matches_b05_pixels_in_both_modes(self):
        d = model.Design()
        old = b05_model.Design(12, locations=d.locations, saturation=d.saturation, spacing=5)
        scene = np.geomspace(.00001, 21., 129)[:, None] * np.array([.56, .13, .29])
        z = d.origin.copy()
        z[list(model.controls(d))] = np.linspace(.13, .92, len(model.controls(d)))
        for display, mode in ((False, "xyz"), (True, "aces")):
            for point in (old.origin, z):
                theta = b02_model.decode(point, old.mask(mode), old)
                moved = _decoded(d, d.transport(point, mode), mode)
                np.testing.assert_allclose(moved, theta, atol=1.e-11, rtol=1.e-11)
                expected = b02_model.grade(theta, scene, design=old, display=display)
                actual = model.grade(moved, scene, design=d, display=display)
                np.testing.assert_allclose(actual, expected, atol=1.e-11, rtol=1.e-11)

    def test_extended_and_replaced_controls_have_expected_travel(self):
        for key in ("base", "sc4", "sc5", "sc6", "high40"):
            d = model.Design(tone_id=key)
            lo, hi = (_decoded(d, np.full_like(d.origin, unit)) for unit in (0., 1.))
            self.assertAlmostEqual(float(lo[alt_tone.SHADOW]), -int(key[2:]) if key.startswith("sc") else -3.)
            self.assertAlmostEqual(float(hi[alt_tone.SHADOW]), 3.)
            self.assertAlmostEqual(float(hi[11]), 40000. if key == "high40" else 10000.)
        for key, limit in model.REGIONAL_LIMITS.items():
            d = model.Design(regional_id=key)
            z = d.origin.copy()
            z[app.FOLLOW], z[-2] = 0., 1.
            np.testing.assert_allclose(np.asarray(_decoded(d, z))[[app.FOLLOW, -2]], [-limit, limit])

    def test_endpoint_edits_change_only_the_declared_tangent_and_continue_on_the_tail(self):
        for name, endpoint in (("black", 0), ("white", 3), ("peak", 4)):
            for prefix in ("", "swap-"):
                d = model.Design(tone_id=prefix + name)
                knots = alt_order_knots.knots(d.locations)
                z = d.origin.copy()
                z[[9, 10, 11, alt_tone.SHADOW, alt_tone.FIT]] = [.48, .6, .35, .29, .75]
                theta = _decoded(d, z)
                self.assertAlmostEqual(float(theta[alt_tone.FIT]), 0. if prefix else 1.5)
                neutral = np.asarray(b02_tone.prepare(theta, knots[0], 12)[3])
                for unit, stops in ((0., -3.), (1., 3.)):
                    z[-1] = unit
                    fit, _ = model.prepare(_decoded(d, z), knots, d)
                    source, target, _, slopes = fit
                    expected = neutral.copy()
                    expected[endpoint] *= 2.**stops
                    np.testing.assert_allclose(slopes, expected, rtol=1.e-12)
                    grid = jnp.r_[source, source[-1] * 1.001, source[-1] * 2.]
                    curve = lambda x: b02_tone.remap(x, fit, 12)
                    values, deriv = jax.jvp(curve, (grid,), (jnp.ones_like(grid),))
                    np.testing.assert_allclose(values[:5], target, atol=1.e-11)
                    np.testing.assert_allclose(deriv, np.r_[expected, expected[-1], expected[-1]], atol=1.e-11)
                    np.testing.assert_allclose(b02_tone.remap(values, fit, 12, inverse=True), grid, atol=1.e-10)

    def test_signed_black_at_both_limits_attains_slope_floor_and_inverts(self):
        d = model.Design(tone_id="signed")
        knots = alt_order_knots.knots(d.locations)
        x = knots[3][0] * jnp.linspace(-1.25, 1.25, 641)
        rows = jnp.stack((x, .1 * x, -.3 * x), axis=1)
        z = d.origin.copy()
        for unit in (0., .5, 1.):
            z[alt_black.LEVEL] = unit
            physical = model.settings(_decoded(d, z), knots, d)
            level = (2. * unit - 1.) * f9_model.maximum(d)
            self.assertAlmostEqual(float(physical[alt_black.LEVEL]), level)

            def lift(points):
                return model.advance("B", physical, points, knots, d)

            mapped, derivative = jax.jvp(lift, (rows,), (jnp.ones_like(rows),))
            self.assertAlmostEqual(float(mapped[len(rows) // 2, 0]), level)
            self.assertAlmostEqual(float(derivative[:, 0].min()), 1. if unit == .5 else d.floor)
            restored = model.advance("B", physical, mapped, knots, d, inverse=True)
            np.testing.assert_allclose(restored, rows, atol=1.e-11)

    def test_physical_edit_preserves_neighbors_even_when_coupled_limits_bind(self):
        d = model.Design(tone_id="peak", regional_id="odds2", appearance_id="pivot")
        active = d.mask("xyz")
        z = d.origin.copy()
        z[9], z[10] = .25, .02
        z[app.KNEE], z[app.SLOPE] = .45, 1.
        original = z.copy()
        before = model.physical(_decoded(d, z), d)
        for index in model.controls(d):
            for value in (0., 1.):
                with self.subTest(name=d.names()[index], value=value):
                    moved = model.edit(d, z, index, value)
                    np.testing.assert_array_equal(z, original)
                    self.assertTrue(((0. <= moved) & (moved <= 1.)).all())
                    after = model.physical(_decoded(d, moved), d)
                    other = active.copy()
                    other[index] = False
                    np.testing.assert_allclose(after[other], before[other], atol=1.e-9, rtol=1.e-9)
                    if value == 1. and index in (9, app.KNEE):
                        self.assertLess(moved[index], 1.)
                        if index == 9:
                            self.assertAlmostEqual(np.diff(control_landmarks.neutral(after[9:11]))[0], .1)
                    else:
                        self.assertAlmostEqual(moved[index], value)
