"""Editable pivot, rational and LGG saturation, and B25 Grade integration."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_black, alt_order_knots, alt_toning, b02_color, b25_model
from color_tools.perceptual_grade_lut_fit import b25_saturation_model as model, chart, control_density, control_toning
from color_tools.perceptual_grade_lut_fit import f9_model, stages


_SCENE = np.array([[0., 0., 0.], [.02, .05, .075], [.18, .06, .08], [-.12, .34, .57],
                   [-.18, -.032, -.19], [1., .55, .08], [3., 2., 1.]])
_POINTS = np.array([[0., 0., 0.], [0., 1.e-8, -2.e-8], [0., 2., 3.], [40., 0., 0.],
                    [-8., 0., 0.], [-.012, 3., 4.], [32., .3, -.7], [121., 14., 3.],
                    [-181., -10., 15.]])


def settings(d):
    z = d.origin.copy()
    z[9:12] = d.input_units(np.array([-1.1, .7, -.15]))
    z[alt_toning.PAIRS] = np.linspace(.49, .512, 10).reshape(5, 2)
    z[alt_black.LEVEL] = .045
    z[list(d.regional_indices)] = .72, .31
    z[model.GAIN] = .62
    z[model.CONTRAST] = .8
    z[model.OUTPUT] = .6, .5, .7
    return z


class SaturationTests(unittest.TestCase):
    def test_control_contract_and_neutral_reset(self):
        parent = b25_model.design()
        self.assertFalse(parent.mask("aces")[model.PIVOT])
        for variant in model.PIVOT_VARIANTS:
            with self.subTest(variant=variant):
                d = model.design_from(parent, variant)
                self.assertEqual(d, model.Design.read(d.fields()))
                self.assertEqual(d.fields(), dict(parent.fields(), saturation_variant=variant))
                for mode, count in (("xyz", 61), ("aces", 64)):
                    active = d.mask(mode)
                    self.assertTrue(active[model.PIVOT])
                    self.assertEqual(active.sum(), count)
                    np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10)
                self.assertEqual(model.pivot_value(d.reset, d), parent.locations[10])
                np.testing.assert_allclose(model.apply_saturation(d.reset, _POINTS, design=d), _POINTS, atol=1.e-13)
                z = d.origin.copy()
                for unit, pivot, gain, contrast in ((0., model.PIVOT_MIN, -3., -2.),
                                                    (1., model.PIVOT_MAX, 3., 2.)):
                    z[[model.PIVOT, model.GAIN, model.CONTRAST]] = unit
                    theta = model.decode(z, d.mask("aces"), d)
                    physical = model.controls(d, theta, "aces")["grade"]
                    self.assertAlmostEqual(physical["saturation_pivot"], pivot)
                    self.assertAlmostEqual(physical["saturation_stops"], gain)
                    if variant == "legacy-pivot":
                        self.assertAlmostEqual(physical["saturation_contrast"], .1 if unit == 0. else 4.)
                    else:
                        self.assertAlmostEqual(physical["saturation_contrast_stops"], contrast)

    def test_lgg_control_contract_and_neutral_reset(self):
        parent = b25_model.design()
        d = model.design_from(parent, model.LGG)
        self.assertEqual(d, model.Design.read(d.fields()))
        self.assertEqual(d.fields(), dict(parent.fields(), saturation_variant=model.LGG))
        ids = list(model.LGG_CONTROLS)
        self.assertEqual([d.names()[i] for i in ids],
                         ["saturation_lift_stops", "saturation_gamma_stops", "saturation_gain_stops"])
        self.assertIsNone(model.pivot_value(d.reset, d))
        for mode, count in (("xyz", 61), ("aces", 64)):
            active = d.mask(mode)
            self.assertEqual(active.sum(), count)
            np.testing.assert_array_equal(active[ids], True)
            np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10)
            z = settings(d)
            z[ids] = [0., .375, 1.]
            physical = model.controls(d, model.decode(z, active, d), mode)["grade"]
            np.testing.assert_array_equal([physical[d.names()[i]] for i in ids], [-3., -.75, 3.])
        for inverse in (False, True):
            np.testing.assert_allclose(model.apply_saturation(d.reset, _POINTS, design=d, inverse=inverse),
                                       _POINTS, atol=1.e-13)

    def test_lgg_integral_joins_and_inverse_tangents(self):
        d = model.design(model.LGG)
        theta = jnp.asarray(d.reset).at[jnp.array(model.LGG_CONTROLS)].set(jnp.array([1., -1., 2.]))
        j = -19.
        a, b = -j * stages._decode_saturation(jnp.array([.15, .45]))
        ca = 1.25 * a
        cb = ca + 2.25 * (b - a)

        def forward(c):
            return model.apply_saturation(theta, jnp.array([j, c, 0.]), design=d)[1]

        def inverse(c):
            return model.apply_saturation(theta, jnp.array([j, c, 0.]), design=d, inverse=True)[1]

        np.testing.assert_allclose(jax.vmap(forward)(jnp.array([a, b, b + 2.])),
                                   [ca, cb, cb + 8.], atol=1.e-12)
        np.testing.assert_allclose(jax.vmap(inverse)(jnp.array([ca, cb, cb + 8.])),
                                   [a, b, b + 2.], atol=1.e-12)
        for knot, mapped, slope in ((a, ca, .5), (b, cb, 4.)):
            offsets = jnp.array([-1.e-9, 0., 1.e-9])
            np.testing.assert_allclose(jax.vmap(jax.grad(forward))(knot + offsets), slope, atol=1.e-6, rtol=0.)
            np.testing.assert_allclose(jax.vmap(jax.grad(inverse))(mapped + offsets), 1. / slope, atol=1.e-6, rtol=0.)

    def test_lgg_overlap_and_signed_hdr_round_trip(self):
        d = model.design(model.LGG)
        q = jnp.array([.04, .2, .65])
        c = stages._decode_saturation(q)
        rows = jnp.stack((jnp.ones_like(c), c, jnp.zeros_like(c)), axis=-1)
        for i in model.LGG_CONTROLS:
            theta = jnp.asarray(d.reset).at[i].set(1.)
            moved = model.apply_saturation(theta, rows, design=d)
            np.testing.assert_array_equal(moved[:, 0], rows[:, 0])
            affected = moved[:, 1] > rows[:, 1]
            np.testing.assert_array_equal(affected, [i != model.GAIN, True, True])

        chroma = jnp.r_[0., jnp.geomspace(1.e-10, 1.e12, 301)]
        rays = jnp.stack((-7. * jnp.ones_like(chroma), .6 * chroma, .8 * chroma), axis=1)
        stress = jnp.array([[0., 1.e-8, -2.e-8], [1.e-16, 1.e12, -3.e11], [-1.e12, 1.e-4, -2.e-5]])
        points = jnp.vstack((_POINTS, stress, rays))
        for stops in ((3., -3., 3.), (-3., 3., -3.), (-3., -3., 3.)):
            theta = jnp.asarray(d.reset).at[jnp.array(model.LGG_CONTROLS)].set(jnp.array(stops))
            moved = model.apply_saturation(theta, points, design=d)
            recovered = model.apply_saturation(theta, moved, design=d, inverse=True)
            np.testing.assert_allclose(recovered, points, atol=1.e-12, rtol=1.e-12)
            np.testing.assert_array_equal(moved[:, 0], points[:, 0])
            np.testing.assert_allclose(moved[1:3, 1:], points[1:3, 1:] * 2.**stops[2], atol=1.e-13)
            self.assertTrue(np.all(np.diff(np.asarray(moved[-len(rays):, 1])) > 0.))

    def test_legacy_pivot_matches_original_pixels_when_held_fixed(self):
        parent = b25_model.design()
        d = model.design_from(parent, "legacy-pivot")
        z = settings(d)
        for mode in ("xyz", "aces"):
            theta = model.decode(z, d.mask(mode), d)
            ref = b25_model.decode(z, parent.mask(mode), parent)
            expected = b25_model.grade(ref, _SCENE, design=parent, display=mode == "aces")
            actual = model.grade(theta, _SCENE, design=d, display=mode == "aces")
            np.testing.assert_allclose(actual, expected, atol=1.e-12, rtol=1.e-12)
        np.testing.assert_allclose(model.before_saturation(theta, _SCENE, design=d),
                                   model.before_saturation(ref, _SCENE, design=parent), atol=1.e-12)
        np.testing.assert_array_equal(d.finish_chart(theta, _POINTS, None), parent.finish_chart(ref, _POINTS, None))

    def test_rational_crossing_monotonicity_and_signed_geometry(self):
        d_ja = model.design("rational-ja")
        d_hk = model.design("rational-hk")
        z = settings(d_ja)
        theta = model.decode(z, d_ja.mask("xyz"), d_ja)
        q = model.pivot_value(theta, d_ja)
        r = stages._decode_saturation(q)
        pivot = jnp.array([[-25., 25. * r, 0.], [5., 5. * r, 0.]])
        ja = model.apply_saturation(theta, pivot, design=d_ja)
        np.testing.assert_allclose(ja[:, 1], pivot[:, 1] * jnp.exp2(theta[model.GAIN]), atol=1.e-12)

        for k in (-2., 0., 2.):
            moved_theta = theta.at[model.CONTRAST].set(k)
            for d in (d_ja, d_hk):
                moved = model.apply_saturation(moved_theta, _POINTS, design=d)
                inverse = model.apply_saturation(moved_theta, moved, design=d, inverse=True)
                np.testing.assert_allclose(inverse, _POINTS, atol=1.e-12, rtol=1.e-12)
                np.testing.assert_array_equal(jnp.sign(moved[:, 0]), np.sign(_POINTS[:, 0]))
                if d == d_ja:
                    np.testing.assert_array_equal(moved[:, 0], _POINTS[:, 0])
                else:
                    np.testing.assert_allclose(control_toning.brightness(moved),
                                               control_toning.brightness(_POINTS), atol=1.e-12)
                c = jnp.r_[0., jnp.geomspace(1.e-8, 1.e5, 301)]
                points = jnp.stack((-7. * jnp.ones_like(c), c, jnp.zeros_like(c)), axis=1)
                y = b02_color.saturation(model.apply_saturation(moved_theta, points, design=d))
                self.assertTrue(np.all(np.diff(y) > 0.))
            ja = model.apply_saturation(moved_theta, _POINTS, design=d_ja)
            hk = model.apply_saturation(moved_theta, _POINTS, design=d_hk)
            np.testing.assert_allclose(b02_color.saturation(ja), b02_color.saturation(hk), atol=1.e-14)

    def test_finite_jacobians_at_black_and_neutral(self):
        points = jnp.asarray(_POINTS)
        ids = jnp.array([model.CONTRAST, model.GAIN, model.PIVOT])
        for variant in model.VARIANTS:
            d = model.design(variant)
            theta = model.decode(settings(d), d.mask("xyz"), d)
            for inverse in (False, True):
                def convert(rows, knobs):
                    return model.apply_saturation(theta.at[ids].set(knobs), rows, design=d, inverse=inverse)

                jacobian_input, jacobian_controls = jax.jacrev(convert, argnums=(0, 1))(points, theta[ids])
                self.assertTrue(np.all(np.isfinite(jacobian_input)))
                self.assertTrue(np.all(np.isfinite(jacobian_controls)))
                np.testing.assert_array_equal(np.asarray(jacobian_controls)[[0, 3, 4]], 0.)

    def test_full_signed_roundtrip_and_forward_trace(self):
        for variant in model.VARIANTS:
            with self.subTest(variant=variant):
                d = model.design(variant)
                z = settings(d)
                z[model.PIVOT] = .74
                theta = model.decode(z, d.mask("xyz"), d)
                opened = model.grade(theta, _SCENE, design=d)
                recovered = model.grade(theta, opened, design=d, inverse=True)
                np.testing.assert_allclose(recovered, _SCENE, atol=1.e-9, rtol=1.e-9)
                knots = alt_order_knots.knots(d.locations)
                before = model.before_saturation(theta, _SCENE, design=d, knots=knots)
                after = model.apply_saturation(theta, before, design=d)
                final = f9_model.advance("E", theta, after, knots, d)
                expected = stages.output(chart.close(final), theta[control_density.OUTPUT], limit_to_gamut=False)
                np.testing.assert_allclose(opened, expected, atol=1.e-12, rtol=1.e-12)
