"""Matched S3 transfers, independent shadow travel and the fitted regional pixel law."""
from dataclasses import replace
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, b02_color, b02_replay, b06_search, b07_model, b08_model, b09_model as model,
    control_appearance as app, control_density, control_landmarks, control_toning, f9_model,
)


def _decoded(d, z, mode="xyz"):
    return model.decode(z, d.mask(mode), d)


class ModelTests(TestCase):
    def test_reference_dispatch_and_reset(self):
        designs = (b07_model.Design(), b08_model.Design(odds=(False, True)),
                   model.Design(source_floor=.000625, expanded_ranges=model._EXPANDED,
                                kappa=(.5, .75), authority=(1.2, .9), global_id="gain-low",
                                compression_id="rational", simplified=("midpoint-hue", "fixed-knee")))
        selection = dict(next=[dict(code=d.key, design=d.fields()) for d in designs])
        for i, (d, module) in enumerate(zip(designs, (b07_model, b08_model, model), strict=True)):
            self.assertEqual(model.entry(selection, i), (d.key, d, module))
            for mode in ("xyz", "aces"):
                self.assertTrue(((0. <= d.origin) & (d.origin <= 1.)).all())
                np.testing.assert_allclose(module.decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-11)
        for bad in (dict(source_floor=0.), dict(source_floor=.011), dict(kappa=(.5, .5, .5)),
                    dict(authority=(1., .9)), dict(kappa=(0., .75), authority=(.9, 1.5)),
                    dict(expanded_ranges=("unknown",)), dict(simplified=("fixed-density",) * 2)):
            self.assertRaises(ValueError, model.Design, **bad)

    def test_broader_travel_keeps_the_same_physical_draws_and_reset(self):
        prior = b08_model.Design()
        d = model.Design(source_floor=.000625, saturation=prior.saturation, ending="legacy",
                         expanded_ranges=model._EXPANDED)
        for mode in ("xyz", "aces"):
            draws = b06_search.starts_for([prior], mode, starts=4)
            for _, _, unit in draws:
                moved = d.from_s3(unit, mode, prior)
                np.testing.assert_array_equal(moved, d.transport(unit, mode))
                before = b08_model.decode(unit, prior.mask(mode), prior)
                after = _decoded(d, moved, mode)
                np.testing.assert_allclose(after, before, atol=1.e-10, rtol=1.e-11)
            np.testing.assert_allclose(d.reset, prior.reset, atol=1.e-12)
            moved = model.edit(d, d.origin, 9, 0.)
            self.assertAlmostEqual(float(_decoded(d, moved, mode)[9]), .000625)
            self.assertAlmostEqual(float(_decoded(d, moved, mode)[10]), d.reset[10])
            self.assertAlmostEqual(np.log2(prior.reset[9] / d.source_floor) - np.log2(prior.reset[9] / .01), 4.)

    def test_neutral_draw_above_old_highlight_ceiling(self):
        locations = list(model.Design().locations)
        locations[7] = control_landmarks.neutral(20000.)
        d = model.Design(locations=tuple(locations), expanded_ranges=("highlights",))
        self.assertAlmostEqual(d.prior.reset[11], 10000.)
        self.assertAlmostEqual(d.reset[11], 20000.)
        np.testing.assert_allclose(d.transport(d.prior.origin, "xyz"), d.origin, atol=1.e-12)
        z = d.prior.origin.copy()
        z[11] = .8
        self.assertAlmostEqual(float(_decoded(d, d.transport(z, "xyz"))[11]), float(_decoded(d.prior, z)[11]))

    def test_conditional_limits_keep_neighbors_fixed(self):
        d = model.Design(source_floor=.000625, expanded_ranges=("slope",))
        z = d.origin.copy()
        z[[9, 10, app.KNEE, app.SLOPE]] = [.3, .02, .05, .96]
        before = np.array(_decoded(d, z))
        self.assertGreater(before[app.SLOPE], 1.)
        for index in (9, app.KNEE):
            for value in (0., 1.):
                moved = model.edit(d, z, index, value)
                after = np.array(_decoded(d, moved))
                other = np.arange(len(z)) != index
                np.testing.assert_allclose(after[other], before[other], atol=1.e-11)
                if value:
                    self.assertLess(moved[index], 1.)
                    if index == 9:
                        self.assertAlmostEqual(np.diff(control_landmarks.neutral(after[9:11]))[0], .1)

    def test_simplified_controls_remove_coordinates_and_tie_thresholds(self):
        d = model.Design(simplified=("midpoint-density", "midpoint-hue", "fixed-knee", "fixed-density",
                                     "shared-threshold"))
        self.assertEqual(int(d.mask("xyz").sum()), 63 - 14)
        self.assertEqual(int(d.mask("aces").sum()), 67 - 16)
        threshold = slice(control_density.OUTPUT.start, f9_model._LIMIT)
        self.assertEqual(d.names()[threshold.start], "output_shared_threshold")
        z = d.origin.copy()
        z[~d.mask("aces")] = .3
        z[threshold] = [.22, .63, .94]
        theta = np.asarray(_decoded(d, z, "aces"))
        np.testing.assert_allclose(theta[threshold], theta[threshold.start])
        self.assertNotEqual(theta[threshold.start], d.reset[threshold.start])
        np.testing.assert_allclose(theta[[app.KNEE, app.SLOPE]], [.65, 0.])
        np.testing.assert_allclose(theta[f9_model._ANCHORS[:, 3:]], d.reset[f9_model._ANCHORS[:, 3:]])
        fixed = replace(d, simplified=("fixed-limit",))
        self.assertFalse(fixed.mask("aces")[control_density.OUTPUT].any())
        np.testing.assert_allclose(_decoded(fixed, z, "aces")[control_density.OUTPUT],
                                   fixed.reset[control_density.OUTPUT])

    def test_mixed_regional_laws_match_guides_and_invert_on_signed_rays(self):
        rows = jnp.array([[0., 0., 0.], [0., 30., -40.], [1.e-14, -6., 8.], [-50., 0., 0.],
                          [-10., 1.e-8, 0.], [23., -.2, .1], [38., -20., 5.], [-120., -40., 90.]])
        for kappa, travel in (((.5, .75), (1.2, 1.2)), ((0., .5), (.9, 1.2))):
            d = model.Design(kappa=kappa, authority=travel)
            self.assertEqual(b02_replay._iterative_inverses(d), ("T",))
            knots = alt_order_knots.knots(d.locations)
            v = jnp.linspace(.01, 1., 101)
            h = b02_color.height(v, d.locations[7])
            indices = jnp.array(d.regional_indices)

            def guides(values):
                theta = jnp.asarray(d.reset).at[indices].set(values)
                return d.guides(theta, knots, h, model.prepare(theta, knots, d)[1])

            self.assertTrue(np.isfinite(jax.jacfwd(guides)(jnp.zeros(2))).all())
            for sign in (-1., 1.):
                z = d.origin.copy()
                z[list(d.regional_indices)] += .5 * sign * np.array([-1., 1.])
                theta = _decoded(d, z)
                values = sign * np.array(travel) * [-1., 1.]
                np.testing.assert_allclose(model.midpoint(d, theta), .25 * values)
                u = jnp.array([.25, .5, .75])[:, None]
                expected = u + jnp.zeros_like(v)
                for i, levels in enumerate((d.saturation[:3], d.saturation[2:])):
                    w = b02_color._smooth_ramp(*levels, v)
                    full = values[i] * u * (1. - u) / (1. + kappa[i] * values[i] * (2. * u - 1.))
                    expected += full * (w if i else 1. - w)
                np.testing.assert_allclose(guides(values), expected, atol=1.e-11, rtol=1.e-11)
                moved = model.advance("F", theta, rows, knots, d)
                restored = model.advance("F", theta, moved, knots, d, inverse=True)
                np.testing.assert_allclose(control_toning.brightness(moved), control_toning.brightness(rows),
                                           atol=1.e-11, rtol=1.e-11)
                np.testing.assert_allclose(restored, rows, atol=1.e-10, rtol=1.e-11)
