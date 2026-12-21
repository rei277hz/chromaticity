"""Numerical contracts of the compact Tone and free-transition baseline."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_landmarks as model, control_toning as parent, control_toning_search as search, stages, tone,
)


class LandmarkTest(unittest.TestCase):
    def setUp(self):
        self.chart = np.array([[0., 0., 0.], [.002, .01, .03], [.18, .18, .18],
                               [1., 2., .05], [-.05, .08, .5], [-.3, -.1, -.5]])

    def test_shadow_contrast_baseline(self):
        for mode, count in (("xyz", 60), ("aces", 67)):
            design = model.FIXED
            self.assertEqual(design.count(mode), count)
            self.assertEqual(model.BASELINE.mask(mode).sum(), count + 1)
            self.assertFalse(any("adaptance" in k for k in design.names()))
            for point in parent.prior.initial_points(mode):
                old = model.PREVIOUS
                old_z = old.start(mode, point)
                z = design.start(mode, point)
                np.testing.assert_allclose(z[:parent.BASE], old_z[:parent.BASE], atol=1.e-12)
                before = parent.decode(old_z, old.mask(mode), old).at[parent.TANGENTS.start].set(1.25)
                after = model.decode(z, design.mask(mode), design).at[model.SHADOW].set(1.25)
                self.assertEqual(after[model.TRANSITION], 60.)
                expected = parent.render(before, self.chart, mode=mode, design=old)
                np.testing.assert_allclose(model.render(after, self.chart, mode=mode, design=design),
                                           expected, atol=1.e-9)
                np.testing.assert_allclose(model.render(after, self.chart, mode=mode, design=model.BASELINE),
                                           expected, atol=1.e-9)

    def test_shape(self):
        d = model.Design(layout="independent", tone_pair=(10., 42.), toning_pair=(15., 65.))
        for pair in ((0., 40.), (20., 20.05), (40., 110.)):
            with self.assertRaises(ValueError):
                replace(d, tone_pair=pair)
        xs = jnp.linspace(0., 500., 3001)
        for design in (d, replace(d, probe=True), *(replace(d, intervals=b) for b in model.bends())):
            self.assertEqual(len(set(design.names())), model.SIZE)
            z = design.start("xyz", parent.prior.initial_points("xyz")[0])
            settings = model.decode(z, design.mask("xyz"), design)
            np.testing.assert_allclose(settings, design.reset, atol=1.e-11)
            np.testing.assert_allclose(model.curve(xs, settings, design), xs, atol=1.e-10)
            knots = jnp.asarray(design.knots[0])
            mid = .5 * (knots[1:] + knots[:-1])
            for sign in (-1., 1.):
                theta = settings.at[model.SHADOW].set(sign * 2.)
                theta = theta.at[model.RISES].set(sign * 2. * (-1.)**np.arange(6))
                theta = theta.at[9:12].set(jnp.array([3., 3.0001, 10000.])).at[model.FIT].set(4.)
                y, dy = jax.jvp(lambda x: model.curve(x, theta, design), (xs,), (jnp.ones_like(xs),))
                self.assertTrue(np.all(np.diff(y) > 0.) and np.all(dy > 0.))
                heights = knots[jnp.array([0, 3, 4])] if design.probe else knots
                np.testing.assert_allclose(model.reshape(heights, theta, design, knots), heights, atol=1.e-10)
                if design.intervals:
                    controls = jnp.zeros(6).at[jnp.array(design.intervals)].set(sign * 2.)
                    mapped = model._bend(mid, knots, controls)
                    np.testing.assert_allclose((mapped - knots[:-1]) / (knots[1:] - mapped),
                                               jnp.exp2(controls[:4]), atol=1.e-12)
                    joins = jnp.concatenate((mid, knots[1:]))
                    sample = jnp.concatenate((joins - 1.e-7, joins + 1.e-7))
                    _, slope = jax.jvp(lambda h: model._bend(h, knots, controls),
                                       (sample,), (jnp.ones_like(sample),))
                    np.testing.assert_allclose(*np.split(slope, 2), atol=1.e-6)

    def test_toning_and_black(self):
        design = model.Design(layout="independent", tone_pair=(12., 27.), toning_pair=(24., 47.))
        points = np.column_stack((design.knots[1], np.zeros((5, 2))))
        settings = design.reset.copy()
        settings[model.COLOR] = np.arange(8).reshape(4, 2)
        settings[parent.BASE - 4] = 17.
        np.testing.assert_allclose(model.tint(points, settings, design)[1:, 1:], settings[model.COLOR])
        base = model.BASELINE.reset.copy()
        base[parent.BASE - 4] = 17.
        np.testing.assert_allclose(model.incoming(settings, self.chart, design),
                                   model.incoming(base, self.chart, model.BASELINE), atol=1.e-9)
        self.assertGreater(np.linalg.norm(model.predict(settings, self.chart, mode="xyz", design=design)[0][0]), 0.)
        np.testing.assert_allclose(tone._neutral_j(np.array(design.reset[9:11])) * 100., design.tone_pair)

    def test_transition(self):
        points = jnp.array([0., .001, 1., 30., 59.99, 60., 60.01, 500., -40., -1200.])
        ab = jnp.tile(jnp.array([50., -75.]), (len(points), 1))
        for strength, slope in ((0., 1.), (1., 0.), (2., .8), (2., -.8)):
            def compress(x):
                return stages._shoulder(points, ab, (strength, .43, slope), shadow=x)
            for j in (1., 60., 1093.):
                value, derivative = jax.jvp(compress, (j,), (1.,))
                self.assertTrue(np.isfinite(value).all() and np.isfinite(derivative).all())
                if not strength or not slope:
                    np.testing.assert_allclose(derivative, 0., atol=1.e-12)
            if strength and slope:
                fd = (compress(35.001) - compress(34.999)) / .002
                np.testing.assert_allclose(fd, jax.jacfwd(compress)(35.), atol=1.e-8)
                self.assertGreater(np.linalg.norm(fd), 1.e-4)

    def test_block_gradients(self):
        for design in (model.BASELINE, model.Design(probe=True), model.Design(intervals=(1, 3))):
            jobs = search.tasks([design], "aces")
            data = self.chart, self.chart, np.arange(1., 7.)
            for _, i, start in jobs:
                start[model.TRANSITION] = .5 * i
                value, gradient = search.compiled(start, search._blocks(data, 4), mode="aces",
                                                  design=design, model=model)
                self.assertTrue(np.isfinite(value) and np.isfinite(gradient).all())
                np.testing.assert_array_equal(gradient[~design.mask("aces")], 0.)
