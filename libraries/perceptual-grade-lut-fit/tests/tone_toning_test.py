"""Numerical contracts for the forward Tone and Toning study."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_toning as study, control_toning_search as search, control_warp_tone as prior, full,
)


class ToneStudyTest(unittest.TestCase):
    def setUp(self):
        self.scene = np.array([[0., 0., 0.], [.18, .18, .18], [.001, .003, .002],
                               [-.04, .1, .8], [2., 1., .07], [-.2, -.1, -.1]])

    def test_baseline_and_starts(self):
        design = study.BASELINE
        for mode, count in (("xyz", 59), ("aces", 66)):
            active = design.mask(mode)
            self.assertEqual(active.sum(), count)
            for point in prior.initial_points(mode):
                old = prior.start(study.PARENT, mode, point)
                parent = prior.decode(old, active[:study.BASE], geometry="midpoint")
                z = design.start(mode, point)
                theta = study.decode(z, active, design)
                np.testing.assert_array_equal(z[:study.BASE], old)
                np.testing.assert_allclose(theta[:study.BASE], parent)
                self.assertTrue(study.PARENT.certified(np.array(theta[full.WARP])))
                expected = prior.render(parent, self.scene, mode=mode, **study.PARENT.options())
                actual = study.render(theta, self.scene, mode=mode, design=design)
                np.testing.assert_allclose(actual, expected, atol=1.e-9)

    def test_block_solver(self):
        design = study.Design(shape="rich", levels=study.DENSE)
        data = self.scene, self.scene, np.arange(1., 7.)
        jobs = search.tasks([design], "aces")
        z = jobs[1][2]
        expected = study.gradient(z, *data, design.mask("aces"), mode="aces", design=design)
        actual = search.compiled(z, search._blocks(data, 4), mode="aces", design=design)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=1.e-9, atol=1.e-9)
        run, _ = search.worker(data, jobs, "aces", max_iterations=2)
        record = run(1)
        self.assertLess(record["jax_loss"], float(expected[0]))

    def test_curve(self):
        x = jnp.linspace(0., 500., 4001)
        for shape in study.SHAPES:
            design = study.Design(shape=shape)
            reset = jnp.asarray(design.reset)
            np.testing.assert_allclose(study.curve(x, reset, design), x, atol=1.e-10)
            for sign in (1., -1.):
                controls = reset.at[9:12].set(jnp.array([3., 3.0001, 10000.]))
                controls = controls.at[study.FIT].set(2. if shape == "current" else 4.)
                controls = controls.at[study.HIGH_FIT].set(4.)
                controls = controls.at[study.RISES].set(2. * sign * (-1.)**np.arange(7))
                controls = controls.at[study.TANGENTS].set(2. * sign)
                value, derivative = jax.jvp(lambda h: study.curve(h, controls, design), (x,), (jnp.ones_like(x),))
                self.assertTrue(np.all(derivative > 0.) and np.all(np.diff(value) > 0.), shape)
                self.assertEqual(value[0], 0.)
                peak = study.tone._neutral_j(jnp.array([10000.])) * 100.
                np.testing.assert_allclose(study.curve(peak, controls, design), study.GRID[-1])
            changed = reset.at[study.TANGENTS].set(.75)
            if shape in ("midtone", "regional", "combined"):
                self.assertGreater(np.max(np.abs(study.curve(x, changed, design) - x)), 1.)

    def test_gradients(self):
        designs = [d for batch in study.INITIAL for d in batch]
        designs.extend([study.Design(family="broad", responsive=True, preserve_m=True),
                        study.Design(family="cubic", shared=True, levels=(1, 5, 6, 8), select_m=True)])
        for design in designs:
            for mode in ["xyz", "aces"]:
                active = design.mask(mode)
                z = design.start(mode, prior.initial_points(mode)[0])
                theta = study.decode(z, active, design)
                np.testing.assert_allclose(theta, design.reset, atol=1.e-11)
                self.assertEqual(len(set(design.names())), study.SIZE)
                args = self.scene, self.scene, np.ones(len(self.scene)), active
                for point in prior.initial_points(mode):
                    z = design.start(mode, point)
                    val, gradient = study.gradient(z, *args, mode=mode, design=design)
                    self.assertTrue(np.isfinite(val) and np.isfinite(gradient).all(), (design, mode))
                    np.testing.assert_array_equal(gradient[~active], 0.)
