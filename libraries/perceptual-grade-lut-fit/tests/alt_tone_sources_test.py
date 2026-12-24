"""Test the log-nit source domain, matching and H–K stage integration."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_model as fit, alt_tone, alt_tone_sources as sources, control_toning_search, tone,
)


def configuration(options, mode):
    reset = fit.BASELINE.reset.copy()
    names, active = list(fit.BASELINE.names()), fit.BASELINE.mask(mode)
    sources.configure(options, names, reset, active)
    origin = fit.BASELINE.origin.copy()
    sources.start(options, origin, True)
    return names, active, reset, origin


def decode(options, mode, draw=None):
    _, active, reset, z = configuration(options, mode)
    if draw is not None:
        mapped = draw.copy()
        sources.start(options, mapped, False)
        z = np.where(active, mapped, z)
    theta = fit.decode(z, active, fit.BASELINE)
    return z, sources.decode(options, z, jnp.where(active, theta, reset))


class ToneSourcesTest(unittest.TestCase):
    def test_active_fields_and_identity(self):
        points = jnp.array([[0., 0., 0.], [-5., .1, 2.], [0., 10., -3.], [1., 1., 2.], [300., 60., 2.]])
        self.assertFalse(sources.compatible(("tone-source-fixed", "tone-source-gap")))
        self.assertFalse(sources.compatible(("tone-gap-1",)))
        for options in ((), *sources.INITIAL):
            self.assertTrue(sources.compatible(options))
            for mode in ("xyz", "aces"):
                names, active, reset, _ = configuration(options, mode)
                self.assertEqual(len(set(names)), len(names))
                self.assertTrue(active[:9].all())
                self.assertEqual(active.sum(), fit.BASELINE.mask(mode).sum() - int("tone-source-fixed" in options))
                _, theta = decode(options, mode)
                np.testing.assert_allclose(theta, reset, atol=1.e-11)
                np.testing.assert_allclose(sources.physical(options, theta), fit.BASELINE.reset, atol=1.e-11)
                moved, elasticity = sources.apply(options, theta, points)
                np.testing.assert_allclose(moved, points, atol=1.e-10)
                np.testing.assert_allclose(elasticity, 1., atol=1.e-10)

    def test_matched_starts_and_fixed_gap(self):
        for mode in ("xyz", "aces"):
            for _, _, draw in control_toning_search.tasks([fit.BASELINE], mode, starts=fit.STARTS):
                native = fit.decode(draw, fit.BASELINE.mask(mode), fit.BASELINE)
                original = np.log2(np.asarray(native[9:11]))
                for options in sources.INITIAL:
                    _, active, reset, _ = configuration(options, mode)
                    z, theta = decode(options, mode, draw)
                    self.assertTrue(((z >= 0.) & (z <= 1.)).all())
                    np.testing.assert_array_equal(theta[~active], reset[~active])
                    physical = np.asarray(sources.physical(options, theta))
                    np.testing.assert_array_equal(physical[:9], native[:9])
                    np.testing.assert_array_equal(physical[11:], native[11:])
                    gap = (sources.RESET_GAP if "tone-source-fixed" in options else
                           np.clip(original[1] - original[0], sources.MIN_GAP, sources.MAX_GAP))
                    offsets = gap * np.array([-.5, .5])
                    lo = np.max(np.log2(tone.LOWER[:2]) - offsets)
                    hi = np.min(np.log2(tone.UPPER[:2]) - offsets)
                    expected = np.clip(original.mean(), lo, hi) + offsets
                    np.testing.assert_allclose(np.log2(physical[9:11]), expected, atol=1.e-12)

    def test_feasible_box_and_slider_derivatives(self):
        grid = jnp.asarray(np.stack(np.meshgrid(np.linspace(0., 1., 17), np.linspace(0., 1., 41)),
                                    axis=-1).reshape(-1, 2))
        for options in sources.INITIAL:
            _, _, reset, origin = configuration(options, "xyz")
            def probe(pair):
                z = jnp.asarray(origin).at[9:11].set(pair)
                settings = sources.decode(options, z, jnp.asarray(reset))
                return sources.physical(options, settings)[9:11]
            locations = jax.vmap(probe)(grid)
            self.assertTrue((locations >= tone.LOWER[:2]).all())
            self.assertTrue((locations <= tone.UPPER[:2]).all())
            self.assertGreater(float(jnp.min(jnp.diff(100. * tone._neutral_j(locations), axis=1))), .1)
            jac = jax.vmap(jax.jacfwd(lambda pair: jnp.log2(probe(pair))))(grid)
            self.assertTrue(np.isfinite(jac).all())
            self.assertTrue((jac[:, :, 0] > 0.).all())
            np.testing.assert_allclose(jac[:, 0, 0], jac[:, 1, 0], atol=1.e-12)
            if "tone-source-gap" in options:
                self.assertTrue((np.linalg.det(np.asarray(jac)) > 0.).all())
            else:
                np.testing.assert_array_equal(jac[:, :, 1], 0.)

    def test_native_ev_and_hk_replay(self):
        points = np.asarray([[0., 0., 0.], [0., -.5, .1], [-30., -180., 75.], [3., -3., 0.], [600., 40., -9.]])
        for options in sources.INITIAL:
            _, theta = decode(options, "xyz")
            base = sources.physical(options, theta)
            shifted = theta.at[9].add(1.)
            adjusted = sources.physical(options, shifted)
            np.testing.assert_allclose(adjusted[9:11], 2. * base[9:11])
            if "tone-source-gap" in options:
                separated = sources.physical(options, theta.at[10].add(1.))
                np.testing.assert_allclose(separated[9:11], base[9:11] * np.exp2([-.5, .5]))
            np.testing.assert_allclose(sources.apply(options, shifted, points)[0],
                                       alt_tone.apply((), adjusted, points)[0])
            record = sources.screen(options, shifted, points)
            self.assertTrue(record["passed"], record)
            self.assertFalse(record["guarded"])
            self.assertAlmostEqual(record["source_gap_ev"], sources.RESET_GAP)
            self.assertEqual(sources.curves(options, shifted).keys(),
                             sources.curves((), adjusted).keys())
            ramp = jnp.linspace(0., 100., 401)
            def mapped(pair):
                settings = shifted.at[9:11].set(pair)
                return alt_tone.curve((), sources.physical(options, settings), ramp)
            jac = np.asarray(jax.jacfwd(mapped)(shifted[9:11]))
            n = 2 if "tone-source-gap" in options else 1
            expected = np.sqrt(np.mean(jac[:, :n]**2, axis=0))
            self.assertEqual(len(record["slider_labels"]), n)
            np.testing.assert_allclose(record["slider_rms_per_ev"], expected, atol=1.e-11)
            if n == 2:
                self.assertAlmostEqual(record["slider_cosine"], np.mean(jac[:, 0] * jac[:, 1]) / expected.prod())
            else:
                self.assertIsNone(record["slider_cosine"])
