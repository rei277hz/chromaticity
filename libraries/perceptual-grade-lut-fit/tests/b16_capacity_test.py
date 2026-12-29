"""B16 path invariants and the shared compact gamut approximation."""
import json
import os
from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import ap1_guard, b16_capacity as cap, b16_model as model, b16_spec, chart


SHADOW = b16_spec.LOCATIONS[5]


def polar(hue, height, fraction, gamut):
    hue, height, fraction = np.broadcast_arrays(hue, height, fraction)
    c = cap.capacity(hue, height, gamut) * fraction
    angle = np.deg2rad(hue)
    return np.stack((height, c * np.cos(angle), c * np.sin(angle)), axis=-1)


def ratio(points, gamut):
    j, a, b = np.moveaxis(np.asarray(points), -1, 0)
    return np.hypot(a, b) / cap.capacity(np.rad2deg(np.arctan2(b, a)), j, gamut)


class GeometryTests(unittest.TestCase):
    def test_only_three_active_output_controls(self):
        for path in cap.PATHS:
            d = model.design(path)
            active = d.mask("aces")
            self.assertEqual(d.mask("xyz").sum(), 60)
            self.assertEqual(active.sum(), 63)
            self.assertEqual(active[model.OUTPUT].tolist(), [True, True, False, False, True])
            np.testing.assert_allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10)
            for setting in (0., 1.):
                z = d.origin.copy()
                z[model.OUTPUT[1:4]] = setting
                values = np.asarray(model.decode(z, active, d))
                np.testing.assert_allclose(values[model.OUTPUT[1:4]], [.99999 * setting, 1., 1.])

    def test_table_size_seam_and_open_tail(self):
        self.assertLess(cap.tables().nbytes, 48 * 1024)
        accuracy = json.loads(Path(os.environ["B16_ACCURACY"]).read_text())
        self.assertEqual(accuracy["shape"], list(cap.tables().shape))
        levels = np.geomspace(1.e-6, 1.e12, 251)
        for gamut in cap.GAMUTS:
            for sample in ("calibration", "random", "grid", "primaries"):
                stats = accuracy["gamuts"][gamut][sample]
                self.assertLess(stats["p99_relative"], .01)
                self.assertLess(stats["max_relative"], .03)
                self.assertEqual(stats["max_overestimate"], 0.)
            edge = cap.capacity(0., levels, gamut)
            self.assertTrue(np.all(np.isfinite(edge) & (edge > 0.)))
            np.testing.assert_allclose(cap.capacity(-360., -levels, gamut), edge, rtol=2.e-14)
            np.testing.assert_allclose(cap.capacity(360. - 1.e-8, levels, gamut), edge, rtol=1.e-8)
            np.testing.assert_array_equal(cap.capacity(np.arange(360.), 0., gamut), 0.)

    def test_normalized_chroma_and_hue(self):
        hue = np.arange(0., 360., 17.)[:, None, None]
        levels = np.array([-.0002, -500., .002, 25., 100., 1500., 1.e5])[None, :, None]
        u = np.array([.2, .5, .9, 1., 2., 50.])
        for gamut in cap.GAMUTS:
            p = polar(hue, levels, u, gamut)
            for path in ("original", "shared"):
                for strength, density in ((0., 1.), (.7, -.8), (1., -1.), (1., 1.)):
                    with self.subTest(gamut=gamut, path=path, strength=strength, density=density):
                        q = np.asarray(cap.compress(p, strength, .65, density, SHADOW, path, gamut))
                        excess = np.maximum(0., u - .65)
                        target = u - strength * (excess - excess / (1. + np.sqrt(excess / .35))**2)
                        np.testing.assert_allclose(ratio(q, gamut), np.broadcast_to(target, p.shape[:-1]),
                                                   rtol=1.e-10)
                        np.testing.assert_array_equal(np.sign(q[..., 0]), np.sign(p[..., 0]))
                        np.testing.assert_array_equal(q[..., :2, :], p[..., :2, :])
                        # Both paths preserve hue even when the absolute chroma changes.
                        np.testing.assert_allclose(np.arctan2(q[..., 2], q[..., 1]),
                                                   np.arctan2(p[..., 2], p[..., 1]), atol=1.e-12)
                        if strength == 0.:
                            np.testing.assert_array_equal(q, p)
                        if strength == 1.:
                            self.assertLess(np.max(ratio(q, gamut)), 1.)

    def test_adjustable_density_and_baseline(self):
        p = polar([32., 140., 270.], [40., 100., 200.], [1.5, 2.2, 3.], "ap1")
        density = np.linspace(-1., 1., 401)[:, None]
        sweep = np.broadcast_to(p, (len(density), *p.shape))
        before, original, shared = [
            np.asarray(cap.compress(sweep, 1., .5, density, SHADOW, path)) for path in cap.PATHS]
        np.testing.assert_allclose(before[..., 0], original[..., 0], rtol=1.e-13)
        np.testing.assert_allclose(original[200], shared[200], rtol=1.e-13)
        self.assertGreater(ratio(before[-1], "ap1").max(), 1.)
        for q in (original, shared):
            self.assertTrue(np.all(np.diff(q[..., 0], axis=0) < 0.))
            self.assertLess(ratio(q, "ap1").max(), 1.)
            self.assertTrue(np.all(np.ptp(ratio(q, "ap1"), axis=0) < 1.e-11))
            closed = chart.reference_close(q.reshape(-1, 3))
            self.assertTrue(np.all(ap1_guard.reference_decode(closed) >= 0.))

        # Original Lightness is linear in F. Its log-lightness slope can
        # be large for extreme chroma, peaking at the reciprocal-axis join.
        def axis(j):
            return np.where(j < SHADOW, 2. * SHADOW - SHADOW**2 / j, j)

        removed = np.linalg.norm(p[:, 1:] - original[200, :, 1:], axis=1)
        np.testing.assert_allclose(axis(original[..., 0]) - axis(p[:, 0]),
                                   -1.8 * density * removed, atol=1.e-11)
        limit = 1.8 * removed / (SHADOW * np.log(2.))
        step = np.abs(np.diff(np.log2(original[..., 0]), axis=0))
        self.assertTrue(np.all(step <= limit * np.diff(density, axis=0)))
        first = ratio(p, "ap1")
        last = ratio(shared, "ap1")
        delta = last / (1. + last) - first / (1. + first)
        np.testing.assert_allclose(np.log2(shared[..., 0] / p[..., 0]), 4. * density * delta, atol=2.e-13)

    def test_black_neutrals_and_finite_derivatives(self):
        p = np.array([[0., 0., 0.], [0., 12., -4.], [100., 0., 0.], [75., 100., 30.],
                      [-50., -20., 55.], [1.e-6, 20., -10.]])
        for path in cap.PATHS:
            result = np.asarray(cap.compress(p, .75, .65, 1., SHADOW, path))
            np.testing.assert_array_equal(result[:3], [p[0], .25 * p[1], p[2]])

            def output(points, sliders):
                return cap.compress(points, *sliders, SHADOW, path).sum()

            gradient = jax.jit(jax.grad(output, argnums=(0, 1)))
            for controls in ([0., .65, 0.], [1., .99999, 1.], [.7, 0., -1.], [.8, .45, 0.]):
                dp, ds = gradient(p, jnp.array(controls))
                self.assertTrue(np.isfinite(dp).all() and np.isfinite(ds).all())
            self.assertGreater(abs(ds[2]), 1.e-6)
