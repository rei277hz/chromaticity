"""Capacity estimation, contour interpolation and signed Output on a B12 stack."""
from dataclasses import replace
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b12_capacity as shoulder, b12_cone, b12_model, chart, stages


class CapacityTests(TestCase):
    def test_compiled_lookup_against_ap1_crossings(self):
        shoulder._table.cache_clear()
        hue = (np.arange(b12_cone.HUE_COUNT) + .5) * (360. / b12_cone.HUE_COUNT)
        u = (np.arange(b12_cone.INTERVALS) + .5) / b12_cone.INTERVALS
        r = 200. * u / (1. - u)
        j = 100. * (3.05 * r / chart.AW)**chart.GAMMA
        ref = b12_cone.boundary(hue[:, None], j)
        values = jax.jit(shoulder.capacity)(hue[:, None], j)
        np.testing.assert_allclose(shoulder.capacity(float(hue[0]), float(j[2])), values[0, 2], rtol=1.e-12)
        relative = np.abs(values / ref - 1.)
        self.assertLess(np.percentile(relative, 99), .002)
        self.assertLess(relative.max(), .02)
        np.testing.assert_allclose(shoulder.capacity(hue[:, None] - 360., -j), values, rtol=1.e-10)
        np.testing.assert_allclose(shoulder.capacity(-1.e-9, j), shoulder.capacity(1.e-9, j), rtol=1.e-9)
        np.testing.assert_array_equal(shoulder.capacity(0., j), shoulder.capacity(360., j))

    def test_moving_primary_hues_and_open_highlights(self):
        rgb = np.geomspace(1.e-8, 1.e18, 1025)[:, None, None] * np.eye(3)
        points = np.asarray(chart.enter(rgb))
        j, a, b = np.moveaxis(points, -1, 0)
        h = np.rad2deg(np.arctan2(b, a))
        c = np.hypot(a, b)
        np.testing.assert_allclose(b12_cone.boundary(h, j), c, rtol=1.e-8)
        np.testing.assert_allclose(shoulder.capacity(h, j), c, rtol=.02)
        # Very bright responses would round to the physical pole if closed.
        rgb = 1.e52 * np.eye(3)
        d = b12_model.Design()
        output = b12_model.CapacityOutputSettings(compression_strength=1.)
        mapped = output.apply(rgb, d)
        self.assertTrue(np.isfinite(mapped).all())
        self.assertFalse(np.array_equal(mapped, rgb))
        np.testing.assert_allclose(chart.enter(mapped), output.apply_chart(chart.enter(rgb), d), rtol=1.e-9)

    def test_contours_remain_open_and_follow_transition(self):
        table = shoulder._table()
        self.assertEqual(table.shape, (129, 1024))
        self.assertEqual(table.dtype, np.float32)
        np.testing.assert_array_equal(table[0], table[-1])
        self.assertTrue(np.all(np.isfinite(table) & (table > 0.)))
        self.assertEqual(b12_model.CapacityOutputSettings().compression_transition, 1.)
        j = np.array([0., 1.e-10, 10., 100., 250., 3000., 1.e24])
        h = np.array([0., 45., 105., 180., 270.])[:, None]
        c = shoulder.capacity(h, j)
        np.testing.assert_array_equal(c[:, 0], 0.)
        self.assertTrue(np.all(np.diff(c, axis=1) > 0.))
        np.testing.assert_allclose(c, b12_cone.lookup(table, h, j), rtol=1.e-12)
        for t in (0., .25, .5, 1.):
            scale = (1. - t) * j + t * c
            k, limit = shoulder.thresholds(h, -j, .4, 1.1, t)
            np.testing.assert_allclose(k, .4 * scale)
            np.testing.assert_allclose(limit, 1.1 * scale)

    def test_shoulder_knee_limit_and_strength(self):
        for t in (0., .35, 1.):
            k, limit = map(float, shoulder.thresholds(0., 80., .45, .9, t))
            c = np.array([0., .5 * k, k, k + 1.e-8, limit, 3. * limit, 1.e16])
            points = np.column_stack((np.full_like(c, 80.), c, np.zeros_like(c)))
            full = shoulder.compress(points, 1., .45, .9, t, 0., 65.)
            half = shoulder.compress(points, .5, .45, .9, t, 0., 65.)
            np.testing.assert_array_equal(full[:3], points[:3])
            np.testing.assert_allclose(half, .5 * (points + full), atol=1.e-12)
            self.assertAlmostEqual(float(full[4, 1]), k + .25 * (limit - k))
            self.assertAlmostEqual(float(full[-1, 1]), limit, delta=2.e-5)
            self.assertTrue(np.all(np.diff(full[:, 1]) > 0.))
            self.assertLess(float(full[-1, 1]), limit)
            self.assertAlmostEqual(float((full[3, 1] - k) / 1.e-8), 1., delta=.0001)

    def test_signed_density_path_and_hue(self):
        d = b12_model.Design(expanded_ranges=("slope",))
        h = np.array([-150., -40., 0., 40., 150.])
        points = np.column_stack((h, np.full_like(h, -120.), np.full_like(h, 160.)))
        for density in (-1., 0., 1.):
            output = b12_model.CapacityOutputSettings(
                compression_strength=.75, compression_knee=.6, compression_transition=.8,
                compression_density=density)
            moved = np.asarray(output.apply_chart(points, d))
            np.testing.assert_array_equal(np.sign(moved[:, 0]), np.sign(h))
            np.testing.assert_allclose(4. * moved[:, 1], -3. * moved[:, 2], atol=1.e-12)
            radii = np.hypot(*moved[:, 1:].T)
            self.assertTrue(np.all((radii > 0.) & (radii < 200.)))
            nz = h != 0.
            before = stages._slope_axis(abs(h[nz]), d.locations[5], 1.)
            after = stages._slope_axis(abs(moved[nz, 0]), d.locations[5], 1.)
            np.testing.assert_allclose(after - before, (radii[nz] - 200.) * (density * .9 / .6), atol=1.e-10)

    def test_density_preserves_identity_tangent_at_knee(self):
        for j in (-40., 100.):
            point = jnp.array([j, abs(j) * .5, 0.])
            jacobian = jax.jacfwd(lambda p: shoulder.compress(p, 1., .5, 1., 0., .8, 65.))(point)
            np.testing.assert_allclose(jacobian, np.eye(3), atol=1.e-12)

    def test_gradients_on_seams_neutrals_and_black(self):
        self.assertEqual(float(jax.grad(lambda j: shoulder.capacity(180., j))(0.)), 0.)
        rows = np.array([[0., 0., 0.], [0., 10., 0.], [65., 0., 0.], [65., 32.5, 0.],
                         [180., 20., 40.], [220., 100., 5.], [-40., -210., 0.]])

        @jax.jit
        def gradient(values, points):
            def loss(v, p):
                return shoulder.compress(p, *v).sum()
            return jax.grad(loss, (0, 1))(values, points)

        for strength, transition in ((0., 0.), (.5, .8), (1., 1.)):
            controls = jnp.array([strength, .5, 1., transition, -.5, 65.])
            pixels = shoulder.compress(rows, *controls)
            if strength == 0.:
                np.testing.assert_array_equal(pixels, rows)
            if transition == 1.:
                np.testing.assert_array_equal(pixels[1, 1:], 0.)
                self.assertTrue(np.all(np.asarray(pixels[4:6, 1:]) > 0.))
            for grad in gradient(controls, rows):
                self.assertTrue(np.isfinite(grad).all())

    def test_output_ownership_clipping_and_invalid_settings(self):
        d = b12_model.Design()
        rgb = np.array([[0., 0., 0.], [-1., -1., -1.], [9., 9., 9.], [-.1, .2, .9], [1., .0, .2]])
        off = b12_model.CapacityOutputSettings(compression_transition=.75)
        np.testing.assert_array_equal(off.apply(rgb, d), rgb)
        active = replace(off, compression_strength=.8, compression_density=.4)
        result = b12_model.evaluate_stack(rgb, d, [], output=active)
        np.testing.assert_array_equal(result[:3], rgb[:3])
        self.assertGreater(np.max(abs(result - rgb)), .01)
        np.testing.assert_array_equal(replace(active, clip_negative=True).apply(rgb, d), np.maximum(result, 0.))
        z = d.origin.copy()
        z[0] += .1
        entries = [(z, False), (d.origin, True)]
        opened = b12_model.evaluate_stack(rgb, d, entries)
        finished = b12_model.evaluate_stack(rgb, d, entries, output=active)
        np.testing.assert_allclose(finished, active.apply(opened, d))
        with self.assertRaises(ValueError):
            b12_model.evaluate_stack(rgb, d, entries, output=active, inverse=True)
        for change in (dict(compression_knee=-.1), dict(compression_limit=.5), dict(compression_density=1.1),
                       dict(compression_transition=np.nan), dict(compression_strength=1.5), dict(clip_negative=1)):
            with self.assertRaises(ValueError):
                replace(active, **change)
