"""Geometry, bounds, reference equivalence and differentiation for uneven Warp sectors."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_appearance as response, control_curvature as solver, control_hue as study,
    control_toning_search as search, control_warp_tone as geometry, full, warp,
)


def sample(values, d, hue):
    angles = jnp.asarray(d.angles, dtype=float)
    i, t = warp.sector_fraction(jnp.asarray(hue), angles)
    delta, gain = geometry.interpolate(jnp.asarray(values[:-1]).reshape(6, 5), i, (i + 1) % 6, t,
                                       "midpoint", angles=angles)
    return np.asarray(delta), np.asarray(gain)


class HueTest(unittest.TestCase):
    def test_layouts_and_starts(self):
        self.assertEqual(tuple(d.angles[0] for d in study.UNIFORM), tuple(range(8, 53, 4)))
        self.assertEqual(len(study.INITIAL), 15)
        self.assertEqual(study.WARM.midpoints.tolist(), [68., 108., 168., 238., 298., 8.])
        exact = study.Design((31.999125323, 90, 148, 228, 268, 328))
        self.assertEqual(study.Design.read(exact.fields()), exact)
        self.assertNotEqual(exact.key, study.Design((31.999125324, 90, 148, 228, 268, 328)).key)
        for bad in ((4, 92, 152, 212, 272, 332), (32, 90, 148, 228, 268),
                    (8, 88, 148, 208, 268, 352), (52, 76, 152, 212, 272, 332)):
            with self.assertRaises(ValueError):
                study.Design(bad)
        for mode in ("xyz", "aces"):
            original = search.tasks([study.RESPONSE], mode, starts=8)
            matched = search.tasks([study.BASELINE], mode, starts=8)
            for d, in study.INITIAL:
                self.assertEqual(d, study.Design.read(d.fields()))
                self.assertEqual(len(set(d.names())), len(d.names()))
                self.assertIn("warp_midpoint_hue_magenta_red", d.names())
                self.assertEqual(d.mask(mode).sum(), 62 if mode == "xyz" else 69)
                for (_, _, z), (_, _, ref), (_, _, before) in zip(
                        search.tasks([d], mode, starts=8), matched, original, strict=True):
                    np.testing.assert_array_equal(z, ref)
                    np.testing.assert_array_equal(np.delete(z, study.ROTATIONS), np.delete(before, study.ROTATIONS))
                    self.assertTrue(study.PARENT.certified(study.PARENT.warp_values(z), widths=d.sector_widths))

    def test_reference(self):
        scene = np.array([[0., 0., 0.], [.01, .05, .2], [.25, .01, .02], [-.03, .12, .09]])
        for mode in ("xyz", "aces"):
            d = study.BASELINE
            z = search.tasks([d], mode, starts=8)[-1][2]
            theta = study.decode(z, d.mask(mode), d)
            actual = study.predict(theta, scene, mode=mode, design=d)
            before = response.predict(theta, scene, mode=mode, design=study.RESPONSE)
            np.testing.assert_allclose(actual, before, atol=2.e-11, rtol=1.e-11)
        points = np.random.default_rng(114).normal(size=(1024, 3)) * 40.
        values = theta[full.WARP]
        before = geometry.components(points, values, "midpoint")
        for actual, expected in zip(geometry.components(points, values, "midpoint", angles=jnp.array(d.angles)),
                                    before, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1.e-10)

    def test_midpoints_and_wrap(self):
        for d in (study.BLUE, study.WARM, study.Design((8.15, 88, 128.2, 232, 264.5, 336))):
            values = warp.DEFAULTS.copy()
            hue = np.linspace(-180., 180., 7201)
            shifts, gains = sample(values, d, hue)
            np.testing.assert_allclose(shifts, 0., atol=1.e-12)
            np.testing.assert_allclose(gains, 1.)
            values[2:-1:5] = 135.
            np.testing.assert_allclose(sample(values, d, hue)[0], 135.)
            values[3:-1:5] = 1.
            values[4:-1:5] = 90.
            shift, gain = sample(values, d, d.midpoints)
            np.testing.assert_allclose(shift, 135. + .45 * d.sector_widths)
            np.testing.assert_allclose(gain, 2.)
            offset, primary_gain = sample(values, d, d.angles)
            np.testing.assert_allclose(offset, 135.)
            np.testing.assert_allclose(primary_gain, 1.)
            values[1:-1:5] = [-95., 150.] * 3
            values[2:-1:5] += [10., -10.] * 3
            values[4:-1:5] = [90., -90.] * 3
            delta, gain = sample(values, d, hue)
            self.assertTrue((np.diff(delta + hue) > 0.).all())
            self.assertAlmostEqual(delta[0], delta[-1])
            self.assertAlmostEqual(gain[0], gain[-1])
            knots = np.r_[d.angles, d.midpoints]
            h = 1.e-6
            center = np.stack(sample(values, d, knots))
            left = (center - np.stack(sample(values, d, knots - h))) / h
            right = (np.stack(sample(values, d, knots + h)) - center) / h
            np.testing.assert_allclose(left, right, atol=2.e-5)
            a = np.deg2rad(d.midpoints)
            points = jnp.asarray(np.column_stack((np.zeros(6), np.cos(a), np.sin(a))))
            anchors = values[:-1].reshape(6, 5)
            anchors[:, 0] = [.25, -.5, .2, .3, -.1, .3]
            *_, stops = warp.sector_exposure(points, jnp.array(anchors), .3, angles=jnp.asarray(d.angles))
            np.testing.assert_allclose(stops, .5 * (anchors[:, 0] + np.roll(anchors[:, 0], -1)), atol=1.e-12)

    def test_certificate_and_projection(self):
        d = study.WARM
        z = d.origin.copy()
        step = np.zeros_like(z)
        step[study.ROTATIONS[0]] = 50. / 360.
        invalid = study.PARENT.warp_values(z + step)
        self.assertTrue(study.PARENT.certified(invalid))
        self.assertFalse(study.PARENT.certified(invalid, widths=d.sector_widths))
        safe = solver._endpoint(z, step, d.sector_widths)
        self.assertTrue(study.PARENT.certified(study.PARENT.warp_values(safe), widths=d.sector_widths))
        self.assertAlmostEqual(solver._gap_room(z, d.sector_widths)[0] * 360., 40. - geometry._MIN_GAP, places=5)

    def test_signed_gradients(self):
        d = study.BLUE
        z = search.tasks([d], "xyz", starts=8)[2][2]
        scene = np.array([[0., 0., 0.], [.01, .05, .2], [.25, .01, .02], [-.03, .12, .09]])
        blocks = search._blocks((scene, scene, np.ones(len(scene))), len(scene))
        score = lambda p: search.compiled(p, blocks, mode="xyz", design=d, model=study)
        loss, grad = score(z)
        self.assertTrue(np.isfinite(loss) and np.isfinite(grad).all())
        diff = np.zeros_like(z)
        diff[full.WARP] = np.linspace(-1.e-6, 1.e-6, len(z[full.WARP]))
        np.testing.assert_allclose(grad @ diff, (score(z + diff)[0] - score(z - diff)[0]) * .5,
                                   atol=1.e-8, rtol=1.e-5)
        signed = np.array([[0., 0., 0.], [-35., 0., 0.], [20., 0., 0.], [0., 12., 4.], [-3., -12., 4.]])
        theta = study.decode(z, d.mask("xyz"), d)
        moved = study.control_toning.warp_opened(theta, signed, angles=jnp.asarray(d.angles))
        np.testing.assert_array_equal(moved[:3], signed[:3])
        np.testing.assert_array_equal(np.sign(moved[:, 0]), np.sign(signed[:, 0]))
