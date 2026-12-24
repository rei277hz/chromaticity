"""Warp exposure laws and the 32 matched starts of the anchor study."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_landmarks as model, control_protection as study, control_toning_search as search, full, warp,
)


class ProtectionTest(unittest.TestCase):
    def test_matched_starts(self):
        for mode in ("xyz", "aces"):
            first = study.BASELINE
            old = [z for _, _, z in search.tasks([first.landmarks], mode, starts=8)]
            draws = [z for _, _, z in search.tasks([first], mode, starts=32)]
            self.assertEqual(len(np.unique(draws, axis=0)), 32)
            for i, z in enumerate(draws):
                self.assertTrue(((0. <= z) & (z <= 1.)).all())
                self.assertTrue(study.PARENT.certified(study.PARENT.warp_values(z)), (mode, i))
            for z, index in zip(old, study.PREVIOUS_ROWS, strict=True):
                active = first.mask(mode)
                active[model.TRANSITION] = False
                np.testing.assert_array_equal(draws[index][active], z[active])
                np.testing.assert_allclose(study.decode(draws[index], first.mask(mode), first),
                                           model.decode(z, first.mask(mode), first.landmarks), atol=1.e-12)
            for (d,) in study.INITIAL:
                self.assertEqual(study.Design.read(d.fields()), d)
                self.assertEqual(d.count(mode), (62 if mode == "xyz" else 69) + (d.curve == "variable"))
                np.testing.assert_allclose(study.decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-11)

    def test_weight(self):
        for h in (.05, .25, 1.):
            x = np.r_[0., np.geomspace(1.e-7, 1., 100), np.geomspace(1., 1.e7, 100)]
            chart = jnp.asarray(np.column_stack((np.ones(len(x)), x * h, np.zeros(len(x)))))
            for curve in (*study.CURVES, "variable"):
                w = study.weight(chart, h, curve)
                self.assertEqual(w[0], 0.)
                self.assertAlmostEqual(float(w[100]), .5)
                self.assertTrue((np.diff(w) >= -1.e-14).all())
                self.assertTrue(((w >= 0.) & (w <= 1.)).all())
                np.testing.assert_allclose(study.weight(-chart, h, curve), w)
                endpoints = jnp.array([[0., 0., 0.], [0., 2., -1.], [-1., 0., 0.]])
                np.testing.assert_array_equal(study.weight(endpoints, h, curve), [0., 1., 0.])
                grad = jax.grad(lambda q, p: study.weight(q, h, curve, p).sum(), (0, 1))
                for a in grad(jnp.vstack((endpoints, chart)), 1.25):
                    self.assertTrue(np.isfinite(a).all())
            anchors = jnp.ones((6, 5))
            np.testing.assert_allclose(study.weight(chart, h, "current"), warp.sector_exposure(chart, anchors, h)[3])

    def test_transition_and_gradient(self):
        for j in (0., 101., 1093.):
            with self.assertRaises(ValueError):
                study.Design("current", j)
        scene = np.array([[0., 0., 0.], [.01, .05, .2], [.25, .01, .02], [-.03, .12, .09]])
        blocks = search._blocks((scene, scene, np.ones(len(scene))), len(scene))
        for d in (study.BASELINE, *(study.Design(c, 85.) for c in (*study.CURVES, "variable"))):
            point = d.origin.copy()
            point[model.TRANSITION] = 1.
            point[full.WARP.start:full.WARP.stop - 1:5] = .8
            theta = study.decode(point, d.mask("xyz"), d)
            self.assertEqual(theta[model.TRANSITION], 100. if d.free else 85.)
            cost, grad = search.compiled(point, blocks, mode="xyz", design=d, model=study)
            self.assertTrue(np.isfinite(cost) and np.isfinite(grad).all())
            np.testing.assert_array_equal(grad[~d.mask("xyz")], 0.)
            if d.curve == "variable":
                self.assertGreater(abs(grad[study.EXPONENT]), 1.e-8)
