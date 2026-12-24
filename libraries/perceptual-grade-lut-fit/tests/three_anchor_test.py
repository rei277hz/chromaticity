"""Contracts of the eight starts, third landmark and its two contrast placements."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_landmarks as model, control_three_anchor as study, control_toning_search as search, tone,
)


SHARED = model.Design(layout="shared3", extra_tone=32., extra_toning=32.)
TONE = replace(SHARED, layout="tone3", extra_toning=None)
TONING = replace(SHARED, layout="toning3", extra_tone=None)


class ThreeAnchorTest(unittest.TestCase):
    def test_starts(self):
        for mode in ("xyz", "aces"):
            for d in (study.BASELINE, study.REVISED, study.BENDS, TONE, TONING, SHARED):
                draws = [z for _, _, z in search.tasks([d], mode, starts=study.STARTS)]
                self.assertEqual(len(draws), 8)
                self.assertEqual(len(np.unique(draws, axis=0)), 8)
                old = [z for _, _, z in search.tasks([d], mode)]
                np.testing.assert_array_equal([draws[i] for i in study.PREVIOUS_ROWS], old)
                for v in draws:
                    self.assertTrue(((0. <= v) & (v <= 1.)).all())
                    self.assertTrue(study.PARENT.certified(study.PARENT.warp_values(v)))
                np.testing.assert_allclose(study.decode(draws[0], d.mask(mode), d), d.reset, atol=1.e-11)

    def test_mapping(self):
        x = jnp.linspace(0., 400., 1201)
        for d, extra in ((TONE, 1), (TONING, 2), (SHARED, 3), (replace(SHARED, middle_contrast=True), 3)):
            self.assertEqual(model.Design.read(d.fields()), d)
            self.assertEqual(len(set(d.names())), model.SIZE)
            self.assertEqual(d.count("xyz"), 60 + extra)
            self.assertEqual(d.count("aces"), 67 + extra)
            self.assertEqual(d.mask("aces").sum(), 68 + extra)
            theta = study.decode(d.origin, d.mask("xyz"), d)
            np.testing.assert_allclose(model.curve(x, theta, d), x, atol=1.e-10)
            k = jnp.asarray(d.knots[0])
            for stops in (-2., 2.):
                changed = theta.at[model.SHADOW].set(stops)
                y, dy = jax.jvp(lambda t: model.reshape(t, changed, d, k), (k,), (jnp.ones_like(k),))
                np.testing.assert_allclose(y, k)
                expected = np.ones(len(k))
                expected[2 if d.middle_contrast else 1] = 2.**stops
                np.testing.assert_allclose(dy, expected)
                y, dy = jax.jvp(lambda t: model.curve(t, changed, d), (x,), (jnp.ones_like(x),))
                self.assertTrue((np.diff(y) > 0.).all() and (dy > 0.).all())
            for side in (0., 1.):
                unit = d.origin.copy()
                unit[[9, 10, model.MIDDLE]] = 1. - side, 0., side
                native = study.decode(unit, d.mask("xyz"), d)
                sources = native[np.array(d.sources)]
                self.assertTrue((np.diff(sources) > 0.).all())
                if d.extra_tone is not None:
                    self.assertTrue((np.diff(tone._neutral_j(sources) * 100.) >= model.GAP - 1.e-10).all())

    def test_tint(self):
        for d in (TONING, TONE, SHARED):
            x = d.knots[1]
            values = np.arange(d.colors.size).reshape(d.colors.shape)
            settings = d.reset.copy()
            settings[d.colors] = values
            for sign in (1., -1.):
                samples = np.column_stack((sign * x, np.zeros((len(x), 2))))
                tinted = model.tint(samples, settings, d)
                np.testing.assert_array_equal(tinted[:, 0], samples[:, 0])
                np.testing.assert_allclose(tinted[1:, 1:], values)
                np.testing.assert_allclose(tinted[0], 0.)
        for kwargs in ({"extra_toning": None}, {"extra_tone": 15.}, {"extra_toning": 35.},
                       {"intervals": (0,)}, {"probe": True}):
            with self.assertRaises(ValueError):
                replace(SHARED, **kwargs)

    def test_full_gradients(self):
        scene = np.array([[0., 0., 0.], [.01, .05, .2], [.25, .01, .02], [-.03, .12, .09]])
        blocks = search._blocks((scene, scene, np.ones(len(scene))), len(scene))
        for mode in ("xyz", "aces"):
            for d in (TONE, TONING, SHARED, replace(SHARED, middle_contrast=True)):
                start = d.origin.copy()
                start[9:12] = [.65, .53, .38]
                start[model.SHADOW] = .7
                value, grad = search.compiled(start, blocks, mode=mode, design=d, model=study)
                self.assertTrue(np.isfinite(value) and np.isfinite(grad).all())
                np.testing.assert_array_equal(grad[~d.mask(mode)], 0.)
                if d.extra_tone is not None:
                    self.assertGreater(abs(grad[model.MIDDLE]), 1.e-6)
                if d.extra_toning is not None:
                    self.assertGreater(np.linalg.norm(grad[model.MIDDLE_AB]), 1.e-6)
