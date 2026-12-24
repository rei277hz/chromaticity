"""Matched starts and fixed-transition training placement for the rational study."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_landmarks as model, control_model, control_protection as original,
    control_refinement as study, control_refinement_select as select, control_toning_search as search,
)


def continuous(j, ev=(-8., -2.5, -6.5, -3.5, -2.)):
    levels = model.neutral(203. * np.exp2(ev))
    return study.Design("current", j, "continuous", tuple(levels[:2]), tuple(levels[2:]))


class RefinementSelectionTest(unittest.TestCase):
    def test_full_starts(self):
        self.assertEqual(study.STARTS, 64)
        self.assertEqual(study.FULL_FIT, dict(solver="scaled", max_iterations=600))
        self.assertEqual(original.STARTS, 32)
        self.assertEqual(original.FULL_FIT["max_iterations"], 250)
        np.testing.assert_array_equal(np.flatnonzero(~control_model.local_rows(64)), np.arange(16, 32))
        for mode in ("xyz", "aces"):
            for d in (study.BASELINE, select.nearest(continuous(55., (-9., -2.5, -7., -3., -2.)))):
                old = np.stack([z for _, _, z in search.tasks([d], mode, starts=32)])
                new = np.stack([z for _, _, z in search.tasks([d], mode, starts=study.STARTS)])
                np.testing.assert_array_equal(old, new[:32])
                self.assertEqual(len(np.unique(new, axis=0)), 64)
                self.assertTrue(((0. <= new) & (new <= 1.)).all())
                self.assertTrue(all(study.PARENT.certified(study.PARENT.warp_values(z)) for z in new))
                self.assertFalse(d.mask(mode)[model.TRANSITION])
                self.assertEqual(d.count(mode), 62 if mode == "xyz" else 69)
                for z in new[[0, 16, 63]]:
                    self.assertEqual(original.decode(z, d.mask(mode), d)[model.TRANSITION], d.transition)

    def test_order_and_contrast(self):
        seeds = select.seeds()
        self.assertEqual(len(np.unique(seeds, axis=0)), 64)
        self.assertEqual(seeds.shape, (64, 5))
        self.assertTrue(((0. <= seeds) & (seeds <= 1.)).all())
        for u in seeds:
            tone, tint, join = select.knots(u, 65.)
            self.assertTrue(all(np.min(np.diff(k)) >= model.GAP - 1.e-9 for k in (tone, tint)))
            np.testing.assert_array_equal(join, [65.])
        np.testing.assert_array_equal(select.knots_jac(seeds[0], 65.)[2], np.zeros((1, 5)))
        d = select.nearest(continuous(65., (-8.9, -2.3, -6.7, -3.9, -2.2)))
        theta = d.reset.copy()
        theta[model.SHADOW] = 1.
        knots = jnp.array(d.landmarks.knots[0])
        derivative = jax.grad(lambda v: model.reshape(v, theta, d.landmarks, knots))
        self.assertAlmostEqual(float(derivative(knots[1])), 2.)
        self.assertAlmostEqual(float(derivative(knots[2])), 1.)

    def test_snap_and_selection(self):
        d = select.nearest(continuous(55., (-8.9, -2.3, -6.7, -3.9, -2.2)))
        ev = np.log2(model.parent.nits((*d.tone, *d.toning)) / 203.)
        np.testing.assert_allclose(ev, [-9., -2.5, -6.5, -4., -2.])
        collision = select.nearest(continuous(65., (-8., -2.5, -4.2, -4.1, -3.9)))
        np.testing.assert_allclose(np.log2(model.parent.nits(collision.toning) / 203.), [-4.5, -4., -3.5])
        self.assertEqual(select.nearest(continuous(60.)), study.BASELINE)
        training = {study.BASELINE.key: {"grades": {"xyz": {}, "aces": {}}}}
        records = []
        for j in study.TRANSITIONS:
            proposed = continuous(j) if j == 60. else replace(continuous(j), tone=d.tone)
            for i in range(select.SEEDS):
                candidate = proposed if i == 11 else continuous(j)
                ratio = 1. if i == 11 else 1.1
                records.append(dict(design=candidate.fields(), seed=i, iterations=300,
                                    grades=[ratio, ratio], ratio=ratio))
        result = select.select(training, records[::-1])
        self.assertEqual([s["winner"] for s in result["studies"]], [11] * 3)
        self.assertEqual(result["batches"][1], [])
        designs = [entry for batch in select.previous.batches(result) for entry in batch]
        self.assertEqual([entry.transition for entry in designs], [55., 65.])
        self.assertTrue(all(entry.tone == d.tone for entry in designs))
        with self.assertRaises(ValueError):
            select.select(training, records[:-1])
        with self.assertRaises(ValueError):
            select.select(training, [records[1], *records[1:]])

    def test_joint_gradient_and_loss(self):
        scene = np.array([[.03, .2, .1], [.01, .05, .2], [.25, .01, .02], [-.03, .12, .09]])
        d = study.BASELINE
        rows = []
        for mode in ("xyz", "aces"):
            _, target = study.render(d.reset, scene, mode=mode, design=d)
            unit = d.origin.copy()
            unit[model.SHADOW] = .7
            warped = select.previous._warped(d.reset, scene, d)
            rows.append((mode, unit, (warped, target, np.ones(len(scene))), 1.))
        result = select.fit(rows, 55., 5, steps=4)
        self.assertEqual(result["design"]["transition"], 55.)
        self.assertGreater(result["iterations"], 0)
        self.assertAlmostEqual(np.mean(result["grades"]), result["ratio"])
        with self.assertRaises(ValueError):
            select.fit(rows, 70., 0, steps=1)
