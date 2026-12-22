"""Test training-only placement, selected locations and per-grade weighting."""
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_black, alt_model as model, alt_shared as study


def design(**constants):
    groups = {}
    for key in constants:
        groups.setdefault(key.split("-")[0], []).append(key)
    return model.Design.make(groups, constants)


class AlternativeSharedTest(unittest.TestCase):
    def test_shared_values_override_the_seed(self):
        pairs = [("tone-peak-shared", 1000., 1170.), ("black-endpoint-shared", 48., 72.),
                 ("black-fraction-shared", .5, .31)]
        for entries in [(p,) for p in pairs] + [pairs[1:]]:
            d = design(**{k: v for k, v, _ in entries})
            low, span = study._domain(d)
            values = jnp.asarray([v for _, _, v in entries])
            self.assertTrue(np.all((values > low) & (values < low + span)))
            theta = model.decode(d.origin, d.mask("xyz"), d, locations=values)
            learned = design(**{k: v for k, _, v in entries})
            expected = model.decode(d.origin, learned.mask("xyz"), learned)
            np.testing.assert_allclose(theta, expected, atol=1.e-12)
            for k, _, v in entries:
                slot = model.SHARED[k][0]
                self.assertFalse(d.mask("xyz")[slot])
                self.assertEqual(float(theta[slot]), v)
        with self.assertRaises(ValueError):
            study.fit(model.BASELINE, [])
        with self.assertRaises(ValueError):
            study.fit(d, [("xyz", d.origin, None, 0.)])
        with self.assertRaises(ValueError):
            study.fit(d, [])

    def test_joint_fit(self):
        seed = design(**{"black-endpoint-shared": alt_black.DEFAULT, "black-fraction-shared": .5})
        goal = design(**{"black-endpoint-shared": 75., "black-fraction-shared": .7})
        scene = np.geomspace(.0005, 2., 21)[:, None] * np.asarray([1., .9, .8])
        rows = []
        for i, mode in enumerate(("xyz", "aces")):
            unit = model.BASELINE.origin.copy()
            unit[alt_black.LEVEL] = .11 + .07 * i
            target = model.render(model.decode(unit, goal.mask(mode), goal), scene, mode=mode, design=goal)[1]
            predicted = model.render(model.decode(unit, seed.mask(mode), seed), scene, mode=mode, design=seed)[1]
            mass = np.linspace(1., 4., len(scene)) * (1. + 100. * i)
            mse = np.average(np.sum(np.asarray(target - predicted)**2, axis=1), weights=mass)
            rows.append((mode, unit, (scene, np.asarray(target), mass), mse))
        outcome = study.fit(seed, rows, steps=5)
        learned = model.Design.read(outcome["design"])
        self.assertNotEqual(learned, seed)
        self.assertEqual(learned.edits, seed.edits)
        self.assertEqual(len(outcome["grades"]), 2)
        self.assertGreater(outcome["iterations"], 0)
        self.assertLessEqual(outcome["iterations"], 5)
        self.assertLess(outcome["ratio"], 1.)
        self.assertAlmostEqual(outcome["ratio"], np.mean(outcome["grades"]))
