"""Conformance of the F9-044 transition study and the original closed-form pipeline."""
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    balance_replay, f9_model as f9, f9_transition as study, warp_fit,
)


class TransitionTest(unittest.TestCase):
    def test_control_and_profiles(self):
        base = f9.BASELINE
        control = study.Model("reciprocal")
        scene = np.geomspace(.0003, 2., 48)[:, None] * np.array([.13, 1., .44])
        scene = np.concatenate((scene, -scene, [[0., 0., 0.]]))
        mass = np.ones(len(scene))
        z = base.origin.copy()
        z[study.CONTROLS] = [.38, .13, .82]
        theta = f9.decode(z, base.mask("xyz"), base)
        targets = np.asarray(f9.render(theta, scene, mode="xyz", design=base)[1])
        np.testing.assert_allclose(control.render(theta, scene, mode="xyz", design=base)[1], targets)
        self.assertEqual(balance_replay.cost(base, backend=f9), balance_replay.cost(base, backend=control))
        for law in ("bridge3", "smooth"):
            backend = study.Model(law)
            result = backend.grade(theta, scene, design=base)
            recovered = backend.grade(theta, result, design=base, inverse=True)
            np.testing.assert_allclose(recovered, scene, atol=1.e-8)
            self.assertTrue(all(v["passed"] for v in backend.screen(base, theta, scene, "xyz", mass).values()))
        prepared = study.prepare([("xyz", z, (scene, targets, mass), 1.)])
        result = study.placement("reciprocal", prepared, 1, seeds=(base.locations[5],), limit=5)
        self.assertAlmostEqual(result["best"]["ratio"], 0.)
        self.assertEqual(result["rounded"], 70.)
        self.assertEqual([r["a"] for r in result["neighbors"]], [65., 70., 75.])
        for kind in study.axis.KINDS:
            fraction = study.response(kind, 50.)
            self.assertAlmostEqual(fraction["50"], .5 if kind.startswith("smooth") else 1.)
        self.assertEqual(study.design_at(90.).locations[5], 90.)

    def test_matched_fit(self):
        scene = jnp.geomspace(.01, 3., 12)[:, None] * jnp.array([1., .24, .3])
        backend = study.Model("smooth")
        design = study.design_at(55.)
        target = backend.render(design.reset, scene, mode="xyz", design=design)[1]
        rows = {"photo": (scene, target + .01, np.ones(len(scene)))}
        result = warp_fit.fit(design, rows, "xyz", 1, 8, 2, model=backend)
        self.assertEqual(len(result["photo"]["starts"]), 8)
        self.assertTrue(np.isfinite(result["photo"]["loss"]))

