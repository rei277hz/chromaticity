"""Check the two-control angle bound and the sign of sampled residual motion."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_joint_diagnostics as diag, jmh_shadow as sh


class DiagnosticTests(unittest.TestCase):
    def test_angle_bounds_the_measured_directions(self):
        # Varying both directions jointly can only reduce the residual
        # energy relative to the outer envelope of monotone directions.
        rng = np.random.default_rng(20261231)
        changes = rng.normal(size=(5, 64, 3))
        mass = rng.uniform(size=64)
        mass /= mass.sum()
        for r in sh.frozen()["model"]["fits"]:
            values = r["controls"]
            bound = diag.separation(values, changes, mass)
            self.assertLess(bound["minimum_q"], 0.)
            self.assertGreater(bound["maximum_q"], 1.)
            for key in ("secant-0.875-0-pin", "bounded-0-0-pin", "secant-0.875-0.25-pin"):
                v = diag.trial.jacobian(key, values)[:2] @ changes.reshape(5, -1)
                w = v * np.repeat(np.sqrt(mass), 3)
                cosine = w[0] @ w[1] / np.prod(np.linalg.norm(w, axis=1))
                self.assertLessEqual(1. - cosine**2, bound["unique_ceiling"] + 1.e-7)

    def test_blocks_keep_subcode_precision_and_edges(self):
        codes = np.arange(7 * 5 * 3).reshape(7, 5, 3) + .125
        reduced = diag.floating.blocks(codes)
        for i in range(2):
            for j in range(2):
                patch = codes[4*i:4*i+4, 4*j:4*j+4]
                np.testing.assert_allclose(reduced[i, j], patch.mean((0, 1)))

    def test_reserve_and_validation_diagnostics(self):
        result = json.loads(Path(os.environ["DIAGNOSTIC"]).read_bytes())
        self.assertEqual(result["bounds"].keys(), sh.frozen()["inputs"].keys())
        confirmation = json.loads(Path(os.environ["CHECK"]).read_bytes())["confirmation"]["validation"]
        for name, bound in result["bounds"].items():
            self.assertLessEqual(bound["unique_ceiling"], 1.)
            for key, row in confirmation[name].items():
                if key.endswith("-pin"):
                    self.assertLessEqual(row["unique"], bound["unique_ceiling"] + 1.e-7)
        rows = json.loads(Path(os.environ["SCENES"]).read_bytes())["candidates"]
        expected = [(r["id"], k) for r in rows for k, e in r["effect"].items() if e["opposite"] > e["intended"]]
        self.assertCountEqual(expected, [(r["id"], r["role"]) for r in result["reversals"]])
        for case in result["reversals"]:
            self.assertEqual(case["absolute_tone_reversed"], 0)
            self.assertLessEqual(case["negative_input_J"], case["opposite"])
            self.assertEqual(case["encoding"]["delivered"]["opposite"], case["jpeg"]["opposite"])
