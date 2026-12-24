"""Continuous placement, positive destination gaps, selection and independent replay."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_hue as study, control_hue_select as select, control_toning_search as search, full,
)


def training():
    return {d.key: {"design": d.fields(), "grades": {"easy": {"loss": 1.}, "hard": {"loss": 100.}}}
            for d, in study.INITIAL}


def placement(seed, design, ratio):
    return {"seed": seed.key, "design": design.fields(), "ratio": ratio,
            "grades": [ratio, ratio], "iterations": 20, "stop": "test"}


class HueSelectionTest(unittest.TestCase):
    def test_knots_and_closure(self):
        for unit in product([0., 1.], repeat=6):
            angles = select.knots(np.array(unit), None)[0]
            self.assertTrue(study.valid(angles))
            np.testing.assert_allclose(select.unit(angles), unit)
        for d, in study.INITIAL:
            np.testing.assert_allclose(select.knots(select.unit(d.angles))[0], d.angles)
        point = np.array([.3, .35, .2, .7, .5, .6])
        jac = select.knots_jac(point, None)[0]
        delta = np.arange(6) * 1.e-6
        numerical = (select.knots(point + delta)[0] - select.knots(point - delta)[0]) * .5
        np.testing.assert_allclose(jac @ delta, numerical, atol=1.e-10)

    def test_destinations(self):
        rng = np.random.default_rng(71)
        for d in (study.BLUE, study.WARM):
            for _, _, z in search.tasks([d], "xyz", starts=8):
                encoded = select.encode_destinations(z, d.angles)
                decoded = select.destinations(jnp.asarray(encoded), jnp.asarray(d.angles))
                np.testing.assert_allclose(decoded, z, atol=1.e-12)
            for _ in range(8):
                position = rng.uniform(size=6)
                angles = select.knots(position)[0]
                encoded = jnp.asarray(rng.uniform(size=len(d.origin)))
                decoded = select.destinations(encoded, angles)
                values = study.PARENT.warp_values(np.asarray(decoded))
                self.assertTrue(study.PARENT.certified(values, widths=study.spans(np.asarray(angles))))
        z = study.BASELINE.origin.copy()
        z[study.ROTATIONS[0]] += 80. / 360.
        with self.assertRaises(ValueError):
            select.encode_destinations(z, study.BASELINE.angles)

    def test_selection(self):
        scores = training()
        scores[study.UNIFORM[-1].key]["grades"]["easy"]["loss"] = .65
        scores[study.UNIFORM[-2].key]["grades"]["hard"]["loss"] = 80.
        starts = select.seeds(scores)
        self.assertEqual(starts[3:5], study.UNIFORM[-1:-3:-1])
        options = [study.Design((32.125 + i, 90, 150, 210, 270, 330.1201)) for i in range(4)]
        designs = [study.BASELINE, study.WARM, study.BLUE, options[0], *options]
        records = [placement(d, result, 1. - .01 * i)
                   for i, (d, result) in enumerate(zip(starts, designs, strict=True))]
        selection = select.select(scores, records[::-1])
        self.assertEqual([d for d, in select.batches(selection)], options[:0:-1])
        self.assertEqual(select.select(scores, records), selection)
        selection["batches"][0][0]["angles"][0] = 36.
        with self.assertRaises(ValueError):
            select.batches(selection)
        with self.assertRaises(ValueError):
            select.select(scores, records[:-1])
        empty = select.select(scores, [placement(d, study.BLUE, 1.) for d in starts])
        self.assertEqual(select.batches(empty), [[], [], []])
        bad = training()
        del bad[study.BLUE.key]["grades"]["hard"]
        with self.assertRaises(ValueError):
            select.seeds(bad)

    def test_joint_fit_and_training_cache(self):
        d = study.BLUE
        scene = np.array([[0., 0., 0.], [.24, .12, .09], [.01, .05, .2], [.21, .24, -.01]])
        z = search.tasks([d], "xyz", starts=8)[2][2]
        theta = study.decode(z, d.mask("xyz"), d)
        expected = study.predict(theta, scene, mode="xyz", design=d)[1]
        target = np.asarray(expected) + .5
        data = (scene, target, np.ones(len(scene)))
        winners = [("grade", "xyz", design, 2, .75, z, theta, data) for design, in study.INITIAL]
        with TemporaryDirectory() as folder, patch.object(select.previous, "training_winners", return_value=winners):
            training = select.prepare(SimpleNamespace(output_dir=Path(folder)))
            rows = list(select.rows(Path(folder), training, d))
        mode, start, samples, scale = rows[0]
        np.testing.assert_array_equal(start, z)
        np.testing.assert_allclose(samples[0], select.control_model.enter(theta, scene))
        self.assertAlmostEqual(scale, .75)
        start = select.encode_destinations(start, d.angles)
        blocks = search._blocks(samples, 3)
        score = lambda a: select.gradient(start, (a,), blocks, mode, study.BASELINE)
        angles = np.array(d.angles, dtype=float)
        value, (grad, (angular,)) = score(angles)
        self.assertAlmostEqual(float(value), .75)
        self.assertTrue(np.isfinite(grad).all())
        np.testing.assert_array_equal(grad[:9], 0.)
        self.assertGreater(np.linalg.norm(grad[full.WARP]), 0.)
        delta = np.arange(6) * 1.e-5
        np.testing.assert_allclose(angular @ delta, (score(angles + delta)[0] - score(angles - delta)[0]) * .5,
                                   rtol=1.e-5, atol=1.e-9)
        result = select.fit(rows, d, steps=4)
        self.assertLess(result["ratio"], 1.)
        self.assertTrue(study.valid(result["design"]["angles"]))
