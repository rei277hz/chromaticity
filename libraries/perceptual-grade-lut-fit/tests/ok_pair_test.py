"""Cross-check materialized AP1 precision and the paired photographic decomposition."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import linear, ok_model, ok_pair, ok_train, pg01_model


class PairTests(unittest.TestCase):
    def test_roundtrip(self):
        scene = np.array([[.15, .12, .9], [1., 1., 1.], [0., 0., 0.], [1., -.1, .6]])
        for space in ok_pair.SPACES:
            d = ok_model.design(space)
            kernels = ok_pair.compile_single(d, len(scene))
            final, error, worst = ok_pair.single_precision(kernels, d.reset, scene, True)
            self.assertEqual(worst["index"], int(np.argmax(error)))
            self.assertTrue(jax.config.x64_enabled)
            np.testing.assert_allclose(final, scene, atol=1.e-5)
            self.assertLess(float(error.max()), 1.e-5)

    def test_mask_and_contribution(self):
        chart = SimpleNamespace(holdout=np.array([False, True, True]), region=np.array([0, 0, 1]),
                                regions=("a", "b"))
        scene = np.array([[1., 1., 1.], [1., -.1, 0.], [1., .1, 0.]])
        scores = dict(cam=np.array([5., 2., 4.]), oklch=np.array([2., 3., 1.]))
        stats = ok_pair.compare_pixels(chart, scene, np.array([4., 1., 3.]), scores, scores, "holdout")
        self.assertEqual(stats["oklch_win_weight"], .75)
        self.assertEqual(stats["signed"]["cam"], .5)
        self.assertEqual(stats["regions"]["b"]["cam"], 3.)
        self.assertEqual(stats["double"]["cam"], 3.5)
        display = dict(stats, double=dict(stats["double"], cam=1.5))
        grades = [dict(mode="xyz", holdout=stats)] * 2 + [dict(mode="aces", holdout=display)] * 7
        totals = ok_pair.aggregate(grades, "holdout")
        self.assertAlmostEqual(totals["balanced"]["double"]["cam"], 2.5)
        self.assertAlmostEqual(totals["Equal grades"]["double"]["cam"], 17.5 / 9.)

    def test_zero_weight_extreme(self):
        stats = ok_pair.precision_stats(np.array([1.e-6, 1.e-5, .02]), np.array([1., 1., 0.]),
                                        np.array([False, False, True]))
        self.assertEqual(stats["maximum"], .02)
        self.assertEqual(stats["photo_p999"], 1.e-5)
        self.assertEqual(stats["thresholds"]["0.001"], dict(count=1, photo_fraction=0.))

    def test_signed_thresholds_and_conditional_weights(self):
        error = np.array([2.e-8, 1.e-6, .01, .02])
        negative = np.array([False, True, False, True])
        weights = np.array([2., 1., 1., 0.])
        result = ok_pair.precision_stats(error, weights, negative, breakdown=True, double=True)
        self.assertEqual(result["thresholds"]["2e-08"], dict(count=3, photo_fraction=.5))
        self.assertEqual(result["signed"]["weight"], .25)
        self.assertEqual(result["signed"]["thresholds"]["2e-08"], dict(count=2, photo_fraction=1.))
        self.assertEqual(result["nonnegative"]["thresholds"]["2e-08"], dict(count=1, photo_fraction=1. / 3.))
        self.assertEqual(result["signed"]["photo_p999"], 1.e-6)
        self.assertEqual(result["signed"]["maximum"], .02)
        weights[1] = 0.
        stats = ok_pair.precision_stats(error, weights, negative, breakdown=True)
        self.assertIsNone(stats["signed"]["thresholds"]["0.01"]["photo_fraction"])
        self.assertEqual(stats["signed"]["thresholds"]["0.01"]["count"], 1)
        json.dumps(stats, allow_nan=False)

    def test_refit_metadata_and_replay(self):
        # Identical supported distributions in the two halves make the
        # expected reset error exactly one for each of the three metrics.
        source = np.tile([[.03, .08, .15], [1., .15, -.15]], (2, 1))
        xyz = source @ linear.AP1_TO_XYZ_D65.T
        chart = SimpleNamespace(pixels=xyz, holdout=np.array([False, False, True, True]),
                                region=np.array([0, 1, 0, 1]), regions=("a", "b"))
        mass = np.array([.75, .25, .75, .25])
        targets, inputs, fits = {}, {}, []
        for i in range(9):
            grade, mode = f"look-{i}", "xyz" if i < 2 else "aces"
            reference = np.asarray(ok_train.viewed(source, mode))
            targets[grade] = reference * .95
            mse = ok_train.normalization(reference[:2], targets[grade][:2], mass[:2])
            common = dict(grade=grade, mode=mode, corpus_sha256="corpus")
            inputs[grade] = dict(training=dict(common, chart_sha256="256"),
                                 validation=dict(common, chart_sha256="512"), mse=mse)
            scores = {key: dict(mix=1.) for key in ok_pair.SPLITS}
            fits.append(dict(grade=grade, mode=mode, steps=250, controls={}, losses=scores))
        models = [dict(id=s + "-refit", space=s, layout=ok_model.design(s).layout,
                       fits=fits, landmarks={}) for s in ok_train.REFIT_SPACES]
        args = SimpleNamespace(grades=[(Path(g + ".exr"), Path(g + ".exr")) for g in inputs],
                               chart="training", validation="validation", profile="photo")
        report = dict(format=ok_train.REFITS, metrics=ok_train.METRICS, view=pg01_model.VIEW,
                      models=models, inputs=inputs)

        def samples(key, path, *args):
            return chart, targets[path.stem], mass, inputs[path.stem][key]

        compile_single = ok_pair.compile_single
        with patch.object(ok_pair.b22_fit, "inputs", samples), patch.object(
                ok_pair, "compile_single", lambda d, count: compile_single(d, len(source) * 2)):
            data = ok_pair.replay_refits(args, report)
        json.dumps(data, allow_nan=False)
        for space in ok_train.REFIT_SPACES:
            for key in ("inverse", "inverse64"):
                self.assertEqual(data[key][space]["samples"], 72)
                self.assertEqual(data[key][space]["signed"]["samples"], 36)
                self.assertEqual(data["grades"]["look-0"][key][space]["nonnegative"]["samples"], 4)
                self.assertEqual("2e-08" in data[key][space]["thresholds"], key == "inverse64")
            for split in ok_pair.SPLITS:
                total = data["totals"][split]["balanced"]
                self.assertAlmostEqual(total["double"][space], 1., places=6)
                self.assertAlmostEqual(total["double"][space],
                                       total["signed"][space] + total["nonnegative"][space])
                self.assertAlmostEqual(total["below_minus_1e_5"][space], total["signed"][space])
        with self.assertRaisesRegex(ValueError, "display transform"):
            ok_pair.replay_refits(args, report | dict(view="unexpected"))
        with self.assertRaisesRegex(ValueError, "metric normalization"):
            origin = inputs["look-0"] | dict(mse=[1., 2., 3.])
            ok_pair._check_inputs([(chart, targets["look-0"], mass)], origin)
        fits[0]["steps"] = 100
        with self.assertRaisesRegex(ValueError, "250-step"):
            ok_pair.replay_refits(args, report)

    def test_nonfinite_is_rejected(self):
        invalid = lambda theta, pixels: np.full_like(pixels, np.nan)
        with self.assertRaisesRegex(ValueError, "finite float32"):
            ok_pair.single_precision((invalid,) * 3, np.ones(3), np.ones((2, 3)), True)
