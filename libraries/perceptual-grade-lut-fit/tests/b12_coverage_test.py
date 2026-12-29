"""Independent inverse targets, failure accounting and frozen B10 Output changes."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b10_model, b12_coverage as study, b12_model


class CoverageTests(TestCase):
    def test_full_blender_grid_and_independent_signed_samples(self):
        samples = study.probes(np.zeros((2, 3)))
        self.assertEqual(samples["signed"].shape, (11**3, 3))
        self.assertEqual(samples["synthetic"].shape, (4096, 3))
        self.assertTrue((samples["synthetic"].min(axis=0) < -100.).all())
        self.assertTrue((samples["synthetic"].max(axis=0) > 100.).all())
        grid = samples["cube"]
        self.assertEqual(grid.shape, (65**3, 3))
        np.testing.assert_array_equal(grid[[0, 64, 64 * 65, 64 * 65**2, -1]],
                                      [[0., 0., 0.], [0., 0., 1024.], [0., 1024., 0.],
                                       [1024., 0., 0.], [1024., 1024., 1024.]])
        expected = .01 * np.expm1(np.linspace(0., np.log1p(102400.), 65))
        np.testing.assert_array_equal(grid[:65, 2], expected.astype(np.float32))

    def test_blender_absolute_and_peak_relative_tolerance_are_inclusive(self):
        targets = np.array([[0., 0., 0.], [0., -16., 0.], [0., 0., 0.]])
        values = targets.copy()
        values[:, 0] = [3.e-5, 16.e-4, np.nextafter(3.e-5, 1.)]
        ratio, strict = study.errors(targets, values)
        np.testing.assert_array_equal(ratio[:2], 1.)
        checks = study.stats(targets, np.zeros(3, bool), np.zeros(3, bool), ratio, strict)
        self.assertEqual(checks["failures"], 1)
        self.assertEqual(checks["strict_failures"], 3)
        self.assertEqual(checks["residual_example"]["index"], 2)

    def test_failed_lanes_never_reenter_mixed_stacks(self):
        calls = []

        def inverse(name, values):
            calls.append(("inverse", name))
            result = values.copy()
            if name == "a":
                result[:2] = np.nan
            return result, np.arange(len(values)) == (0 if name == "a" else 1)

        def forward(name, values):
            calls.append(("forward", name))
            self.assertTrue(np.isfinite(values).all())
            values = values.copy()
            if name == "a":
                values[2, 0] += 1.
            return (values,)

        targets = np.zeros((4, 3))
        stats = study.stats(targets, *study.roundtrip((inverse, forward), "a", targets, "b"))
        self.assertEqual(calls, [("inverse", "a"), ("forward", "b"), ("inverse", "b"), ("forward", "a")])
        self.assertEqual([stats[k] for k in ("total", "unreachable", "nonfinite", "residual_failures",
                                               "failures", "strict_failures")], [4, 1, 1, 1, 3, 3])
        self.assertFalse(study._combine([stats, stats])["passed"])
        self.assertEqual(study._combine([stats, stats])["failures"], 6)
        json.dumps(stats, allow_nan=False)

    def test_unreachable_shoulder_is_excluded_from_b12_only(self):
        old = b10_model.Design(seed=8)
        new = b12_model.Design.read(old.fields())
        theta = old.reset.copy()
        theta[list(b12_model.COMPRESSION)] = [2., 0., 0.]
        targets = np.array([[0., 0., 0.], [1024., 0., 0.], [0., .25, 0.]])
        baseline = study.stats(targets, *study.roundtrip(study._programs(old), theta, targets))
        self.assertGreater(baseline["unreachable"], 0)
        self.assertEqual(baseline["nonfinite"], 0)
        opened = study.stats(targets, *study.roundtrip(study._programs(new), theta, targets))
        self.assertTrue(opened["passed"], opened)


class AblationTests(TestCase):
    def test_fixed_settings_use_original_targets_and_exclude_unsupported_pixels(self):
        keep = np.array([True, True, False, True, True])
        source = SimpleNamespace(pixels=np.ones((5, 3)), holdout=np.array([False, False, False, True, True]))
        source.halves = lambda: (~source.holdout, source.holdout)
        settings, grades, targets = {}, {}, {}
        for mode in ("xyz", "aces"):
            weights, values = {}, {}
            for weight in study.run.OBJECTIVES:
                settings[mode, weight] = mode, mode
                weights[weight] = np.array([1., 0., 0., 0., 1.]) if weight == "photo" else keep
                reference = {weight: dict(loss=1.)}
                values[weight] = dict(fit=reference, holdout=reference)
            grades[mode] = mode, np.zeros((4, 3)), keep, weights
            targets[mode] = dict(values=values)

        def evaluate(theta, scene, mode):
            self.assertEqual(theta, mode)
            rgb = np.zeros_like(scene)
            rgb[2] = -999.
            rgb[3] = [-1., -2., 0.]
            coords = np.zeros_like(scene)
            coords[:, 0] = 1.
            edited = coords.copy()
            edited[3, 0] = 2.
            return [(rgb, coords)] + [(rgb, edited)] * 3

        row = dict(code=study.BASE, budget=[4, 200], targets=targets)
        with patch.object(study, "_ablation_program", return_value=evaluate):
            results = study.ablation(None, settings, source, grades, row)["variants"]
            self.assertEqual(results["original"]["holdout"], 0.)
            alt = results["no_rgb"]
            self.assertEqual(alt["photo"], 0.)
            self.assertEqual(alt["holdout"], 75.)
            self.assertEqual((alt["negative"], alt["total"], alt["minimum"]), (4, 16, -2.))
            self.assertEqual(alt["domains"]["xyz"]["negative"], 2)
            targets["xyz"]["values"]["uniform"]["fit"]["uniform"]["loss"] = 2.
            with self.assertRaisesRegex(ValueError, "reproduce"):
                study.ablation(None, settings, source, grades, row)
