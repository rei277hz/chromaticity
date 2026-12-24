"""Frozen F9 replay, independent validation and convergence diagnostics."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    chart_fit, chart_weights, f9_fit, f9_model as model, f9_replay as study, full, linear, optimizer, xyz,
)


def _trial(design, source, mode, pixels, weights, phase):
    count, limit = f9_fit.BUDGET[phase]
    unit = design.origin.copy()
    unit[0] = .6
    unit[full.WARP.start] = 1.
    theta = model.decode(unit, design.mask(mode), design)
    winners = {}
    for key, mass in weights.items():
        scene, target, w = chart_fit.training_inputs(source, pixels, mass, mode)
        error = np.asarray(model.render(theta, scene, mode=mode, design=design)[1]) - target
        loss = optimizer.replay_loss(error, w)
        starts = [dict(start=i, iterations=3, stop="done", loss=loss if i == count - 1 else 2. * loss)
                  for i in range(count)]
        winners[key] = dict(loss=loss, unit=unit.tolist(), start=count - 1, starts=starts)
    return dict(mode=mode, winners=winners, design=design.fields(), chart=source.digest, starts=count, limit=limit)


class F9ReplayTest(unittest.TestCase):
    def test_missing_independent_chart(self):
        with self.assertRaisesRegex(ValueError, "512 chart"):
            study.replay(SimpleNamespace(validation=None), [], [], "final", validate=True)

    def test_prefix(self):
        losses = np.full(64, 9.)
        losses[[23, 32, 48]] = [5., 3., 4.]
        fit = dict(start=32, loss=3., starts=[dict(start=i, loss=v) for i, v in reversed(list(enumerate(losses)))])
        self.assertEqual(study._prefix(fit, 20.), 5.)
        self.assertEqual(study._prefix(fit, 4.), 4.)
        self.assertEqual(study._prefix(dict(fit, start=None, loss=2.), 2.), 2.)
        for bad in (dict(fit, start=48), dict(fit, loss=1.), dict(fit, start=None)):
            self.assertRaises(ValueError, study._prefix, bad, 20.)
        for mode in ("aces", "xyz"):
            short, full_run = [study.run.search.tasks([model.BASELINE], mode, starts=n) for n in (32, 64)]
            for (_, i, x), (_, j, y) in zip(short, full_run[:32], strict=True):
                self.assertEqual(i, j)
                np.testing.assert_array_equal(x, y)

    def test_frozen_comparison(self):
        design = model.Design(ranges=("warp-exposure",))
        scene = np.array([[.12, .08, .03], [.1, .13, .2], [.2, .08, .06], [-.1, -.2, -.3],
                          [.3, .2, .1], [.4, .4, .6], [.3, .3, .3], [3., 5., 4.]])

        def chart(size):
            return xyz.Chart(scene @ linear.AP1_TO_XYZ_D65.T, np.arange(8) % 2, np.arange(8) >= 4,
                             ("first", "second"), size, str(size))

        source, validation = chart(256), chart(512)
        unit = design.origin.copy()
        unit[0] = .6
        unit[full.WARP.start] = 1.
        photo = np.array([1., 3., 0., 0., 4., 1., 0., 0.])
        rows, grades = [], {}
        entries = [dict(code="candidate", design=design.fields())]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / "weights.npz"
            chart_weights.write_profile(profile, source, photo, 1, [0., 0.])
            independent = root / "independent.npz"
            chart_weights.write_profile(independent, validation, photo, 1, [0., 0.])
            weights = chart_weights.load_profile(profile, source)[0]
            for mode, count in (("xyz", 2), ("aces", 7)):
                theta = model.decode(unit, design.mask(mode), design)
                pixels = .99 * np.asarray(model.render(theta, scene, mode=mode, design=design)[0])
                if mode == "aces":
                    # Retain the negative and HDR source rows. Only the two
                    # graded pixels outside the Rec.709 cube should be masked.
                    pixels[[2, 6]] = [-1., .1, .1]
                _, mass = study.run.objectives(source, pixels, mode, weights)
                for phase in ("short", "final"):
                    trial = _trial(design, source, mode, pixels, mass, phase)
                    for i in range(count):
                        name = mode + str(i)
                        study.run.save(root / phase, dict(trial, grade=name), name + ".json")
                        if phase == "final":
                            path = root / (name + ".exr")
                            path.write_bytes(name.encode())
                            rows.append((path, mode, profile))
                            grades[path] = pixels

            args = SimpleNamespace(chart="source", input=rows, validation="independent",
                                   validation_grades=root, validation_profile=independent)
            charts = {"source": source, "independent": validation}
            with (patch.object(xyz, "load_chart", side_effect=charts.__getitem__) as load,
                  patch.object(xyz, "read_image", side_effect=lambda path, size: grades[path] * (1. if size == 256 else .95))):
                short, _ = study.replay(args, entries, [root / "short"], "short")
                load.assert_called_once_with("source")
                before = short["xyz0"]["orders"]["candidate"]["photo"]
                self.assertFalse(before["screens"])
                self.assertNotIn("validation", before)
                self.assertRaises(ValueError, study.replay, args, entries, [root / "short"], "final", True)
                self.assertRaises(ValueError, study.replay, args, entries, [root / "short"], "short", True)
                targets, costs = study.replay(args, entries, [root / "final"], "final", True)
            self.assertEqual(set(costs["candidate"]), {"display", "open", "inverse"})
            self.assertEqual(len(targets), 9)
            for name, target in targets.items():
                display = target["mode"] == "aces"
                self.assertEqual(target["validation_retained"], 6 if display else 8)
                for key, fit in target["orders"]["candidate"].items():
                    self.assertEqual(fit["start"], 63)
                    self.assertEqual(len(fit["starts"]), 64)
                    self.assertIn(design.names()[full.WARP.start], fit["hits"])
                    self.assertEqual(fit["settings"][design.names()[full.WARP.start]], 2.)
                    self.assertTrue(fit["screens"]["open_roundtrip"]["analytic_inverse"])
                    self.assertEqual(fit["screens"]["tone"]["chart"], target["validation_retained"])
                    self.assertEqual("output" in fit["screens"], display)
                    self.assertEqual(fit["passed"], all(x["passed"] for x in fit["screens"].values()))
                    self.assertAlmostEqual(fit["prefix_loss"], 2. * fit["fit"][key]["loss"])
                    self.assertNotEqual(fit["holdout"][key]["loss"], fit["validation"][key]["loss"])
                    total = sum(x["contribution"] for x in fit["validation_regions"].values())
                    self.assertAlmostEqual(total, fit["validation"][key]["loss"])
            json.dumps((targets, costs), allow_nan=False)
