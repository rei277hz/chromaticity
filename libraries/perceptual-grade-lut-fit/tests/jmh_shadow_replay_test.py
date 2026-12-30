"""Replay a merged tint and Shadow Depth on two small, matched photographic charts."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_shadow as sh, jmh_shadow_replay as replay
from color_tools.perceptual_grade_lut_fit import jmh_trial, linear, ok_pair, ok_train


class ReplayTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "decision.json"
        self.args = SimpleNamespace(decision=self.path, slot=1, lane=1, chart="training",
                                    validation="validation", profile="photo", grades=[])
        self.state = dict(format=jmh_trial.FORMAT, models=[dict(id="current")], inputs=[], mse={})

    def test_unused_slot_preserves_frozen_digest(self):
        self.path.write_text(json.dumps(self.state))
        digest = sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(replay.replay(self.args), dict(unused=True, slot=1, decision=digest))
        self.path.write_text(json.dumps(self.state | dict(format="unrelated")))
        with self.assertRaisesRegex(ValueError, "decision"):
            replay.replay(self.args)

    def test_replay_shadow_design(self):
        key = "d25+m8"
        d = sh.design(key)
        source = np.tile([[.1, .08, .15], [1., .15, -.15]], (2, 1))
        xyz = source @ linear.AP1_TO_XYZ_D65.T
        holdout = np.array([False, False, True, True])
        chart = SimpleNamespace(pixels=xyz, holdout=holdout, halves=lambda: (~holdout, holdout),
                                region=np.array([0, 1, 0, 1]), regions=("a", "b"))
        mass = np.array([.75, .25, .75, .25])
        model = dict(id=key, layout=d.layout, fits=[], landmarks={}, probes={"tone_unique": .43})
        self.state["models"].append(model)
        targets = {}
        for i in range(9):
            grade, mode = f"look-{i}", "xyz" if i < 2 else "aces"
            path = Path(grade + ".exr")
            self.args.grades.append((path, path))
            reference = np.asarray(ok_train.viewed(source, mode))
            targets[grade] = reference * .95
            self.state["mse"][grade] = ok_train.normalization(reference[:2], targets[grade][:2], mass[:2])
            self.state["inputs"].append(dict(grade=grade, mode=mode, corpus_sha256="corpus", chart_sha256="training"))
            # Shadow Depth at zero gives an exact reset. Supplying it explicitly
            # requires the shadow parameter reader in both validation replays.
            costs = {k: 1. for k in (*ok_train.METRICS, "mix")}
            model["fits"].append(dict(grade=grade, mode=mode, controls={sh.DEPTH: 0.}, inverse=[{"error": .1}],
                                      inverse_error=.1, losses=dict(train=costs, holdout=costs, uniform_holdout=costs)))
        self.path.write_text(json.dumps(self.state))

        def samples(split, path, profile, mode, objective, size):
            self.assertEqual(size, 256 if split == "training" else 512)
            info = dict(grade=path.stem, mode=mode, corpus_sha256="corpus", chart_sha256=split)
            return chart, targets[path.stem], mass, info

        compile_single = ok_pair.compile_single
        with (patch.object(replay.run, "pin"), patch.object(replay.b22_fit, "inputs", samples),
              patch.object(ok_pair, "compile_single", lambda d, count: compile_single(d, len(source) * 2))):
            result = replay.replay(self.args)
            self.args.grades.reverse()
            with self.assertRaisesRegex(ValueError, "validation looks"):
                replay.replay(self.args)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["decision"], sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(result["id"], key)
        self.assertEqual(result["model"]["probes"], model["probes"])
        self.assertAlmostEqual(result["model"]["totals"]["both"]["validation"]["mix"], 1., places=6)
        for row in result["model"]["fits"]:
            self.assertEqual(len(row["inverse"]), 2)
            self.assertEqual(row["inverse_error"], .1)
            cov = result["model"]["coverage"][row["grade"]]
            self.assertEqual(cov["samples"], 4)
            self.assertAlmostEqual(cov["negative_ap1"], .25)
            self.assertEqual(len(cov["intervals"]["toning"]), 5)
        for precision in ("inverse", "inverse64"):
            self.assertEqual(result["replay"][precision][key]["samples"], 72)
