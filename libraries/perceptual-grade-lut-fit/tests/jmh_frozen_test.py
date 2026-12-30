"""The frozen model needs only its physical sliders and the two source charts."""
from copy import deepcopy
import json
from math import log2
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b22_fit, jmh_frozen as frozen, linear, ok_model, ok_reference, ok_train, pg01_spec as spec,
)


def _fixture():
    peak = log2(1000. / spec.REFERENCE)
    grid = [-8., log2(.18), peak, -9.5, -4.25, -1., peak, 55., .36, .075, .325, .525, .7, peak]
    layout = grid.copy()
    for i in (*range(7), 13):
        layout[i] = float(ok_model.neutral(spec.REFERENCE * 2.**grid[i], "jmh"))
    d = ok_model.design("jmh", layout)
    model = dict(id="round-3", name="JMh 3", space="jmh", layout=layout, fits=[],
                 grid=dict(zip(frozen.NAMES, grid, strict=True)))
    scene = np.tile([[.03, .08, .15], [1., .15, -.15], [1., 1., 1.]], (2, 1))
    chart = SimpleNamespace(pixels=scene @ linear.AP1_TO_XYZ_D65.T, holdout=np.arange(6) >= 3)
    mass = np.array([.75, .25, 0., .75, .25, 0.])
    inputs, targets = {}, {}
    for i in range(9):
        grade, mode = f"look-{i}", "xyz" if i < 2 else "aces"
        reference = np.asarray(ok_train.viewed(scene, mode))
        target = reference * .95
        target[[2, 5]] = 100.
        targets[grade] = target
        mse = ok_train.normalization(reference[:2], target[:2], mass[:2])
        common = dict(grade=grade, mode=mode, objective="photo", recipe="test", photo_count=100,
                      weights_sha256="profile", corpus_sha256="corpus")
        inputs[grade] = dict(training=dict(common, chart_sha256="256", grade_sha256=grade+"-256"),
                             validation=dict(common, chart_sha256="512", grade_sha256=grade+"-512"),
                             mse=list(mse))
        names = spec.GRADE_NAMES if mode == "xyz" else spec.CONTROL_NAMES
        controls = {k: spec.DEFAULTS[k] for k in names}
        controls["exposure"] = .05 * (i + 1)
        if mode == "aces":
            controls["compression_strength"] = .5
        # Derive expected scores through the public physical-slider stack.
        rgb = ok_reference.evaluate(d, scene[:2], controls, space="ACEScg",
                                    gamut=None if mode == "xyz" else "ap1")
        residual = ok_train.features(ok_train.viewed(rgb, mode)) - ok_train.features(target[:2])
        squared = np.sum(np.asarray(residual).reshape(2, 3, 3)**2, axis=2)
        scores = np.average(squared, axis=0, weights=mass[:2]) / mse
        loss = dict(zip(frozen.METRICS, scores.tolist(), strict=True), mix=float(scores.mean()))
        model["fits"].append(dict(grade=grade, mode=mode, controls=controls, optimizer={"omit": True},
                                  losses=dict(holdout=loss, validation=loss, train={})))

    def samples(path, destination, profile, mode, objective, size):
        key = "training" if size == 256 else "validation"
        return chart, targets[destination.stem], mass, inputs[destination.stem][key]

    return model, inputs, samples


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model, inputs, samples = _fixture()
        cls.samples = staticmethod(samples)
        cls.data = json.loads(json.dumps(frozen.record(model, inputs), sort_keys=True, allow_nan=False))

    def test_round_trip_without_solver(self):
        d, controls = frozen.load(self.data)
        self.assertEqual(d.layout, tuple(self.data["model"]["layout"]))
        self.assertEqual(len(controls), 9)
        self.assertEqual(len(controls["look-0"]), 61)
        self.assertEqual(len(controls["look-8"]), 64)
        for row in self.data["model"]["fits"]:
            self.assertEqual(set(row), {"grade", "mode", "controls", "losses"})
            self.assertEqual(set(row["losses"]), {"holdout", "validation"})
        with patch.object(b22_fit, "inputs", self.samples):
            scores = frozen.verify(self.data, "chart", "external", "photo", "primary", "validation")
        self.assertEqual(set(scores), set(controls))
        self.assertGreater(scores["look-0"]["holdout"]["mix"], 0.)
        self.assertGreater(scores["look-8"]["validation"]["mix"], 0.)

    def test_reject_wrong_design_and_malformed_looks(self):
        for field, value in (("id", "fixed"), ("space", "cam")):
            data = deepcopy(self.data)
            data["model"][field] = value
            with self.assertRaisesRegex(ValueError, "rounded JMh"):
                frozen.load(data)
        data = deepcopy(self.data)
        data["model"]["layout"][8] = .5
        with self.assertRaisesRegex(ValueError, "disagree"):
            frozen.load(data)
        data = deepcopy(self.data)
        data["model"]["fits"][0]["controls"]["compression_strength"] = 0.
        with self.assertRaisesRegex(ValueError, "61 physical controls"):
            frozen.load(data)
        data = deepcopy(self.data)
        data["model"]["fits"][-1]["controls"]["cr_spread"] = -100.
        with self.assertRaisesRegex(ValueError, "Linear"):
            frozen.load(data)
        data = deepcopy(self.data)
        data["model"]["fits"][-1] = data["model"]["fits"][0]
        with self.assertRaisesRegex(ValueError, "grades"):
            frozen.load(data)
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            frozen.load(None)

    def test_changed_input_score_settings_or_normalization(self):
        with patch.object(b22_fit, "inputs", self.samples):
            for reason in ("chart", "training scales", "holdout", "validation"):
                data = deepcopy(self.data)
                row = data["model"]["fits"][0]
                origin = data["inputs"][row["grade"]]
                if reason == "chart":
                    origin["validation"]["grade_sha256"] = "edited"
                elif reason == "training scales":
                    origin["mse"][0] *= 2.
                elif reason == "holdout":
                    row["controls"]["exposure"] += .2
                else:
                    row["losses"]["validation"]["cam"] += 1.
                with self.assertRaisesRegex(ValueError, reason):
                    frozen.verify(data, "chart", "external", "photo", "primary", "validation")


@unittest.skipUnless(os.environ.get("STUDY_SPEC"), "Requires the frozen candidate and chart returns")
class SelectedTests(unittest.TestCase):
    def test_chart_replay(self):
        data = json.loads(Path(os.environ["STUDY_SPEC"]).read_text(encoding="utf-8"))
        paths = ("CHART", "VALIDATION", "PROFILE", "PRIMARY_GRADES", "VALIDATION_GRADES")
        scores = frozen.verify(data, *(Path(os.environ["STUDY_" + key]) for key in paths))
        self.assertEqual(len(scores), 9)
        for grade in scores.values():
            self.assertEqual(set(grade), {"holdout", "validation"})
