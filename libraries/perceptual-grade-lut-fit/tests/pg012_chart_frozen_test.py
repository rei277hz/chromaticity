"""Replay the rounded research Grade using only its exported physical settings."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b22_fit, linear, ok_score, ok_train, pg012_chart as model, pg012_chart_report as report,
)


class FrozenTests(unittest.TestCase):
    def test_replay(self):
        data = json.loads(Path(os.environ["MODEL"]).read_text())
        variant = os.environ.get("VARIANT", "cam")
        d = model.design(variant, data["positions"])
        self.assertEqual(data["code"], d.key)
        if variant == "pg013":
            from color_tools.perceptual_grade_lut_fit import pg013_reference
            self.assertEqual(d, pg013_reference.design())
            self.assertEqual(data["warp_hk"], model.WARP_HK)
            self.assertEqual(data["space"], "jmh")
        self.assertEqual(data["cone_sha256"], (model.cam if d.space == "cam" else model.jmh).calibration_sha256())
        self.assertEqual(data["view"], model.cam.VIEW)
        self.assertEqual(data["metrics"], list(ok_train.METRICS))
        self.assertFalse(data["decision"]["reasons"])
        self.assertEqual(data["landmarks"], {k: round(x, 10) for k, x in report.landmarks(d.space, d.positions).items()})
        self.assertEqual(sorted(r["inputs"]["mode"] for r in data["grades"].values()), ["aces"] * 7 + ["xyz"] * 2)
        for name, row in data["grades"].items():
            settings, mode = row["controls"], row["inputs"]["mode"]
            theta = model.parameters(d, settings)
            values = model.controls(d, theta, mode)
            self.assertEqual(set(values), set(settings))
            for key in settings:
                self.assertAlmostEqual(values[key], settings[key], places=8)
            for size, label, source in ((256, "holdout", "inputs"), (512, "validation", "external")):
                path = Path(os.environ[f"GRADES_{size}"]) / (name + ".exr")
                chart, target, mass, info = b22_fit.inputs(Path(os.environ[f"CHART_{size}"]), path,
                    Path(os.environ["PROFILE"]), mode, "photo", size)
                self.assertEqual(info, row[source])
                scene = chart.pixels @ linear.XYZ_D65_TO_AP1.T
                if size == 256:
                    train = ~chart.holdout & (mass > 0.)
                    mse = ok_train.normalization(ok_train.viewed(scene[train], mode), target[train], mass[train])
                    scene, target, mass = (v[chart.holdout] for v in (scene, target, mass))
                gamut = "ap1" if mode == "aces" else None
                if variant == "pg013":
                    rgb = pg013_reference.evaluate_ap1(scene, settings, gamut=gamut)
                else:
                    rgb = model.evaluate_ap1(d, scene, settings, gamut=gamut)
                delta = ok_train.features(ok_train.viewed(rgb, mode)) - ok_train.features(target)
                loss = ok_score.losses(np.sum(np.asarray(delta).reshape(-1, 3, 3)**2, axis=-1), mass, mse)
                for metric, value in loss.items():
                    self.assertAlmostEqual(value, row[label][metric], places=8, msg=f"{name} {label} {metric}")


if __name__ == "__main__":
    unittest.main()
