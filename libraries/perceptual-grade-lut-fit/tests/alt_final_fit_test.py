"""Uniform training of the frozen control finalists uses only eligible chart rows."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_final_fit as study, linear, xyz


class FinalFitTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.grade = self.root / "sample.exr"
        self.grade.write_bytes(b"graded")
        self.design = study.model.Design(order="TWBNA")
        output = study.model.Design.make({"output": ["power-half"]})
        selection = {"phase": "refine", "next": [self.design.fields(), output.fields()]}
        (self.root / "selection.json").write_text(json.dumps(selection))

    def run_fit(self, batch, mode):
        output = self.root / f"{mode}-{batch}"
        args = ["fit", "--chart", str(self.root), "--grade", str(self.grade), "--mode", mode,
                "--selection", str(self.root / "selection.json"), "--previous", str(self.root / "unused"),
                "--batch", str(batch), "--shard", "31", "--output-dir", str(output)]
        with patch("sys.argv", args):
            study.main()
        self.assertTrue((output / "done").is_file())
        return json.loads((output / "result.json").read_text())

    def test_skip_unused_slots_and_bypassed_output(self):
        self.assertIsNone(self.run_fit(1, "xyz"))
        self.assertIsNone(self.run_fit(2, "aces"))

    def test_only_graded_display_pixels_are_filtered(self):
        rgb = np.array([[.4, .2, .1], [-.001, .3, .8], [.6, 1.001, .2], [.5, .4, .3]])
        grade = np.tile(rgb @ linear.REC709_TO_XYZ_D65.T, (4, 1))
        source = np.tile([[-.2, .4, 3.]], (16, 1))
        source[:, 1] += np.arange(16)
        chart = xyz.Chart(source, np.zeros(16), np.arange(16) >= 8, ("all",), 4, "test")
        for mode, rows in (("aces", [0, 3, 4, 7]), ("xyz", list(range(8)))):
            scene, target, mass = study.training(chart, grade, mode)
            np.testing.assert_allclose(scene, source[rows] @ linear.XYZ_D65_TO_AP1.T)
            np.testing.assert_allclose(target, xyz.reference_ucs(grade[rows]))
            np.testing.assert_allclose(mass, np.full(len(rows), 1. / len(rows)))

    def test_refit_and_reset(self):
        n = 256**2
        source = np.tile([[.2, .3, .4]], (n, 1))
        chart = xyz.Chart(source, np.zeros(n), np.arange(n) >= n // 2, ("all",), 256, "training")
        grade = np.full_like(source, 4.)
        grade[::n // 4] = linear.REC709_TO_XYZ_D65 @ [.3, .2, .5]
        target = xyz.reference_ucs(grade[[0, n // 4]])
        theta = self.design.reset.copy()
        theta[0] += .1
        records = [{"start": i, "iterations": 750, "termination": "limit", "settings": theta.tolist(),
                    "jax_loss": 1. if i == 7 else 3.} for i in range(32)]
        for reset_error, winner in ((2., 7), (.5, None)):
            def render(settings, scene, **kwargs):
                error = reset_error if np.array_equal(settings, self.design.reset) else 1.
                return scene, target + [error, 0., 0.]

            with (patch.object(study.alt_order_run, "pin", return_value=5) as pin,
                  patch.object(xyz, "load_chart", return_value=chart),
                  patch.object(xyz, "read_image", return_value=grade),
                  patch.object(study.alt_batch, "solve", return_value=([records], {})) as solve,
                  patch.object(study.model, "render", side_effect=render)):
                result = self.run_fit(0, "aces")
            pin.assert_called_once_with(31)
            (data,), jobs, mode, fit, workers = solve.call_args.args
            self.assertEqual((mode, fit, workers), ("aces", {"max_iterations": 750, "solver": "scaled"}, 5))
            self.assertEqual([(d, i) for d, i, _ in jobs], [(self.design, i) for i in range(32)])
            np.testing.assert_allclose(data[2], [.5, .5])
            self.assertEqual(result["design"], self.design.fields())
            self.assertEqual((result["grade"], result["mode"], result["chart"]), ("sample", "aces", "training"))
            self.assertEqual(result["target"], sha256(b"graded").hexdigest())
            self.assertEqual(result["start"], winner)
            self.assertAlmostEqual(result["loss"], min(1., reset_error**2))
            np.testing.assert_array_equal(result["theta"], theta if winner is not None else self.design.reset)
            self.assertEqual(len(result["starts"]), 32)
            self.assertEqual(result["starts"][7], {"start": 7, "iterations": 750, "termination": "limit", "loss": 1.})
