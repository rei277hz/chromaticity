"""JSON CLI contracts for the current reference model."""
from importlib.resources import files
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from color_tools.perceptual_grade_reference.model import Model, Settings


class CLITests(unittest.TestCase):
    def invoke(self, request):
        executable = Path(str(files("tests.reference") / "evaluate")).resolve()
        with tempfile.TemporaryDirectory() as directory:
            return subprocess.run(
                [str(executable)], input=json.dumps(request), text=True,
                capture_output=True, cwd=directory,
            )

    def test_forward_inverse_with_warp_exposure_and_unlimited_output(self):
        values = [[.18, .18, .18], [.22, .19, .17]]
        warp = {
            "exposure_stops": [.5, .25, 0., 0., -.25, -.5],
            "half_influence_saturation": .25,
        }
        output = {"limit_to_gamut": False, "gamut": "rec2020"}
        settings = Settings(warp=warp)
        model = Model(settings, "ACEScg")
        request = {
            "operation": "forward", "values": values, "space": "ACEScg",
            "warp": warp, "output": output,
        }
        response = self.invoke(request)
        self.assertEqual(response.returncode, 0, response.stderr)
        output = np.asarray(json.loads(response.stdout)["value"])
        np.testing.assert_allclose(output, model.forward(values), rtol=2.e-12, atol=1.e-14)

        inverse = self.invoke({**request, "operation": "inverse", "values": output.tolist()})
        self.assertEqual(inverse.returncode, 0, inverse.stderr)
        result = json.loads(inverse.stdout)
        self.assertEqual(result["status"], ["root", "root"])
        np.testing.assert_allclose(model.forward(result["value"]), output, rtol=2.e-8, atol=5.e-10)

    def test_invalid_gamut_and_limiter_values_are_rejected(self):
        for setting in ({"output": {"gamut": "p3"}},
                        {"output": {"limit_to_gamut": 1}}):
            response = self.invoke({"values": [[.2, .2, .2]], **setting})
            with self.subTest(setting=setting):
                self.assertNotEqual(response.returncode, 0)

    def test_final_output_is_explicit_and_inverse_always_open(self):
        rgb = [[-.4, 1., .2]]
        request = {"values": rgb, "space": "ACEScg"}

        def result(**options):
            return json.loads(self.invoke({**request, **options}).stdout)["value"]

        np.testing.assert_allclose(result(), rgb, atol=1.e-13)
        np.testing.assert_allclose(result(output={}), [[0., 1., .2]], atol=1.e-13)
        for output in ({}, {"gamut": "rec709", "cyan_limit": 1.6, "roll_off": 2.5}):
            with self.subTest(output=output):
                np.testing.assert_allclose(result(operation="inverse", output=output), rgb, atol=1.e-13)
