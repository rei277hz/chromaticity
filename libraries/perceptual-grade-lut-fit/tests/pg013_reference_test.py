"""Read the frozen settings on hosts that have no private EXRs."""
import os
from pathlib import Path
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    pg012_chart as chart, pg012_chart_report as report, pg013_reference as reference,
)


class ReferenceTests(unittest.TestCase):
    def test_exported_design_and_physical_controls(self):
        d = reference.design()
        data = json.loads(Path(os.environ["MODEL"]).read_text())
        self.assertEqual(data["warp_hk"], 50.)
        self.assertEqual(data["landmarks"]["Toning Shadows (EV)"], -9.5)
        self.assertEqual(data["cone_sha256"], chart.jmh.calibration_sha256())
        self.assertEqual(d.key, "PG 0.1.3")
        self.assertEqual(d.positions, tuple(data["positions"]))
        self.assertTrue(d.compensated_warp)
        self.assertEqual(data["landmarks"], {k: round(x, 10) for k, x in report.landmarks("jmh", d.positions).items()})
        self.assertEqual(sorted(g["inputs"]["mode"] for g in data["grades"].values()), ["aces"] * 7 + ["xyz"] * 2)
        for row in data["grades"].values():
            controls = row["controls"]
            recovered = chart.controls(d, chart.parameters(d, controls), row["inputs"]["mode"])
            self.assertEqual(controls.keys(), recovered.keys())
            for k in controls:
                self.assertAlmostEqual(recovered[k], controls[k], places=8)

    def test_flat_warp_density_and_inverse(self):
        colors = np.array([[40., 25., 15.], [-20., -5., 26.], [0., 5., 12.], [0., 0., 0.]])
        settings = dict(warp_radial_density_red=150., warp_radial_density_green=-95.,
                        warp_radial_hue_offset_red=17., warp_midpoint_density_red_yellow=1.)

        def brightness_squared(q):
            return q[:, 0]**2 + 50.*np.hypot(*q[:, 1:].T)

        moved = reference.evaluate_stage("hue_density", colors, settings)
        self.assertLess(moved[0, 0], colors[0, 0])
        np.testing.assert_allclose(brightness_squared(moved), brightness_squared(colors), atol=1.e-10)
        recovered = reference.evaluate_stage("hue_density", moved, settings, inverse=True)
        np.testing.assert_allclose(recovered, colors, atol=1.e-10)

    def test_identity_inverse_and_forward_output(self):
        pixels = np.array([[.2, .23, .4], [1., 0., 0.], [0., 0., 0.], [1., -.15, 2.], [-.1, -.2, -.3]])
        np.testing.assert_allclose(reference.evaluate_ap1(pixels), pixels, atol=2.e-8)
        controls = dict(warp_radial_density_red=60., toe_lift_ev=.25, toning_shadows_a=1., merged_black_level=.5)
        moved = reference.evaluate_ap1(pixels, controls)
        self.assertGreater(np.max(abs(moved - pixels)), .01)
        np.testing.assert_allclose(reference.evaluate_ap1(moved, controls, inverse=True), pixels, atol=2.e-8)
        stack = [controls, dict(warp_radial_density_blue=-35., saturation_stops=.25)]
        result = reference.evaluate_stack(pixels, stack, space="ACEScg")
        restored = reference.evaluate_stack(result, stack, inverse=True, space="ACEScg")
        np.testing.assert_allclose(restored, pixels, atol=2.e-8)
        with self.assertRaisesRegex(ValueError, "forward only"):
            reference.evaluate_ap1(moved, controls, inverse=True, gamut="ap1")


if __name__ == "__main__":
    unittest.main()
