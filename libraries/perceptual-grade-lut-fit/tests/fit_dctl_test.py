"""Compare the standalone Resolve transform with the selected fit on the whole chart."""
import json
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np
from tests.support.compiler import compile_dctl

from color_tools.perceptual_grade_lut_fit import full, linear, oracle, warp, xyz
from fit_dctl import export_warp, transform


class FitDctlTest(unittest.TestCase):
    def test_warp_rounding_preserves_exposure_and_neutral_protection(self):
        fit = json.loads(Path(os.environ["FIT_REPORT"]).read_text())["best"]["settings"]
        fitted = np.array([fit[name] for name in warp.NAMES])
        for values in (warp.DEFAULTS.copy(), fitted):
            original = values.copy()
            rounded, scale = export_warp(values)
            np.testing.assert_array_equal(values, original)
            self.assertTrue(warp.certified(rounded))
            if warp.certified(original.astype(np.float32)):
                self.assertEqual(scale, 1.)
            self.assertLessEqual(abs(1. - scale), 4.e-6)
            for name, value, actual in zip(warp.NAMES, original, rounded, strict=True):
                geometric = "spread" in name or "hue_offset" in name
                self.assertEqual(actual, np.float32(value * scale if geometric else value), name)

        # Float32 rounding must never repair an invalid source fit.
        with self.assertRaisesRegex(ValueError, "invertibility certificate"):
            transform({**fit, "warp_radial_spread_30": -100.})

    def test_resolve_transform_declaration(self):
        # Resolve parses the entry point before handing the source to the GPU compiler.
        source = Path(os.environ["DCTL_SOURCE"]).read_text()
        expected = ("__DEVICE__ float3 transform(int p_Width,int p_Height,int p_X,int p_Y,"
                    "float p_R,float p_G,float p_B) {")
        self.assertEqual([line for line in source.splitlines() if "transform" in line], [expected])

    def test_standalone_opencl(self):
        source = Path(os.environ["DCTL_SOURCE"]).read_text()
        self.assertNotIn("#include", source)
        self.assertNotIn("DEFINE_UI", source)
        result = compile_dctl("cl", source)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_scene_and_separate_aces_output(self):
        report = json.loads(Path(os.environ["FIT_REPORT"]).read_text())
        theta = [report["best"]["settings"][name] for name in full.NAMES]
        chart = xyz.load_chart(os.environ["FIT_CHART"])
        self.assertEqual(report["chart"]["chart_sha256"], chart.digest)
        extra = np.array([[0., 0., 0.], [.18, .18, .18], [2., .5, -1.], [10., 12., 16.]])
        source = np.vstack((chart.pixels, extra)).astype(np.float32)
        run = subprocess.run([os.environ["DCTL_HOST"]], input=source.tobytes(),
                             stdout=subprocess.PIPE, check=True)
        actual = np.frombuffer(run.stdout, dtype=np.float32).reshape(source.shape)
        graded = oracle.scene(theta, source @ linear.XYZ_D65_TO_AP1.T,
                              variant="full", limit_to_gamut=True, gamut="ap1")
        expected = graded @ linear.AP1_TO_XYZ_D65.T
        error = np.max(abs(expected - actual), axis=1)
        relative = error / np.maximum(np.max(abs(expected), axis=1), 1.e-4)
        print("Scene peak-relative errors (median, p99, max)", np.percentile(relative, [50, 99, 100]))

        # Simulate the separate display node and compare with the float32 fitted EXR.
        candidate = actual[:len(chart.pixels)] @ linear.XYZ_D65_TO_AP1.T
        display = oracle.display_linear(candidate) @ linear.REC709_TO_XYZ_D65.T
        fitted = xyz.read_image(os.environ["FIT_IMAGE"], chart.size)
        delta = np.linalg.norm(xyz.reference_ucs(display) - xyz.reference_ucs(fitted), axis=1)
        print("Display ΔE (mean, p99, max)", delta.mean(), np.percentile(delta, 99), delta.max())
        self.assertLess(relative.max(), .001)
        self.assertLess(delta.max(), .01)
        np.testing.assert_array_equal(actual[-len(extra)], 0.)
        self.assertGreater(actual.max(), 1.)
