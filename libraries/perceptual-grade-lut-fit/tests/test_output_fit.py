"""Fitter parity with the generated Output DCTL and independent NumPy replay."""
import unittest

import numpy as np
from tests.support import cone_reference as cone, dctl_reference, oracle as host

from color_tools.perceptual_grade_lut_fit import ap1_guard, linear, stages


class OutputFitTests(unittest.TestCase):
    def test_horizontal_limit_and_signed_bypass_match_float32_host(self):
        levels = np.array([0., -23., 2., 7., 33., 57., 96., 128., 330., 800., 1080., 1120.])
        hue = np.deg2rad(np.arange(len(levels)) * 73.)
        radii = abs(levels) * np.array([0., 2., 3., .17, 1.5, .7, 3., 1.1, .9, .5, .28, .12])
        wire = cone.response(levels, radii * np.cos(hue), radii * np.sin(hue)).astype("f4")
        state = cone.appearance(wire)
        physical = np.column_stack((state.ja, state.q[:, 1:]))
        for index, gamut in enumerate(("ap1", "rec2020", "rec709")):
            for limit in (False, True):
                with self.subTest(gamut=gamut, limit=limit):
                    chart = np.asarray(stages.output(physical, limit_to_gamut=limit, gamut=gamut))
                    replay = stages.reference_output(physical, limit_to_gamut=limit, gamut=gamut)
                    np.testing.assert_allclose(chart, replay, rtol=1e-10, atol=1e-10)
                    if limit:
                        np.testing.assert_array_equal(chart[:, 0], np.clip(physical[:, 0], 0., ap1_guard._WHITE_J))
                        cross = physical[:, 1] * chart[:, 2] - physical[:, 2] * chart[:, 1]
                        np.testing.assert_allclose(cross, 0., atol=1e-10)
                    else:
                        np.testing.assert_array_equal(chart, physical)
                    expected = np.asarray(ap1_guard.decode(chart)) @ linear.AP1_TO_XYZ_D65.T
                    controls = dict(limitToGamut=int(limit), outputGamut=index)
                    error = np.max(abs(host.run("output", wire, controls) - expected), axis=1)
                    self.assertLessEqual(np.max(error / dctl_reference.tolerance(expected)), 1.)

    def test_invalid_output_settings(self):
        for output in (stages.output, stages.reference_output):
            for options in (dict(gamut="unknown"), dict(limit_to_gamut=2)):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    output(np.zeros((1, 3)), **options)

    def test_compression_controls_match_float32_host_and_replay(self):
        levels = np.array([7., 33., 57., 96., 128., 330., 800., 1080.])
        hue = np.deg2rad(np.arange(len(levels)) * 53.)
        radii = abs(levels) * np.array([.8, 1.5, .7, 3., 1.1, .9, .5, .28])
        wire = cone.response(levels, radii * np.cos(hue), radii * np.sin(hue)).astype("f4")
        state = cone.appearance(wire)
        physical = np.column_stack((state.ja, state.q[:, 1:]))
        settings = np.array([.57, .69, .81, 1.65, 1.4, 1.25, 1.7])
        dctl = dict(limitToGamut=1, cyanThreshold=settings[0],
                    magentaThreshold=settings[1], yellowThreshold=settings[2],
                    cyanLimit=settings[3], magentaLimit=settings[4],
                    yellowLimit=settings[5], rollOff=settings[6])
        for index, gamut in enumerate(("ap1", "rec2020", "rec709")):
            with self.subTest(gamut=gamut):
                chart = stages.output(physical, settings, gamut=gamut)
                replay = stages.reference_output(physical, settings, gamut=gamut)
                np.testing.assert_allclose(chart, replay, rtol=1e-10, atol=1e-10)
                expected = np.asarray(ap1_guard.decode(chart)) @ linear.AP1_TO_XYZ_D65.T
                controls = {**dctl, "outputGamut": index}
                error = np.max(abs(host.run("output", wire, controls) - expected), axis=1)
                self.assertLessEqual(np.max(error / dctl_reference.tolerance(expected)), 1.)
