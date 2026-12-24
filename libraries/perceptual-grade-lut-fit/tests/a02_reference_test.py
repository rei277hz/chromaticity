"""Public grades share equations, settings and numerical limits with the fitter."""
from dataclasses import asdict, FrozenInstanceError
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    a02_reference as ref, a02_spec as spec, ap1_guard, chart, f9_model, linear,
)


class PublicReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures = json.loads(Path(os.environ["A02_FIXTURES"]).read_text())
        cls.cases = {case["name"]: case for case in cls.fixtures["cases"]}
        cls.edits = cls.cases["mixed"]["controls"]
        cls.samples = np.asarray(cls.cases["mixed"]["xyz"])

    def test_model_and_native_mapping(self):
        self.assertEqual(ref.CODE, self.fixtures["model"])
        self.assertEqual(ref.ROUNDTRIP_TOLERANCE, 2.e-8)
        self.assertEqual(ref.DESIGN.order, "XTBNSCE")
        np.testing.assert_allclose(ref.DESIGN.locations, spec.LOCATIONS, rtol=1.e-14)
        self.assertEqual(asdict(ref.Settings()), spec.DEFAULTS)
        with self.assertRaises(FrozenInstanceError):
            ref.Settings().exposure = 1.
        np.testing.assert_array_equal(ref.parameters(), ref.DESIGN.reset)
        for controls in [spec.DEFAULTS, self.cases["output_ap1"]["controls"]]:
            theta = ref.parameters(ref.Settings(**controls))
            decoded = ref.slider_values(theta)
            self.assertEqual(set(decoded), set(spec.DEFAULTS))
            for name, value in controls.items():
                self.assertAlmostEqual(decoded[name], value, places=12, msg=name)

    def test_all_fixture_paths(self):
        self.assertEqual({c["gamut"] for c in self.cases.values()}, {None, *ap1_guard.GAMUTS})
        self.assertTrue(any(c["inverse"] for c in self.cases.values()))
        for case in self.cases.values():
            with self.subTest(case=case["name"]):
                controls = case["controls"]
                self.assertEqual(controls.keys(), spec.DEFAULTS.keys())
                actual = ref.evaluate_xyz(case["xyz"], controls,
                                          inverse=case["inverse"], gamut=case["gamut"])
                np.testing.assert_allclose(actual, case["expected_xyz"], atol=1.e-12, rtol=1.e-12)
        np.testing.assert_allclose(self.cases["inverse"]["expected_xyz"], self.samples,
                                   atol=ref.ROUNDTRIP_TOLERANCE, rtol=ref.ROUNDTRIP_TOLERANCE)

    def test_direct_fitter_parity(self):
        scene = self.samples @ linear.XYZ_D65_TO_AP1.T
        for display in (False, True):
            grade = f9_model.grade(ref.parameters(self.edits), scene,
                                   design=ref.DESIGN, display=display)
            actual = ref.evaluate_ap1(scene, self.edits, gamut="ap1" if display else None)
            np.testing.assert_allclose(actual, grade, atol=1.e-11, rtol=1.e-11)

    def test_stages_compose_and_reverse(self):
        xyz = ref.evaluate_stage("linear", self.samples, self.edits)
        recovered = ref.evaluate_stage("linear", xyz, self.edits, inverse=True)
        np.testing.assert_allclose(recovered, self.samples, atol=1.e-12)
        opened = np.asarray(chart.enter(xyz @ linear.XYZ_D65_TO_AP1.T))
        for stage in spec.ORDER[1:]:
            with self.subTest(stage=stage):
                mapped = ref.evaluate_stage(stage, opened, self.edits)
                original = ref.evaluate_stage(stage, mapped, self.edits, inverse=True)
                np.testing.assert_allclose(original, opened, atol=1.e-9, rtol=1.e-9)
                opened = mapped
        graded = np.asarray(ap1_guard.decode(chart.close(opened))) @ linear.AP1_TO_XYZ_D65.T
        np.testing.assert_allclose(graded, ref.evaluate_xyz(self.samples, self.edits), atol=1.e-10)
        for gamut in ap1_guard.GAMUTS:
            settings = self.cases["output_" + gamut]["controls"]
            result = ref.evaluate_stage("output", graded, settings, gamut=gamut)
            np.testing.assert_allclose(result, ref.evaluate_xyz(self.samples, settings, gamut=gamut),
                                       atol=1.e-10)

    def test_rgb_and_stack(self):
        directions = ["forward", "inverse"]
        grades = [self.edits, {"exposure": 1.}]
        graded = ref.evaluate_stack(self.samples, grades, directions)
        np.testing.assert_allclose(graded, .5 * ref.evaluate_xyz(self.samples, self.edits), atol=1.e-10)
        recovered = ref.evaluate_stack(graded, grades, directions, inverse=True)
        np.testing.assert_allclose(recovered, self.samples, atol=ref.ROUNDTRIP_TOLERANCE)
        for gamut, space in ap1_guard.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            rgb = (self.samples @ matrix.T).reshape(3, 3, 3)
            actual = ref.evaluate_stack(rgb, grades, directions, space=space)
            self.assertEqual(actual.shape, rgb.shape)
            np.testing.assert_allclose(actual.reshape(-1, 3), graded @ matrix.T, atol=1.e-10)

    def test_output_after_inverse_entry(self):
        settings = dict(exposure=1., output_shared_limit=1.7, output_cyan_threshold=.46)
        grades, directions = [self.edits, settings], ["forward", "inverse"]
        opened = ref.evaluate_stack(self.samples, grades, directions)
        for gamut, space in ap1_guard.GAMUTS.items():
            matrix = ap1_guard.gamut_matrix(gamut)
            expected = ref.evaluate_stage("output", opened, settings, gamut=gamut)
            actual = ref.evaluate_stack(self.samples @ matrix.T, grades, directions,
                                        space=space, gamut=gamut)
            np.testing.assert_allclose(actual, expected @ matrix.T, atol=1.e-10)
            with self.assertRaisesRegex(ValueError, "no unique inverse"):
                ref.evaluate_stack(actual, grades, directions, space=space, gamut=gamut, inverse=True)

    def test_domains(self):
        for bad in ({"ui_exposure": 0.}, {"exposure": 7.}, {"source_x": np.nan},
                    {"input_shadows_ev": 4., "input_midtones_ev": -4.},
                    {"saturation_knee": .95, "compression_slope": 1.},
                    {"warp_radial_hue_offset_red": 80.}, {"warp_radial_hue_offset_red": 60.}):
            with self.subTest(settings=bad), self.assertRaises(ValueError):
                ref.parameters(bad)
        with self.assertRaisesRegex(ValueError, "no unique inverse"):
            ref.evaluate_xyz(self.samples, gamut="ap1", inverse=True)
        with self.assertRaisesRegex(ValueError, "Singular"):
            ref.evaluate_xyz(self.samples, {"cr_spread": -100.}, inverse=True)
        with self.assertRaisesRegex(ValueError, "inverse domain"):
            ref.evaluate_stage("compression", [[90., 35., 0.]],
                               dict(saturation_knee=0., sqrt_chroma_compression_strength=2.), inverse=True)
        with self.assertRaises(ValueError):
            ref.evaluate_xyz([1., 2., np.inf])
        with self.assertRaises(ValueError):
            ref.evaluate_stack(self.samples, [{}], ["backward"])
        with self.assertRaises(ValueError):
            ref.evaluate_stage("missing", self.samples)

    def test_json_cli(self):
        request = dict(values=[1., 2., 3.], controls={"exposure": -1.}, space="ACEScg")
        with patch("sys.stdin", io.StringIO(json.dumps(request))), patch("sys.stdout", io.StringIO()) as out:
            ref.main()
        result = json.loads(out.getvalue())
        self.assertEqual(result["model"], ref.CODE)
        np.testing.assert_allclose(result["values"], [.5, 1., 1.5], atol=1.e-12)
        with patch("sys.stdin", io.StringIO("{}")), patch("sys.stderr", io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                ref.main()
        self.assertIn("error", json.loads(err.getvalue()))
