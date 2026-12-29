"""Check scene-linear picking against the independent browser reference."""
from dataclasses import FrozenInstanceError
from importlib.resources import as_file, files
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import unittest

import numpy as np

from color_tools import hdr_color_picker_core as model


# Bradford-adapted AP1 coefficients from the web picker's colorimetry.
AP1 = np.array([
    [.6522375418651740, .1282361359684296, .1699822491280834],
    [.2676721801401013, .6743399888469594, .0579878310869835],
    [-.0053818157471284, .0013690601649103, 1.0930705063021120],
])


class PickerMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with as_file(files(__package__) / 'web_reference/tests/picker_reference.py') as path:
            spec = spec_from_file_location('web_picker_reference', path)
            cls.web = module_from_spec(spec)
            spec.loader.exec_module(cls.web)
        cls.cubes = {
            model.ACESCG: (AP1, 1024.),
            model.REC709_SDR: (cls.web.REC709, 1.),
            model.P3_SDR: (cls.web.P3, 1.),
            model.P3_HDR: (cls.web.P3, 1000 / 203),
            model.REC2020_HDR: (cls.web.REC2020, 1000 / 203),
        }

    def test_d65_neutral_center_and_immutable_pick(self):
        self.assertEqual(set(model.MODES), set(self.cubes))
        for mode in self.cubes:
            with self.subTest(mode=mode):
                pick = model.evaluate(self.web.REFERENCE_J, 0, 0, mode)
                self.assertTrue(pick.valid)
                np.testing.assert_allclose(pick.xyz, self.web.WHITE, rtol=0, atol=2e-12)
                np.testing.assert_allclose(pick.rgb, (1, 1, 1), rtol=0, atol=2e-12)
                np.testing.assert_allclose(pick.acescg, (1, 1, 1), rtol=0, atol=2e-12)
                with self.assertRaises(FrozenInstanceError):
                    pick.valid = False
        self.assertAlmostEqual(model.REFERENCE_WHITE_J, 100.)

    def test_cube_boundaries_and_lightness_bounds(self):
        rng = np.random.default_rng(20261225)
        for mode, (matrix, peak) in self.cubes.items():
            with self.subTest(mode=mode):
                corners = list(product((0., peak), repeat=3))
                xyz = np.vstack((corners, rng.uniform(0, peak, size=(128, 3)))) @ matrix.T
                code, encodable = model.xyz_to_code(xyz)
                self.assertTrue(encodable.all())
                self.assertTrue(model.source_valid(xyz, mode).all())
                self.assertLessEqual(code[:, 0].max(), model.j_hk_max(mode))
                np.testing.assert_allclose(model.code_to_xyz(code), xyz, atol=1e-10, rtol=1e-10)
                for edge in corners:
                    ap1 = np.linalg.solve(AP1, matrix @ edge)
                    code, valid = model.from_acescg(ap1, mode)
                    self.assertTrue(valid)
                    pick = model.evaluate(*code, mode)
                    self.assertTrue(pick.valid)
                    # The compact disk loses a little precision near highly saturated corners.
                    np.testing.assert_allclose(pick.rgb, edge, atol=5e-10 * peak, rtol=1e-10)
                for axis in range(3):
                    for outside in (-1e-4 * peak, 1.0001 * peak):
                        rgb = np.full(3, .5 * peak)
                        rgb[axis] = outside
                        self.assertFalse(model.source_valid(matrix @ rgb, mode))
        self.assertGreater(model.j_hk_max(model.ACESCG), 14090.6)

    def test_modes_change_membership_without_changing_the_color(self):
        xyz = self.web.P3 @ [.8, .001, .001]
        code, valid = model.xyz_to_code(xyz)
        self.assertTrue(valid)
        picks = {mode: model.evaluate(*code, mode) for mode in model.MODES}
        for mode, pick in picks.items():
            np.testing.assert_allclose(pick.xyz, xyz, atol=2e-12)
            self.assertEqual(pick.valid, mode != model.REC709_SDR)
            if pick.valid:
                np.testing.assert_allclose(pick.acescg, np.linalg.solve(AP1, xyz), atol=2e-12)
            else:
                self.assertTrue(np.isnan(pick.acescg).all())
        white = model.evaluate(self.web.PEAK, 0, 0, model.REC2020_HDR)
        self.assertTrue(white.valid)
        np.testing.assert_allclose(white.rgb, np.full(3, 1000 / 203), atol=2e-12)

    def test_coordinate_parity_and_round_trip(self):
        codes = np.array([
            (0., 0., 0.), (.05, 0., 0.), (12., -.4, .52), (75., 0., -.44),
            (100., .48, .19), (217.3, -.73, -.1), (4096., .4, -.32),
        ])
        xyz = np.array([self.web.code_xyz(code) for code in codes])
        np.testing.assert_allclose(model.code_to_xyz(codes), xyz, rtol=2e-11, atol=2e-12)
        restored, valid = model.xyz_to_code(model.code_to_xyz(codes))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(restored, codes, rtol=2e-10, atol=2e-10)

    def test_hue_and_raw_saturation_are_independent_of_lightness(self):
        x, y = -.3, .4
        hue, saturation = model.disk_hue_saturation(x, y)
        self.assertAlmostEqual(hue, np.arctan2(.3, .4))
        self.assertAlmostEqual(saturation, self.web.SATURATION_AXIS_SCALE / np.sqrt(3))
        codes = [(j, x, y) for j in (10, 60, 100, 200)]
        decoded, valid = model.xyz_to_code(model.code_to_xyz(codes))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(decoded[:, 1:], [code[1:] for code in codes],
                                   rtol=2e-10, atol=2e-10)

    def test_slice_orientation_and_scalar_agreement(self):
        for mode in model.MODES:
            with self.subTest(mode=mode):
                j = 77 if self.cubes[mode][1] == 1 else 150
                rgba = model.render_slice(j, 17, 13, mode)
                self.assertEqual(rgba.dtype, np.dtype('f4'))
                self.assertTrue(np.isfinite(rgba).all())
                self.assertGreater(rgba[..., 3].sum(), 0)
                self.assertFalse(rgba[0, 0].any())
                for y, x in np.ndindex(rgba.shape[:2]):
                    pick = model.evaluate(j, 2 * x / 16 - 1, 1 - 2 * y / 12, mode)
                    self.assertEqual(bool(rgba[y, x, 3]), pick.valid)
                    np.testing.assert_allclose(rgba[y, x, :3],
                                               pick.acescg if pick.valid else (0, 0, 0),
                                               rtol=6e-8, atol=1e-8)
        np.testing.assert_allclose(model.render_slice(100, 1, 1, model.ACESCG), [[[1., 1., 1., 1.]]])

    def test_invalid_dimensions_and_coordinates(self):
        for dimensions in ((0, 4), (4, 0), (-1, 4), (4097, 4097)):
            with self.assertRaises(ValueError):
                model.render_slice(100., *dimensions, model.ACESCG)
        for code in ((np.nan, 0, 0), (100, np.inf, 0), (-1, 0, 0),
                     (100, 1, 0), (0, 0, -1), (100, .8, .8)):
            self.assertFalse(model.evaluate(*code, model.ACESCG).valid)
        self.assertFalse(model.render_slice(np.nan, 4, 4, model.ACESCG).any())


if __name__ == '__main__':
    unittest.main()
