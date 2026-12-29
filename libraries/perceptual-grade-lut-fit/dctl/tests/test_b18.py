"""Compare the standalone B18 DCTL with the T17 fitter and analytic shoulders."""
from collections import Counter
import re
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import b16_model, b18_model
from pg_dctl_tools import b15_spec
from tests.support import b15_reference as ref, oracle
from tests.support.b15_reference import ui
from tests.support.dctl import LOCALES, body, entry


DESIGNS = (b16_model.design("original"), *(b18_model.design(key) for key in b18_model.ARMS))
FIT = jax.jit(b18_model.grade, static_argnames=("design", "display"))


class B18InterfaceTests(unittest.TestCase):
    def test_localized_controls_and_slider_budget(self):
        expected = b15_spec.ORIGINAL.controls("b18")
        names = ["ui_mode", *("ui_" + c["name"] for c in expected), "ui_tone_curve_overlay"]
        names.insert(names.index("ui_compression_strength"), "ui_compression_model")
        labels = {
            "en": ["B16 Original", "Power", "Pivot", "Tail", "Full Strength", "Bypass"],
            "zh_HANS": ["B16 原始", "幂次", "枢轴", "尾部", "全强度", "旁路"],
        }
        for locale in LOCALES:
            source, rows = oracle.source(locale), oracle.ui(locale)
            self.assertIn("B18-T17", source.splitlines()[0])
            self.assertNotIn("#include", source)
            self.assertEqual(body(source), body(oracle.source()))
            self.assertEqual(entry(source), entry(oracle.source()))
            self.assertEqual([r["name"] for r in rows], names)
            self.assertCountEqual(re.findall(r"\bui_\w+", entry(source)), names)
            self.assertEqual(Counter(r["type"] for r in rows), {
                "DCTLUI_COMBO_BOX": 2, "DCTLUI_SLIDER_FLOAT": 64, "DCTLUI_CHECK_BOX": 2,
            })
            self.assertEqual(set(names[1:61]), set(ref.mixed()))
            self.assertEqual(rows[0]["options"][0], ["PG_OPEN_FORWARD", "PG_OPEN_INVERSE",
                                                     "PG_FORWARD_AP1", "PG_FORWARD_REC2020", "PG_FORWARD_REC709"])
            picker = rows[61]
            self.assertEqual(picker["options"][1], labels[locale])
            self.assertEqual(picker["options"][0], oracle.ui()[61]["options"][0])
            self.assertEqual([r["default"] for r in (rows[0], picker, *rows[-2:])], [0.] * 4)
            for item, spec in zip(rows[1:61] + rows[62:-1], expected, strict=True):
                self.assertEqual(np.float32(item["default"]), np.float32(spec["default"]))
                if item["type"] == "DCTLUI_SLIDER_FLOAT":
                    for field in ("min", "max", "step"):
                        self.assertEqual(np.float32(item[field]), np.float32(spec[field]))
            self.assertEqual(re.findall(r'^DEFINE_UI_TOOLTIP\(([^,]+), ".+"\)$', source, re.M),
                             [r["label"] for r in rows])


def expected_usage(u, knee, shape, model, strength):
    """Direct curve in relative chroma before moving along the Density path."""
    x = np.maximum(0., u - knee) / (1. - knee)
    if model == 1:
        p = .5 * np.exp2(2. * shape)
        y = x / (1. + x**p)**(1. / p)
    elif model == 2:
        y = x / (1. + 2. * x**(.5 + .25 * shape) + x)
    else:
        if model == 3:
            x += (.75 * shape - .15 * shape**2) * np.maximum(0., x - 1.)**3 / np.maximum(1., x)**2
        y = x / (1. + np.sqrt(x))**2
    target = np.where(u > knee, knee + (1. - knee) * y, u)
    return u + strength * (target - u)


class B18NumericalTests(unittest.TestCase):
    def assert_xyz_close(self, actual, expected):
        self.assertTrue(np.isfinite(expected).all())
        self.assertTrue(np.isfinite(actual).all())
        ratio = np.max(np.abs(actual - expected), axis=-1) / ref.tolerance(expected)
        i = int(np.argmax(ratio))
        self.assertLessEqual(ratio[i], 1., (i, actual[i], expected[i]))

    def test_full_grade_and_all_six_picker_entries_match_lut_fit(self):
        grade = ref.mixed()
        axis = np.linspace(0., 1., 6)
        rgb = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
        xyz = np.vstack([rgb * gain for gain in (.01, 1., 10.)]) @ ref.REC709.T
        samples = np.vstack([xyz, ref.polar(75., [55., 125., 290.], 32.)]).astype("f4")
        scene = samples @ ref.linear.XYZ_D65_TO_AP1.T
        for model, design in enumerate(DESIGNS):
            with self.subTest(variant=design.key):
                edit = grade | ui(mode=2, compression_model=model, compression_strength=.375,
                                  compression_knee=.5, compression_shape=-.75, compression_density=.625)
                theta = ref.parameters(grade)
                theta[b18_model.OUTPUT] = design.reset[b18_model.OUTPUT]
                active = design.mask("aces")
                for i in b18_model.OUTPUT:
                    if active[i]:
                        theta[i] = edit["ui_" + design.names()[i]]
                rendered = FIT(theta, scene, design=design, display=True)
                expected = np.asarray(rendered) @ ref.linear.AP1_TO_XYZ_D65.T
                self.assert_xyz_close(oracle.run(samples, edit), expected)

    def test_signed_rays_in_each_gamut_follow_blended_chroma_and_density(self):
        j = np.array([-120., -15., .01, 12., 75., 110., 500.])[:, None, None]
        hue = np.array([32., 118., 255., 359.])[:, None]
        u = np.array([.35, .65, .8, 1., 1.5, 3.])
        anchor = ref.DESIGN.locations[5]
        height = np.abs(j)
        axis = np.where(height < anchor, 2. * anchor - anchor**2 / height, height)
        for mode, gamut in ref.GAMUTS.items():
            capacity = ref.b16_capacity.capacity(hue, j, gamut)
            samples = ref.polar(j, u * capacity, hue)
            for model in range(4):
                for knee, strength, shape, density in (
                    (0., 1., -1., 1.), (.65, .375, 1., -1.), (.65, .75, -.5, .5),
                    (.99999, 1., 1., -1.), (.99999, .25, -1., 1.),
                ):
                    edit = ui(mode=mode, compression_model=model, compression_knee=knee,
                              compression_strength=strength, compression_shape=shape,
                              compression_density=density)
                    with self.subTest(gamut=gamut, model=model, knee=knee, strength=strength, shape=shape):
                        v = expected_usage(u, knee, shape, model, strength)
                        shift = axis + .9 * density / max(.45, knee) * (v - u) * capacity
                        level = np.sign(j) * np.where(shift >= anchor, shift,
                                                      anchor**2 / (anchor + np.maximum(anchor - shift, 0.)))
                        radius = v * ref.b16_capacity.capacity(hue, level, gamut)
                        self.assert_xyz_close(oracle.run(samples, edit), ref.polar(level, radius, hue))

    def test_shape_reset_full_strength_and_bypass(self):
        for mode, gamut in ref.GAMUTS.items():
            capacity = ref.b16_capacity.capacity(32., 75., gamut)
            samples = ref.polar(75., capacity * np.array([.25, .8, 1., 1.5, 4.]), 32.).astype("f4")
            edit = ui(mode=mode, compression_strength=.375, compression_density=.5)
            original = oracle.run(samples, edit)
            full = oracle.run(samples, edit | ui(compression_strength=1.))
            self.assertGreater(np.max(abs(full - original)), .001)
            self.assertGreater(np.max(abs(original - samples)), .001)
            for model in range(4):
                with self.subTest(mode=mode, model=model):
                    picked = edit | ui(compression_model=model)
                    np.testing.assert_array_equal(oracle.run(samples, picked), original)
                    zero = picked | ui(compression_strength=0., compression_shape=-1.)
                    np.testing.assert_array_equal(oracle.run(samples, zero).view("u4"), samples.view("u4"))
            for strength in (0., .375, 1.):
                controls = edit | ui(compression_strength=strength, compression_shape=1.)
                np.testing.assert_array_equal(oracle.run(samples, controls | ui(compression_model=4)), full)
                off = oracle.run(samples, controls | ui(compression_model=5))
                np.testing.assert_array_equal(off.view("u4"), samples.view("u4"))

    def test_clipping_follows_the_selected_shoulder_even_at_bypass(self):
        for mode, gamut in ref.GAMUTS.items():
            matrix = ref.ap1_guard.gamut_matrix(gamut)
            # The display's 1024 ceiling is not a limit on scene light.
            samples = np.vstack([ref.polar(75., [35., 120., 285.], 32.), 2048. * ref.WHITE])
            for model in (1, 2, 3, 5):
                edit = ui(mode=mode, compression_model=model, compression_strength=.25,
                          compression_shape=.5, compression_density=.25)
                signed = oracle.run(samples, edit) @ matrix.T
                self.assertLess(np.min(signed), 0.)
                clamped = oracle.run(samples, edit | ui(clip_negative=1)) @ matrix.T
                np.testing.assert_allclose(clamped, np.maximum(signed, 0.), rtol=1.e-5, atol=5.e-6)

    def test_output_parameters_ignored_in_open_modes_and_checked_in_forward_modes(self):
        samples = np.array([[.3, .12, .05], [.1, .7, .65], [0., 0., 0.]], dtype="f4")
        error = np.tile(ref.REC709 @ [1., 0., 1.], (len(samples), 1))
        invalid = (ui(compression_model=-1), ui(compression_model=6),
                   ui(compression_strength=-.1), ui(compression_strength=1.01),
                   ui(compression_strength=np.nan), ui(compression_shape=np.nan),
                   ui(compression_shape=1.1), ui(compression_knee=1.),
                   ui(compression_density=-1.01), ui(clip_negative=2))
        for mode in (0, 1):
            edit = ref.mixed() | ui(mode=mode)
            baseline = oracle.run(samples, edit)
            for extra in (*invalid, ui(compression_model=4, clip_negative=1)):
                np.testing.assert_array_equal(oracle.run(samples, edit | extra), baseline)
        for mode in ref.GAMUTS:
            for extra in invalid:
                with self.subTest(mode=mode, controls=extra):
                    np.testing.assert_allclose(oracle.run(samples, ui(mode=mode) | extra), error, rtol=1.e-6)
