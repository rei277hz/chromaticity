"""The standard and study evaluators share open settings but calculate compression independently."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    pg012_chart as chart, pg012_fit as fit, pg013_reference as previous, pg014_fixtures as fixtures,
    pg014_model as model, pg014_reference as ref, pg014_spec as spec,
)
from color_tools.perceptual_grade_lut_fit.pg013_repair import model as study


GAMUTS = ("ap1", "rec2020", "rec709")
PIXELS = np.array([[0., 0., 0.], [.18, .18, .18], [1., -.1, .05], [-.1, -.2, -.3], [3., .3, 6.]])


class ReferenceTests(unittest.TestCase):
    def test_physical_controls_and_fitter_coordinates(self):
        d = ref.DESIGN
        self.assertEqual(ref.CODE, "PG 0.1.4")
        self.assertEqual(d.key, ref.CODE)
        self.assertEqual(set(ref._INDEX), set(spec.CONTROL_NAMES))
        self.assertEqual(spec.OUTPUT_NAMES, ("protection", "compression_reach", "compression_density"))
        self.assertEqual([spec.DEFAULTS[k] for k in spec.OUTPUT_NAMES], [.85, 1., 0.])
        self.assertEqual(spec.controls()[:60], previous.spec.controls()[:60])
        self.assertEqual(d.positions, previous.DESIGN.positions)
        self.assertEqual(model.calibration_sha256(), previous.model.calibration_sha256())
        self.assertEqual(fit.reference(d), ref)
        for name in ("compression_strength", "compression_knee"):
            with self.assertRaises(ValueError):
                ref.parameters({name: .5})
        for name, value in (("protection", 1.), ("compression_reach", -.01), ("compression_density", -.61)):
            with self.assertRaises(ValueError):
                ref.parameters({name: value})
        mask = d.mask("aces")
        np.testing.assert_allclose(model.decode(d.origin, mask, d)[mask], ref.parameters()[mask], atol=1.e-10)
        for k in (0., .85, .99):
            for s in (0., .001, .5, .999, 1.):
                output = dict(protection=k, compression_reach=s, compression_density=-.6)
                theta = ref.parameters(output)
                z = d.origin.copy()
                z[model.PROTECTION], z[model.COEFFICIENT], z[model.DENSITY] = k/.99, model.coefficient(k, s), 0.
                decoded = fit.Objective((1., 1., 1.)).decode(z, mask, d)
                np.testing.assert_allclose(decoded[mask], theta[mask], atol=1.e-10)
                values = ref.slider_values(decoded)
                np.testing.assert_allclose(chart.parameters(d, values)[mask], theta[mask], atol=1.e-10)
                for name, value in output.items():
                    self.assertAlmostEqual(values[name], value, places=11)
        self.assertIsNone(model.controls(d, ref.parameters(), "xyz")["output"])
        old = fit.provenance(previous.DESIGN, {"mode": "aces"}, (1., 1., 1.))
        new = fit.provenance(d, {"mode": "aces"}, (1., 1., 1.))
        self.assertEqual(new["format_version"], 9)
        self.assertEqual(new["compression_coordinate"], "coefficient")
        with self.assertRaisesRegex(ValueError, "changed"):
            fit.winner(d, "aces", {"provenance": old}, new)

    def test_open_grade_stack_and_fitted_display(self):
        edit = fixtures.mixed()
        opened = previous.evaluate_ap1(PIXELS, edit)
        np.testing.assert_array_equal(ref.evaluate_ap1(PIXELS, edit | fixtures.OUTPUT), opened)
        np.testing.assert_allclose(ref.evaluate_ap1(opened, edit, inverse=True), PIXELS, atol=2.e-8)
        with self.assertRaisesRegex(ValueError, "forward only"):
            ref.evaluate_ap1(opened, edit, gamut="rec709", inverse=True)
        arm = study.evaluator(study.P12)
        for gamut in GAMUTS:
            default = arm.evaluate_ap1(PIXELS, edit | {"protection": .85}, gamut=gamut)
            np.testing.assert_allclose(ref.evaluate_ap1(PIXELS, edit, gamut=gamut), default, atol=1.e-11)
            controls = edit | fixtures.OUTPUT
            expected = arm.evaluate_ap1(PIXELS, controls, gamut=gamut)
            fitted = model.grade(ref.parameters(controls), PIXELS, design=ref.DESIGN, display=True, gamut=gamut)
            np.testing.assert_allclose(fitted, expected, atol=1.e-11)
            replay = chart.evaluate_ap1(ref.DESIGN, PIXELS, controls, gamut=gamut)
            np.testing.assert_allclose(replay, expected, atol=1.e-11)
            stack = ref.evaluate_stack(PIXELS, [edit, {}], space="ACEScg", gamut=gamut, output=fixtures.OUTPUT)
            np.testing.assert_allclose(stack, expected, atol=1.e-11)
            off = ref.evaluate_stack(PIXELS, [], space="ACEScg", gamut=gamut, output={"compression_reach": 0.})
            np.testing.assert_array_equal(off, PIXELS)
        request = ref.request(PIXELS, grades=[], space="ACEScg", gamut="ap1", output={"compression_reach": 0.},
                              clip_negative=True)
        self.assertEqual(request["model"], ref.CODE)
        np.testing.assert_allclose(request["values"], np.maximum(PIXELS, 0.), atol=1.e-12)

    def test_independent_review_law_and_signed_rays(self):
        j, h, r = np.meshgrid([-60., .0001, 40., 100., spec.neutral(10000.)],
                              [0., 32., 145., 268., 359.], [0., .65, .85, 1., 1.2, 3., 20.])
        unit = np.stack((np.cos(np.deg2rad(h)), np.sin(np.deg2rad(h))), axis=-1)
        for gamut in GAMUTS:
            ab = (model.capacity(h, j, gamut)*r)[..., None] * unit
            points = np.concatenate((j[..., None], ab), axis=-1)
            for k, s in ((0., .01), (.8, 1.), (study.MATCHED_12, 1.), (.85, .5), (.85, 1.), (.99, 1.)):
                for density in (-.6, 0., 1.):
                    expected = study.compress(points, k, density, s, gamut, power=1.2)
                    actual = np.asarray(model.compress(points, k, density, s, gamut))
                    np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-11)
                    np.testing.assert_array_equal(np.sign(actual[..., 0]), np.sign(j))
                    cross = actual[..., 1] * unit[..., 1] - actual[..., 2] * unit[..., 0]
                    np.testing.assert_allclose(cross, 0., atol=1.e-11)
                    np.testing.assert_array_equal(actual[r <= k], points[r <= k])
            zero = np.array([[0., 15., 2.], [0., 0., 0.]])
            np.testing.assert_array_equal(model.compress(zero, .85, -.6, 0., gamut), zero)
            for s in (.001, .5, 1.):
                np.testing.assert_array_equal(model.compress(zero, .85, -.6, s, gamut), zero * 0.)

    def test_reach_and_gradients(self):
        r = jnp.array([0., .4, .85, .99, 1., 1.2, 5., 1.e12])
        np.testing.assert_array_equal(model.shoulder(r, 1., .85, 0.), r)
        partial = model.shoulder(r, 1., .85, model.coefficient(.85, .5))
        self.assertAlmostEqual(float(partial[5]), 1.)
        self.assertGreater(float(partial[6]), 1.)
        full = model.shoulder(r, 1., .85, 1.)
        self.assertAlmostEqual(float(full[4]), .85 + .15*2.**(-1./1.2))
        self.assertAlmostEqual(float(full[-1]), 1.)
        self.assertTrue(np.all(np.diff(full) > 0.))
        # Both endpoints must offer a useful one-sided derivative in fit coordinates.
        for a in (0., .5, 1.):
            derivative = jax.grad(lambda x: model.shoulder(1., 1., .85, x))(a)
            self.assertAlmostEqual(float(derivative), -.15/1.2*(1.+a)**(-1.-1./1.2))
        points = jnp.array([[0., 0., 0.], [0., 30., -4.], [-30., -80., 30.], [50., 0., 0.],
                            [100., 200., -10.]])
        grad = jax.jit(jax.grad(lambda *args: jnp.sum(model.compress_coefficient(*args)), argnums=(0, 1, 2, 3)))
        for a in (0., .5, 1.):
            for k in (0., .85, .99):
                self.assertTrue(all(np.isfinite(v).all() for v in grad(points, k, -.6, a)))
