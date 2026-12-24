"""Adjacent split steps recover the original model and share its settings."""
import json
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_interleave as study, alt_model as original, alt_orders, alt_output_checks, control_appearance as appearance,
    control_model, control_protection, control_toning_search, full,
)


_SCENE = np.asarray([[0., 0., 0.], [.5, .1, .02], [-.08, .1, .4], [.18, .18, .18], [.01, .02, .08], [4., 5., 2.]])
_SIGNED = jnp.asarray([[0., 0., 0.], [0., 13., -2.], [10., 0., 0.], [.001, -15., 1.], [-10., -8., -5.],
                       [-180., 220., 15.], [50., .001, .03], [65., 50., 0.], [100., 60., -90.], [400., 5., 15.]])


def settings():
    theta = study.BASELINE.reset.copy()
    anchors = theta[full.WARP][:-1].reshape(6, 5)
    anchors[:, 0] = [-.5, .2, 0., -.3, .12, .5]
    anchors[:, 1] = [-95., 110., 45., -53., 150., 16.]
    anchors[:, 2] = [3., -11., 8., 18., -4., 7.]
    anchors[:, 3] = [1., -.1, -.8, .7, -1., -.75]
    theta[9:11] = [.25, 4.]
    theta[appearance.FIXED.landmarks.colors] = np.arange(10).reshape(5, 2) - 4.
    theta[list(appearance.APPEARANCE_INDICES)] = [2.8, .4, 8., .6, .35]
    theta[appearance.FOLLOW] = -.44
    return jnp.asarray(theta)


def run(order, theta, points):
    for step in order:
        points = study.advance(step, theta, points)
    return points


class InterleaveTest(unittest.TestCase):
    def test_catalog_and_accounting(self):
        for order in alt_orders.catalog():
            self.assertEqual(study.Design(order).fields(), original.Design(order=order).fields())
        self.assertEqual(study.BASELINE.key, "reference")
        for order in ("eXTBNAe", "HTBPCLRUSE", "dnHTBsCdnEs", "DHTBNSCE", "WLTBUA"):
            d = study.Design(order)
            self.assertEqual(study.Design.read(d.fields()), d)
            self.assertEqual(d.names(), original.BASELINE.names())
            for mode in ("xyz", "aces"):
                np.testing.assert_array_equal(d.mask(mode), original.BASELINE.mask(mode))
                jobs = control_toning_search.tasks([d], mode, starts=8)
                expected = control_toning_search.tasks([original.BASELINE], mode, starts=8)
                for (_, _, z), (_, _, old) in zip(jobs, expected, strict=True):
                    np.testing.assert_array_equal(z, old)
        for order in ("eXTBNA", "XeeETBNA", "WLTBNA", "PRHTBNSA", "WTTBNA", "XTBNEcs", "WBTnnNA", "WBTnnAo",
                      "HRTBPNUSEC"):
            with self.assertRaises(ValueError):
                study.Design(order)

    def test_adjacent_composition(self):
        theta = settings()
        pairs = {"E": ("ee",), "D": ("dd", "PR", "RP"), "N": ("nn", "LU", "UL"), "S": ("ss",), "C": ("cc",)}
        for token, codes in pairs.items():
            original_pass = original.advance(token, theta, _SIGNED, original.BASELINE)
            for pair in codes:
                with self.subTest(split=pair):
                    np.testing.assert_allclose(run(pair, theta, _SIGNED), original_pass, atol=1.e-10, rtol=1.e-11)
                    if pair.islower():
                        first = study.advance(pair[0], theta, _SIGNED, share=.27)
                        out = study.advance(pair[1], theta, first, share=.73)
                        np.testing.assert_allclose(out, original_pass, atol=1.e-10, rtol=1.e-11)
        # Density changes C/|J_A| at fixed H–K, while Tone and Follow
        # depend only on H–K and scale that ratio by a common factor.
        np.testing.assert_allclose(run("dTd", theta, _SIGNED), run("DT", theta, _SIGNED), atol=1.e-10)
        for codes, other in (("eTe", "TE"), ("PNR", "DN"), ("LHU", "NH"), ("cNc", "CN"), ("sCs", "SC")):
            self.assertFalse(np.allclose(run(codes, theta, _SIGNED), run(other, theta, _SIGNED)), codes)

    def test_order_landmarks(self):
        from color_tools.perceptual_grade_lut_fit import alt_order_knots

        peak = study.control_landmarks.PEAK
        locations = (*control_protection.TONE, *control_protection.TONING, 42., 65., peak, peak, .35, .6)
        d = study.Design("PHTBCLSRUE", locations)
        self.assertEqual(study.Design.read(json.loads(json.dumps(d.fields()))), d)
        self.assertNotIn("locations", study.BASELINE.fields())
        with self.assertRaises(ValueError):
            study.Design(d.order, locations[::-1])
        layout = control_protection.Design("current", 42., "continuous", locations[:2], locations[2:5])
        np.testing.assert_array_equal(d.reset[9:11], layout.reset[9:11])
        np.testing.assert_array_equal(d.origin[9:11], layout.origin[9:11])
        np.testing.assert_allclose(study.decode(d.origin, d.mask("xyz"), d), d.reset, atol=1.e-11)
        for mode in ("xyz", "aces"):
            for draw in control_toning_search.study.prior.initial_points(mode, count=8):
                z = d.start(mode, draw)
                expected = study.BASELINE.start(mode, draw)
                mapped = layout.start(mode, draw)
                expected[9:11], expected[study._PAIR] = mapped[9:11], mapped[study._PAIR]
                np.testing.assert_allclose(z, expected, atol=1.e-12)
        theta = settings()
        before = study.render(theta, _SCENE, mode="xyz", design=study.Design(d.order))
        actual = study.render(theta, _SCENE, mode="xyz", design=d)
        dynamic = study.render(theta, _SCENE, mode="xyz", design=study.Design(d.order),
                               knots=alt_order_knots.knots(locations))
        self.assertFalse(np.allclose(actual, before))
        np.testing.assert_allclose(actual, dynamic, atol=1.e-9)
        screens = study.screen(d, theta, _SCENE, "xyz", np.ones(len(_SCENE)))
        self.assertEqual(screens["black"]["endpoint"], 65.)
        self.assertEqual(screens["black"]["negative_fraction"], .6)
        self.assertEqual(list(screens), ["primary_density", "hue", "tone", "follow", "black", "compression",
                                         "lower_toning", "saturation", "midpoint_density", "upper_toning", "exposure"])
        self.assertTrue(all(s["passed"] for s in screens.values()), screens)

    def test_signed_black_joins(self):
        from color_tools.perceptual_grade_lut_fit import alt_black, alt_order_knots as laws

        peak = study.control_landmarks.PEAK
        base = (*control_protection.TONE, *control_protection.TONING, 65., 56., peak, peak)
        theta = settings().at[alt_black.LEVEL].set(alt_black.maximum(laws.BLACK, alt_black.DEFAULT, .5))
        for q in (.25, .5, .75):
            for r in (.25, .5, .75):
                knots = laws.knots((*base, q, r))
                effective = laws.settings(theta, knots)
                moved = laws.black(effective, _SIGNED, knots)
                original = alt_black.apply(laws.BLACK, effective, _SIGNED)
                check = laws.check_black(effective, _SIGNED, knots)
                self.assertTrue(check["passed"], check)
                self.assertEqual(check["negative_support"], 1)
                self.assertAlmostEqual(check["min_slope"], .1)
                np.testing.assert_allclose(moved[_SIGNED[:, 0] >= 0.], original[_SIGNED[:, 0] >= 0.])
                if r == .5:
                    np.testing.assert_allclose(moved, original, atol=1.e-12)
                else:
                    self.assertFalse(np.allclose(moved, original))
                derivative = jax.grad(lambda u: laws._black(effective, -10., u))(r)
                self.assertTrue(np.isfinite(derivative) and derivative != 0.)

    def test_fitted_pipeline_and_gradients(self):
        theta = settings()
        for mode in ("xyz", "aces"):
            for order, normal in (("WTBNA", "WTBNA"), ("HddTeeBnnsscc", "HDTEBNA"), ("PRHTBLUSCE", "XTBNAE")):
                actual = study.render(theta, _SCENE, mode=mode, design=study.Design(order))
                expected = original.render(theta, _SCENE, mode=mode, design=original.Design(order=normal))
                np.testing.assert_allclose(actual, expected, atol=1.e-9, rtol=1.e-10)
        d = study.Design("ePRHTBcnsncse")

        def loss(z):
            decoded = study.decode(z, d.mask("xyz"), d)
            return study.predict(decoded, _SCENE, mode="xyz", design=d)[1].sum()

        gradient = jax.jit(jax.grad(loss))(d.origin)
        self.assertTrue(np.isfinite(gradient).all())
        np.testing.assert_allclose(gradient[~d.mask("xyz")], 0.)

    def test_screen_actual_inputs(self):
        theta = settings()
        for code in ("eHTdBcnscdnse", "PHTBCLSRUE"):
            d = study.Design(code)
            with patch.object(alt_output_checks, "screen", wraps=alt_output_checks.screen) as output:
                screens = study.screen(d, theta, _SCENE, "aces", np.ones(len(_SCENE)))
            self.assertEqual(len(screens), len(code) + 2)
            for key, record in screens.items():
                self.assertTrue(record["passed"], (key, record))
            json.dumps(screens, allow_nan=False)
            _, params, points = output.call_args.args
            pixels = control_model.score_rgb(alt_output_checks.model.apply((), params, points), "aces")
            expected = study.render(theta, _SCENE, mode="aces", design=d)
            np.testing.assert_allclose(pixels, expected, atol=1.e-8)
