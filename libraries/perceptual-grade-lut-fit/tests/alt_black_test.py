"""Black Level slope bounds, analytic roots and signed reference matches."""
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_black as model, alt_black_checks as checks, alt_model as study


def controls(options):
    shared = {k: v for k, v in (("black-endpoint-shared", 41.), ("black-fraction-shared", .67)) if k in options}
    design = study.Design.make({"black": options}, shared)
    active = design.mask("aces")
    z = design.origin.copy()
    if active[model.ENDPOINT]:
        z[model.ENDPOINT] = .2
    if active[model.FRACTION]:
        z[model.FRACTION] = .9
    z[model.LEVEL] = 1.
    return design, study.decode(jnp.asarray(z), active, design)


class AlternativeBlackTest(unittest.TestCase):
    def test_bounds_and_round_trip(self):
        points = jnp.asarray([[-15., -20., .7], [0., 0., 0.], [13., -.4, 5.], [30., -4., 0.], [200., -4., 8.]])
        for options in [(), *((k,) for k in model.OPTIONS), model.DIAGNOSTIC,
                        ("black-endpoint-shared", "black-fraction-shared", "black-slope-025"),
                        ("black-positive-quadratic", "black-negative-cubic")]:
            with self.subTest(options=options):
                design, theta = controls(options)
                self.assertEqual(len(set(design.names())), len(design.names()))
                self.assertEqual(design.mask("aces")[model.ENDPOINT], "black-endpoint-free" in options)
                self.assertEqual(design.mask("aces")[model.FRACTION], "black-fraction-free" in options)
                origin = study.decode(design.origin, design.mask("aces"), design)
                np.testing.assert_array_equal(model.apply(options, origin, points), points)
                mapped = model.apply(options, theta, points)
                np.testing.assert_array_equal(mapped[:, 1:], points[:, 1:])
                np.testing.assert_array_equal(mapped[-1], points[-1])
                record = checks.screen(options, theta, points)
                self.assertTrue(record["passed"], record)
                self.assertAlmostEqual(record["min_slope"], model.minimum(options), places=8)
                self.assertAlmostEqual(record["level"], record["max_level"])
                self.assertAlmostEqual(record["level"], float(mapped[1, 0]))
                if "black-endpoint-shared" in options:
                    self.assertEqual(record["endpoint"], 41.)
                if "black-fraction-shared" in options:
                    self.assertEqual(record["linear_fraction"], .67)

    def test_fraction_and_endpoint_reduce_to_reference(self):
        x = jnp.linspace(-100., 100., 1025)
        _, theta = controls(model.DIAGNOSTIC)
        theta = theta.at[model.ENDPOINT].set(model.DEFAULT).at[model.FRACTION].set(.5)
        expected = model.curve((), theta, x)
        np.testing.assert_allclose(model.curve(model.DIAGNOSTIC, theta, x), expected, atol=1.e-12)
        self.assertEqual(len(checks.curves(model.DIAGNOSTIC, theta)), 3)
        self.assertFalse(model.compatible(("black-negative-symmetric", "black-positive-cubic")))
        self.assertFalse(model.compatible(("black-positive-rational", "black-fraction-long")))
