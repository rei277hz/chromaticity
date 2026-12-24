"""Check the H–K mapping variants against signed probes and exact knots."""
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_model as study, alt_tone as model, alt_tone_checks as checks


def design_for(options):
    shared = {"tone-peak-shared": 777.} if "tone-peak-shared" in options else {}
    return study.Design.make({"tone": options}, shared)


class AlternativeToneTest(unittest.TestCase):
    def test_reset(self):
        x = jnp.linspace(0., 500., 101)
        for options in [(), *((k,) for k in model.OPTIONS)]:
            with self.subTest(options=options):
                design = design_for(options)
                active = design.mask("xyz")
                theta = study.decode(design.origin, active, design)
                self.assertEqual(len(set(design.names())), len(design.names()))
                self.assertEqual(active[model.EXTRA], "tone-floor-free" in options)
                self.assertEqual(active[model.FIT], not (model.EXACT - {"tone-kernel-tangent"}).intersection(options))
                np.testing.assert_allclose(model.curve(options, theta, x), x, atol=1.e-10)

    def test_signed_inverse_and_sensitivity(self):
        points = np.asarray([[0., 0., 0.], [0., -.5, .1], [-30., -180., 75.], [3., -3., 0.], [600., 40., -9.]])
        for options in [(), *((k,) for k in model.OPTIONS), ("tone-kernel-direct", "tone-tail-unit"),
                        ("tone-kernel-compact", "tone-width-local", "tone-gap-1", "tone-floor-half")]:
            with self.subTest(options=options):
                design = design_for(options)
                z = design.origin.copy()
                z[9:12], z[model.FIT], z[model.SHADOW] = [.66, .36, .63], .74, .21
                if "tone-floor-free" in options:
                    z[model.EXTRA] = .22
                theta = study.decode(jnp.asarray(z), design.mask("xyz"), design)
                record = checks.screen(options, theta, points)
                self.assertTrue(record["passed"], record)
                self.assertTrue(np.all(np.asarray(record["slider_rms_per_ev"]) > 0.))
                if model.EXACT.intersection(options):
                    np.testing.assert_allclose(record["mapped_hk"], record["target_hk"], atol=1.e-11)
                if "tone-peak-shared" in options:
                    self.assertEqual(float(theta[model.EXTRA]), 777.)
        self.assertEqual(len(checks.curves(options, theta)), 3)

    def test_gap_at_box_bound_and_nominal_collapse(self):
        for options in [(), ("tone-gap-01",), ("tone-gap-1",), ("tone-gap-5",)]:
            design = design_for(options)
            z = design.origin.copy()
            z[9], z[10] = 1., 0.
            theta = study.decode(z, design.mask("xyz"), design)
            raw, source, _ = model.landmarks_j(options, theta)
            self.assertAlmostEqual(float(raw[2] - raw[1]), model._gap(options) or 0.)
            self.assertAlmostEqual(float(source[2] - source[1]), model._gap(options) or .1)
            self.assertGreater(float(source[3]), float(source[2]))

    def test_incompatible_edits(self):
        self.assertFalse(model.compatible(("tone-floor-free", "tone-peak-shared")))
        self.assertFalse(model.compatible(("tone-kernel-rq", "tone-width-local")))
        self.assertFalse(model.compatible(("tone-kernel-pchip", "tone-tail-terminal")))

    def test_exact_knots_distinguish_requested_and_guarded_midtones(self):
        points = np.asarray([[0., 0., 0.], [18., .5, .5]])
        for options in [("tone-kernel-rq",), ("tone-gap-01", "tone-kernel-rq")]:
            with self.subTest(options=options):
                design = design_for(options)
                z = design.origin.copy()
                z[9:11] = 1., 0.
                theta = study.decode(z, design.mask("xyz"), design)
                record = checks.screen(options, theta, points)
                self.assertTrue(record["passed"], record)
                self.assertLess(record["effective_max_knot_error"], 1.e-10)
                if "tone-gap-01" in options:
                    self.assertFalse(record["guarded"])
                    self.assertLess(record["raw_max_knot_error"], 1.e-10)
                else:
                    self.assertTrue(record["guarded"])
                    span = record["target_hk"][2] - record["target_hk"][1]
                    self.assertAlmostEqual(record["raw_max_knot_error"], span)

    def test_rational_inversion_near_collapsed_intervals(self):
        options = ("tone-kernel-tangent",)
        design = design_for(options)
        z = design.origin.copy()
        z[9:12], z[model.FIT], z[model.SHADOW] = [1., 0., 0.], 0., 0.
        theta = study.decode(z, design.mask("xyz"), design)
        _, source, _ = model.landmarks_j(options, theta)
        h = jnp.ravel(source[1:, None] + jnp.array([-1.e-9, 0., 1.e-9]))
        y = model.curve(options, theta, h)
        np.testing.assert_allclose(checks.inverse(options, theta, y), h, rtol=1.e-10)
