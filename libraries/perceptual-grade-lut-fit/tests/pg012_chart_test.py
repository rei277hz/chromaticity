"""Invariants of the two chart implementations and the continuous domain."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_tone, control_toning, jmh_density, pg01_reference, pg01_spec, pg012_chart as model, pg012_chart_place as place,
    pg012_fixtures as fixtures, pg012_reference, pg012_spec,
)


class ChartTests(unittest.TestCase):
    def test_pg013_only_warp_preserves_hk(self):
        d = model.design("pg013")
        self.assertEqual(d.key, "PG 0.1.3")
        self.assertEqual(d.space, "jmh")
        base = model.design("jmh")
        self.assertEqual(base.positions, d.positions)
        self.assertEqual(d.sliders, base.sliders)
        self.assertEqual(place.Layout(0, True).updated(d, d.positions), d)
        q = jnp.array([[0., 0., 0.], [0., 8., 3.], [-20., 8., 3.], [20., 8., 3.], [35., 0., 0.]])
        settings = dict(warp_radial_density_red=75., warp_radial_hue_offset_red=-20.,
                        midtone_contrast=.7, highlight_saturation=-.3)
        theta = model.parameters(d, settings)
        step = model.prepare_stage(d, theta)
        native = model.prepare_stage(base, theta)
        def energy(points):
            return points[:, 0]**2 + 50. * jmh_density.radius(points)
        out = step("X", q)
        np.testing.assert_allclose(energy(q), energy(out), atol=1.e-10)
        np.testing.assert_allclose(step("X", out, inverse=True), q, atol=1.e-10)
        self.assertLess(out[3, 0], q[3, 0])
        self.assertGreater(out[2, 0], q[2, 0])
        np.testing.assert_allclose(step("T", q), native("T", q), atol=1.e-12)
        np.testing.assert_allclose(step("F", q), native("F", q), atol=1.e-12)
        hue = model.prepare_stage(d, model.parameters(d, dict(warp_radial_hue_offset_red=20.)))
        np.testing.assert_allclose(hue("X", q)[:, 0], q[:, 0], atol=1.e-12)
        pixels = np.random.default_rng(13).uniform(-.2, 2., (128, 3))
        oracle = jmh_density.Trial("jmh", d.layout, "linear", (50., 0.))
        opts = fixtures.mixed() | fixtures.OUTPUT | settings
        for gamut in (None, "ap1"):
            result = model.evaluate_ap1(d, pixels, opts, gamut=gamut)
            expected = jmh_density.grade(model.parameters(d, opts), pixels, design=oracle, display=gamut is not None)
            np.testing.assert_allclose(result, expected, atol=1.e-10)
            if gamut is None:
                np.testing.assert_allclose(model.evaluate_ap1(d, result, opts, inverse=True), pixels, atol=2.e-8)

    def test_signed_grade_and_sliders(self):
        rgb = np.array([[.1, .2, .3], [0., 0., 0.], [4., -.2, 0.], [-.1, -.1, -.1], [80., 70., 51.]])
        edits = fixtures.mixed() | fixtures.OUTPUT
        for space in model.LABELS:
            d = model.design(space)
            self.assertEqual(set(d.sliders), set(pg012_spec.CONTROL_NAMES))
            for mode, size in (("xyz", 60), ("aces", 63)):
                self.assertEqual(d.mask(mode).sum(), size)
                np.testing.assert_allclose(model.decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-9)
            for key in ("input_low_midtones_ev", "shadow_contrast"):
                with self.assertRaises(ValueError):
                    model.parameters(d, {key: 0.})
            result = model.controls(d, model.parameters(d, edits), "aces")
            np.testing.assert_allclose([result[k] for k in edits], list(edits.values()), atol=1.e-10)
            out = model.evaluate_ap1(d, rgb, edits)
            np.testing.assert_allclose(model.evaluate_ap1(d, out, edits, inverse=True), rgb,
                                       atol=2.e-8, rtol=2.e-8)
            with self.assertRaises(ValueError):
                model.evaluate_ap1(d, rgb, edits, inverse=True, gamut="ap1")
            reference = pg012_reference if space == "jmh" else pg01_reference
            settings = edits.copy()
            if space == "cam":
                # With both redesigned stages at reset all original operations must agree.
                for key in ("toe_lift_ev", "input_midtones_ev", "input_highlights_ev", "merged_black_level",
                            "midtone_contrast", "white_contrast"):
                    del settings[key]
            for gamut in (None, "ap1", "rec709", "rec2020"):
                np.testing.assert_allclose(model.evaluate_ap1(d, rgb, settings, gamut=gamut),
                                           reference.evaluate_ap1(rgb, settings, gamut=gamut),
                                           atol=1.e-8, rtol=1.e-9)

    def test_hk_rays_and_signed_zeros(self):
        d = model.design("cam")
        points = jnp.array([[0., 0., 0.], [0., 2., 4.], [60., 1., 0.], [-7., -6., 2.], [35., 0., 0.]])
        h = control_toning.brightness(points)
        theta = model.parameters(d, fixtures.mixed())
        step = model.prepare_stage(d, theta)
        for token in "XFT":
            mapped = step(token, points)
            goal = h
            if token == "T":
                spline = model.curve(d, theta, jnp.array([0., *d.layout[:2], 100., d.layout[2]]))
                goal = b02_tone.remap(h, spline, model.PG.family)
                np.testing.assert_allclose(np.cross(points, mapped), 0., atol=1.e-10)
            np.testing.assert_allclose(control_toning.brightness(mapped), goal, atol=1.e-10)
            np.testing.assert_allclose(step(token, mapped, inverse=True), points, atol=1.e-9)

    def test_black_and_pinned_tangent(self):
        d = model.design("cam")
        for i, original in ((14, 36.), (7, 45.)):
            self.assertAlmostEqual(pg01_spec.nits(d.positions[i]), pg012_spec.nits(original))
        for space in model.LABELS:
            d = model.design(space)
            params = model.parameters(d, dict(merged_black_level=3.))
            x = jnp.linspace(0., 180., 2049)
            rgb = jnp.column_stack((x, 0. * x, 0. * x))
            def apply(ev):
                t = jnp.asarray(params).at[9].set(d.reset[9] * 2.**-ev)
                step = model.prepare_stage(d, t)
                return step("B", step("T", rgb))[:, 0]
            y = np.asarray(jax.vmap(apply)(jnp.linspace(-1., 1., 25)))
            np.testing.assert_allclose(y[:, 0], 3.)
            self.assertGreaterEqual(np.diff(y, axis=0).min(), -1.e-10)
            self.assertGreater(np.diff(y, axis=1).min(), 0.)
            np.testing.assert_allclose(np.diff(y[:, x >= d.layout[1]], axis=0), 0., atol=1.e-10)

    def test_layout_jacobian_and_fixed_peak_projection(self):
        for space in model.LABELS:
            for fixed in (False, True):
                d = model.design(space)
                domain = place.Domain(d, 0, fixed)
                x = domain.unit()
                v, jac = domain.unpack(x)
                self.assertTrue(domain.valid(v))
                self.assertEqual(jac.shape, (15, 12 if fixed else 15))
                np.testing.assert_allclose(v, d.positions, atol=1.e-10)
                for u, col in zip(np.eye(len(x)), jac.T, strict=True):
                    probe = (domain.unpack(x + 1.e-6 * u)[0] - domain.unpack(x - 1.e-6 * u)[0]) / 2.e-6
                    np.testing.assert_allclose(col, probe, rtol=1.e-7, atol=1.e-8)
