"""Coverage, physical starts and continuous placement for the B02 training pipeline."""
from dataclasses import replace
from unittest import TestCase

import jax
import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_knots, b01_model, b02_model as model, b02_screen, b02_search, control_landmarks,
    f9_layout, f9_model, f9_place, full, warp_fit,
)


class B02SearchTests(TestCase):
    def test_continuous_shortlist_preserves_families_pairs_and_training_winner(self):
        designs = model.candidates()
        self.assertEqual(len(designs), 98)
        rows = []
        for i, d in enumerate(designs):
            self.assertLessEqual(len(model.numbers(d)), 8)
            self.assertEqual(model.Design.read(d.fields()), d)
            for mode in ("xyz", "aces"):
                # Replace the six A02 Tone / Follow controls. Keep the rest,
                # including Display Output only for ACES.
                self.assertEqual(d.mask(mode).sum(), d.base.mask(mode).sum() - 6 + len(model.numbers(d)))
            self.assertEqual(len(set(d.names()[i] for i in model.numbers(d))), len(model.numbers(d)))
            rows.append(dict(code=d.key, design=d.fields(), ratio=.9 + .001 * i, boundaries=[], chart="A"))
        rows[54]["ratio"] = .7
        ref = replace(b01_model.FIXED, locations=f9_layout.seed(b01_model.FIXED, 6).locations)
        selection = dict(next=[dict(code=b01_model.CONTINUOUS_CODE, design=ref.fields())],
                         winner=dict(locations=list(ref.locations)))
        result = b02_search.select(rows[::-1], selection)
        self.assertEqual(len(result["next"]), 18)
        self.assertEqual(result["next"][2]["code"], rows[54]["code"])
        entries = [model.entry(result, i) for i in range(18)]
        self.assertEqual(entries[0][1], model.A02_1000)
        self.assertEqual(entries[1][1], ref)
        picked = [d for _, d, _ in entries[2:]]
        self.assertEqual(set(d.family for d in picked), set(range(1, 9)))
        self.assertEqual(set(d.color for d in picked), set(range(7)))
        for c in range(1, 7):
            self.assertTrue(any({d.stage for d in picked if d.family == t and d.color == c} == {"early", "late"}
                                for t in range(1, 9)))
        self.assertRaises(ValueError, b02_search.shortlist, rows[:-1])
        self.assertRaises(ValueError, model.Design, 8, 6, "early")
        self.assertRaises(ValueError, model.Design, 7, 0, "late")

    def test_reset_and_true_input_guard(self):
        for family in range(1, 9):
            d = model.Design(family, 5, "early", f9_layout.seed(b01_model.FIXED, family - 1).locations)
            z = d.origin.copy()
            theta = model.decode(z, d.mask("aces"), d)
            np.testing.assert_allclose(theta, d.reset, atol=1.e-11, rtol=1.e-11)
            z[9:11] = [1., 0.]
            guarded = model.decode(z, d.mask("aces"), d)
            self.assertAlmostEqual(np.diff(control_landmarks.neutral(guarded[9:11]))[0], .1)
            for _, i, unit in b02_search.starts_for([d], "aces", starts=8):
                self.assertTrue(d.certified(d.warp_values(unit)))
                self.assertTrue(np.all((unit >= 0.) & (unit <= 1.)))
                if not i:
                    np.testing.assert_allclose(unit[9:12], d.origin[9:12], atol=1.e-12)
        self.assertEqual(d.order, d.base.order.replace("T", "TF"))

    def test_shared_auxiliary_controls_receive_the_same_starts(self):
        observed = {}
        for d in model.candidates():
            z = np.stack([row for _, _, row in b02_search.starts_for([d], "xyz", starts=8)])
            for i in model.numbers(d):
                name = d.names()[i]
                if name in b02_search._AUXILIARY:
                    np.testing.assert_array_equal(z[:, i], observed.setdefault(name, z[:, i]))
                    self.assertGreater(np.ptp(z[:, i]), .1)
        self.assertEqual(observed.keys(), b02_search._AUXILIARY.keys())

    def test_effective_and_exported_settings_preserve_extra_controls(self):
        d = model.Design(3, 6, "early")
        theta = d.reset.copy()
        theta[-3:] = [0., .51, -.43]
        knots = alt_order_knots.knots(d.locations)
        effective = model.settings(theta, knots, d)
        np.testing.assert_array_equal(effective[:-3], f9_model.settings(theta[:-3], knots, d.base))
        np.testing.assert_array_equal(effective[-3:], theta[-3:])
        np.testing.assert_array_equal(model.physical(theta, d)[-3:], theta[-3:])
        points = jnp.array([[32., 12., -4.], [65., 9., 10.]])
        expected = model.advance("F", effective, points, knots, d, prepared=model.prepare(theta, knots, d))
        np.testing.assert_allclose(model.advance("F", effective, points, knots, d), expected)

    def test_gradients_of_independent_layout_and_extra_controls(self):
        d = model.Design(6, 5, "late")
        scene = np.geomspace(.0001, 5., 64)[:, None] * np.array([.28, .62, .39])
        v = np.array([*d.locations, *d.shapes])
        z = d.origin.copy()
        z[list(model.numbers(d))] = [.68, .72, .44, .65, .57, .32, .7, .23]
        z[full.EFFECTS.start:full.EFFECTS.start + 8] = np.linspace(.47, .53, 8)
        z = f9_place.hue.encode_destinations(z, f9_place.hue.study.CENTERS)

        @jax.jit
        def score(unit, positions):
            return jnp.sum(f9_place._coordinates(unit, positions, scene, "aces", d, model)**2)

        dz, dv = jax.jit(jax.grad(score, (0, 1)))(z, v)
        for index in model.numbers(d):
            shift = np.eye(len(z))[index] * 1.e-6
            diff = (score(z + shift, v) - score(z - shift, v)) / 2.e-6
            np.testing.assert_allclose(diff, dz[index], atol=.001, rtol=1.e-4)
        for index in f9_layout.independent(d):
            shift = np.eye(len(v))[index] * 1.e-5
            diff = (score(z, v + shift) - score(z, v - shift)) / 2.e-5
            np.testing.assert_allclose(diff, dv[index], atol=.001, rtol=1.e-4)

    def test_joint_and_independent_fit_on_the_same_pixels(self):
        d = model.Design(3, 6, "early")
        scene = np.geomspace(.0001, 5., 128)[:, None] * np.array([.28, .62, .39])
        target = model.render(d.reset, scene, mode="xyz", design=d)[1]
        data = (scene, np.asarray(target) * .95, np.ones(len(scene)))
        b01 = f9_layout.seed(b01_model.FIXED, 3)
        result = b02_screen.place(d, [("xyz", d.base.origin, data, 4.)], b01, [b01.origin], 1,
                                  count=64, steps=3)
        self.assertEqual(len(result["seeds"]), 2)
        self.assertLessEqual(result["ratio"], min(s["ratio"] for s in result["seeds"]) + 1.e-8)
        frozen = model.Design.read(result["design"])
        fit = warp_fit.fit(frozen, {"uniform": data}, "xyz", 1, 8, 3, model=model.backend(frozen),
                           make_jobs=b02_search.starts_for, keep_starts=True)["uniform"]
        self.assertLessEqual(fit["loss"], fit["reset_loss"])
        self.assertEqual(len(fit["starts"]), 8)
        self.assertEqual(len(fit["starts"][0]["best_unit"]), len(frozen.origin))
