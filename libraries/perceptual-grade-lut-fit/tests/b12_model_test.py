"""B12 isolates every reversible Stack entry from Output and the legacy AP1 limiter."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b09_layout, b10_fit, b10_model, b12_model as model, control_appearance as app,
    control_density, control_hue_select as hue, f9_place,
)


SCENE = np.array([[0., 0., 0.], [.18, .18, .18], [-.04, .25, 1.], [1., .03, .08], [12., 1., 4.]])


def layout():
    return model.Design(seed=1, source_floor=.00125, kappa=(.5, .5), authority=(1.6, 1.6),
                        expanded_ranges=("saturation", "slope", "warp-exposure"),
                        geometry_values=(.724, 1.), saturation=(.051, .505, .64, .8247, 1.))


class OutputTests(TestCase):
    def test_control_ownership_and_reset(self):
        d = layout()
        base = b10_model.Design.read(d.fields())
        self.assertEqual(base.order, "XTFBNSCE")
        self.assertEqual(d.order, base.order.replace("C", ""))
        for mode, count in (("xyz", 60), ("aces", 63)):
            self.assertEqual(d.mask(mode).sum(), count)
            self.assertFalse(np.any(d.mask(mode)[control_density.OUTPUT]))
            self.assertEqual(len(model.split_settings(d, mode, d.origin)["grade"]), 60)
            theta = model.decode(d.origin, d.mask(mode), d)
            np.testing.assert_allclose(theta, d.reset, atol=1.e-10)
            np.testing.assert_allclose(model.grade(theta, SCENE, design=d, display=mode == "aces"),
                                       SCENE, atol=1.e-10)
        with self.assertRaises(ValueError):
            model.grade(d.reset, SCENE, design=d, display=True, inverse=True)
        for args in (dict(compression_density=2.), dict(saturation_knee=.99),
                     dict(sqrt_chroma_compression_strength=-1.), dict(clip_negative=1)):
            with self.assertRaises(ValueError):
                model.OutputSettings(**args)

    def test_output_is_once_per_node_after_warp_exposure(self):
        d = layout()
        z = b10_fit.draws(d, "aces", True)[0][2].copy()
        z[list(model.COMPRESSION)] = [.6, .4, .8]
        split = model.split_settings(d, "aces", z)
        output = model.OutputSettings(**split["output"])
        self.assertEqual(model.split_settings(d, "xyz", z)["grade"], split["grade"])
        self.assertIsNone(model.split_settings(d, "xyz", z)["output"])
        theta = model.decode(z, d.mask("aces"), d)
        opened = model.grade(theta, SCENE, design=d)
        finished = model.grade(theta, SCENE, design=d, display=True)
        np.testing.assert_allclose(output.apply(opened, d), finished, rtol=1.e-10, atol=1.e-10)
        self.assertGreater(np.max(np.abs(finished - opened)), .001)
        altered = z.copy()
        altered[list(model.COMPRESSION)] = 0.
        altered[control_density.OUTPUT] = 1.
        np.testing.assert_array_equal(model.evaluate_stack(SCENE, d, [(altered, False)]), opened)
        np.testing.assert_allclose(model.evaluate_stack(opened, d, [(z, True)]), SCENE, atol=1.e-8)
        # An inverse final entry still belongs to an ordinary forward node.
        stack = [(z, False), (altered, True)]
        result = model.evaluate_stack(SCENE, d, stack, output=output)
        np.testing.assert_allclose(result, output.apply(SCENE, d), atol=1.e-8)
        self.assertGreater(np.max(np.abs(output.apply(result, d) - result)), .001)
        with self.assertRaises(ValueError):
            model.evaluate_stack(SCENE, d, stack, output=output, inverse=True)

    def test_mixed_open_stack_inverse_reverses_order_and_directions(self):
        d = layout()
        a, b = d.origin.copy(), d.origin.copy()
        a[0] += .08
        b[10] -= .05
        a[list(model.COMPRESSION)] = 1.
        entries = [(a, False), (b, True)]
        opened = model.evaluate_stack(SCENE, d, entries)
        swapped = model.evaluate_stack(SCENE, d, reversed(entries))
        self.assertGreater(np.max(np.abs(swapped - opened)), .001)
        recovered = model.evaluate_stack(opened, d, entries, inverse=True)
        np.testing.assert_allclose(recovered, SCENE, atol=2.e-8, rtol=2.e-8)

    def test_clipping_is_independent_and_last(self):
        d = layout()
        output = model.OutputSettings()
        np.testing.assert_array_equal(model.evaluate_stack(SCENE, d, [], output=output), SCENE)
        for strength in (0., .15):
            signed = replace(output, sqrt_chroma_compression_strength=strength)
            clipped = replace(signed, clip_negative=True)
            expected = np.maximum(signed.apply(SCENE, d), 0.)
            np.testing.assert_array_equal(model.evaluate_stack(SCENE, d, [], output=clipped), expected)
            self.assertGreater(np.max(expected), 1.)

    def test_dynamic_placement_and_materialized_prediction_match(self):
        d = layout()
        v = b09_layout.Domain(d, expanded=True).base.copy()
        v[5] += 2.
        v[16:18] = [.63, .82]
        other = b09_layout.updated(d, v)
        for mode in ("xyz", "aces"):
            z = b10_fit.draws(d, mode, True)[0][2]
            packed = hue.encode_destinations(z, hue.study.CENTERS)
            dynamic = f9_place._loss(packed, v, f9_place._blocks(
                (SCENE, np.zeros_like(SCENE), np.ones(len(SCENE)))), mode, d, False, backend=model)
            theta = model.decode(z, other.mask(mode), other)
            coords = model.render(theta, SCENE, mode=mode, design=other)[1]
            np.testing.assert_allclose(dynamic, np.mean(np.sum(coords**2, axis=1)), rtol=1.e-9)

    def test_matching_draws_and_inactive_training_costs(self):
        d = layout()
        base = replace(b10_model.Design.read(d.fields()), seed=8)
        for mode in ("xyz", "aces"):
            cost = b10_fit.Reserve(d, mode, .008)
            self.assertTrue(cost.reserve)
            for old, new in zip(b10_fit.draws(base, mode, True)[:2], b10_fit.draws(d, mode, True)[:2], strict=True):
                active = d.mask(mode)
                np.testing.assert_allclose(old[2][active], new[2][active], atol=1.e-12)
                z = new[2].copy()
                p, grad = cost.penalty(z)
                z[~active] = 0.
                self.assertAlmostEqual(cost.penalty(z)[0], p)
                np.testing.assert_array_equal(grad[~active], 0.)
            self.assertEqual(bool(active[app.STRENGTH]), mode == "aces")
