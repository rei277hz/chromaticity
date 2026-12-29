"""Physical upper Tone edits, signed chart replay and highlight subsets."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_audit, b26_anchor_model as engine, b26_anchor_replay as replay
from color_tools.perceptual_grade_lut_fit import b26_frozen, b26_place, b26_white, control_landmarks


class ReplayTests(TestCase):
    def setUp(self):
        self.single = b26_frozen.design()
        self.dual = engine.dual_design(self.single)

    def test_contact_and_ceiling_are_different_failures(self):
        d = self.dual
        z = d.origin.copy()
        for unit, high, peak in ((0., "blocked", "blocked"), (1., "interior", "endpoint")):
            z[engine.PEAK] = unit
            theta = np.asarray(engine.decode(z, d.mask("xyz"), d))
            physical = engine.controls(d, theta, "xyz")
            status = b25_audit._controls(d, "xyz", z, theta, physical, travel=replay.travel)
            self.assertEqual(status["input_highlights_ev"]["status"], high)
            self.assertEqual(status["input_peak_ev"]["status"], peak)
            self.assertAlmostEqual(min(status["input_peak_ev"]["room"]), 0., delta=1.e-12)

    def test_signed_audit_and_response_include_terminal_interval(self):
        scene = np.array([[-.2, .4, .3], [0., 0., 0.], [1., 1., 1.], [10., 5., -2.], [100., 100., 100.]])
        for d in (self.single, self.dual):
            z = d.origin.copy()
            z[11] += .04
            record = dict(grade="sample", mode="xyz", unit=z.tolist())

            def responses(design, grades):
                yield replay.response(design, jnp.asarray(design.reset))
                yield replay.response(design, engine.decode(z, design.mask("xyz"), design))

            audit = b25_audit.audit(d, [record], scene, engine=engine, domain_factory=b26_place.Domain,
                                    prepare=engine.prepare, travel=replay.travel, responses=responses)
            self.assertFalse(audit["failures"])
            reset = audit["tone"]["reset"]
            self.assertAlmostEqual(reset["peak_curvature"], 0.)
            self.assertAlmostEqual(reset["terminal_slope"], 1.)
            fitted = audit["grades"][0]["tone"]
            self.assertEqual(len(fitted["slopes"]), 5 + int(d == self.dual))
            self.assertGreater(fitted["minimum_slope"], 0.)
            self.assertGreater(fitted["peak_curvature"], 0.)
            self.assertTrue(all(v > 0. for v in fitted["rms_per_ev"]))
            if d == self.dual:
                self.assertTrue(0. < fitted["independence"] <= 1.)
            else:
                self.assertIsNone(fitted["independence"])

    def test_white_slope_response_is_in_stops_at_fixed_nits(self):
        fields = self.single.fields()
        fields["locations"][7] = float(control_landmarks.neutral(1000.))
        d = b26_white.Design.read(dict(fields, white_contrast=True))
        theta = jnp.asarray(d.reset)
        jac, curve = replay._curve(d, theta)
        self.assertEqual(len(curve[0]), 5)
        self.assertEqual(jac.shape, (2049, 2))
        # At identity the White derivative edit changes the segment above
        # White alone. It must leave the tail fixed at every slider setting.
        x = np.linspace(100., control_landmarks.neutral(10000.), 2049)
        width = float(curve[0][-1] - 100.)
        t = np.clip((x - 100.) / width, 0., 1.)
        expected = np.log(2.) * width * t * (1. - t)**2
        np.testing.assert_allclose(jac[:, 1], expected, atol=1.e-10)
        self.assertGreater(replay.response(d, theta)["independence"], 0.)

    def test_weighted_support_is_strictly_above_source_threshold(self):
        y = np.array([1., 2., 4., 5., 6.])
        weights = np.array([1., 2., 1., 0., 2.])
        diff = np.column_stack((y, -y, np.zeros_like(y)))
        high = replay.highlights(y, diff, weights)
        self.assertEqual(high["203"]["count"], 3)
        self.assertAlmostEqual(high["203"]["mass"], 5. / 6.)
        self.assertAlmostEqual(high["203"]["mse"], 2. * (8. + 16. + 72.) / 5.)
        self.assertEqual(high["1000"], dict(count=1, mass=2. / 6., mse=72.))
        empty = replay.highlights(y[:-1], diff[:-1], weights[:-1])
        self.assertEqual(empty["1000"], dict(count=0, mass=0., mse=None))

    def test_reject_mixed_missing_and_duplicate_fits(self):
        inputs = [dict(grade="test", mode="xyz")]
        entry = dict(index=18, design=self.dual.fields())
        budget = replay.study.SCREEN
        data = dict(entry, inputs=inputs, fits={"test": {}}, view=engine.VIEW, mode="xyz", budget=budget)

        def check(paths, **changes):
            with patch.object(replay.run, "read", return_value=dict(data, **changes)):
                return replay._fits(SimpleNamespace(fit=paths), entry, budget, dict(inputs=inputs))

        self.assertEqual(check(["one"]), data["fits"])
        for paths in ([], ["one", "one"]):
            with self.assertRaises(ValueError):
                check(paths)
        for changes in (dict(index=1), dict(budget=[4, 500]), dict(mode="aces"), dict(unused=True)):
            with self.assertRaises(ValueError):
                check(["one"], **changes)
