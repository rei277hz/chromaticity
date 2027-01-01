"""Verify JMh control maps against the unmodified signed pixel evaluator."""
from itertools import product
import math
import unittest

import jax.numpy as jnp
import numpy as np

from color_tools.perceptual_grade_lut_fit import b02_tone, jmh_controls as controls, jmh_shadow as sh, ok_jmh


def _settings():
    yield {}
    yield sh.mixed(sh.design("current"))
    for row in sh.frozen()["model"]["fits"]:
        yield row["controls"]


def _edits(settings, pair):
    return settings | {sh.LOW: pair[0], "shadow_contrast": pair[1]}


class ControlTests(unittest.TestCase):
    def test_native_curve_and_all_frozen_maps(self):
        d = sh.design("current")
        n = np.geomspace(.00001, 1.e9, 301)
        n = np.r_[-n, 0., n]
        np.testing.assert_allclose(controls.neutral(n), ok_jmh.neutral(n), rtol=2.e-14)
        np.testing.assert_allclose(controls.nits(controls.neutral(n)), n, rtol=2.e-14)
        for values in _settings():
            expected = sh.curve(d, sh.parameters(d, values))
            for key in controls.IDS:
                coordinates = controls.encode(key, values)
                recovered = controls.decode(key, values, *coordinates)
                np.testing.assert_allclose(recovered, [values.get(sh.LOW, 0.), values.get("shadow_contrast", 0.)],
                                           rtol=0., atol=1.e-11, err_msg=key)
                actual = controls.curve(_edits(values, recovered))
                for a, b in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(a, b, atol=1.e-11, rtol=1.e-11, err_msg=key)

    def test_domain_and_round_trips(self):
        self.assertEqual(len(controls.IDS), 35)
        d = sh.design("current")
        settings = np.linspace(*d.limits["input_midtones_ev"], 7)
        for mid, contrast in product(np.r_[settings, 0.], (-3., 0., 3.)):
            base = dict(input_midtones_ev=mid, midtone_contrast=contrast)
            lo, hi = controls.limits("current", base)[1]
            self.assertLess(lo, 0.)
            self.assertGreater(hi, 0.)
            inputs = np.r_[np.linspace(lo, hi, 11), hi - 1.e-6, 0.]
            for key in controls.IDS:
                self.assertEqual(controls.encode(key, base), (0., 0.))
                self.assertEqual(controls.decode(key, base, 0., 0.), (0., 0.))
                for ev, c in product(inputs, np.linspace(-3., 3., 9)):
                    values = _edits(base, (ev, c))
                    b, t = controls.encode(key, values)
                    limits = controls.limits(key, values)
                    for val, (low, high) in zip((b, t), limits, strict=True):
                        self.assertTrue(low - 1.e-11 <= val <= high + 1.e-11, (key, values, b, t, limits))
                    e1, c1 = controls.decode(key, base, b, t)
                    # Near the 0.1 J input gap the crossing can move less than
                    # a microstop across an entire stop of tangent change.
                    tol = 2.e-6 if key.startswith("crossing") else 1.e-10
                    self.assertLess(abs(e1 - ev), 1.e-10, (key, values))
                    self.assertLess(abs(c1 - c), tol, (key, values, c1))

    def test_fixed_square_and_brightness_orientation(self):
        for key in controls.IDS:
            if controls.family(key) != "fixed":
                continue
            for t in np.linspace(-1., 1., 13):
                last = -math.inf
                for b in np.linspace(-1., 1., 13):
                    ev, c = controls.decode(key, {}, b, t)
                    values = _edits({}, (ev, c))
                    b1, t1 = controls.encode(key, values)
                    self.assertAlmostEqual(b, b1, places=10)
                    self.assertAlmostEqual(t, t1, places=10)
                    motion = c if controls.path(key) == "tangent" else -ev
                    self.assertGreater(motion, last)
                    last = motion

    def test_physical_brightness_tracks_midtones(self):
        d = sh.design("current")
        for values in _settings():
            base = _edits(values, (0., 0.))
            curve = sh.curve(d, sh.parameters(d, values))
            natural = sh.curve(d, sh.parameters(d, base))
            b, t = controls.encode("slopes", values)
            self.assertAlmostEqual(b, math.log2(curve[3][1] / natural[3][1]), places=10)
            self.assertAlmostEqual(t, -math.log2(curve[3][0]), places=10)
            q = ok_jmh.neutral(203. * jnp.exp2(jnp.array([-8., -6., -4.])))
            p = b02_tone.remap(q, curve, 12, inverse=True)
            p0 = b02_tone.remap(q, natural, 12, inverse=True)
            for ev, shift in zip((8, 6, 4), jnp.log2(ok_jmh.nits(p0) / ok_jmh.nits(p)), strict=True):
                b, depth = controls.encode(f"crossing-{ev}", values)
                self.assertAlmostEqual(b, float(shift), places=10)
                self.assertEqual(t, depth)

    def test_matched_deepening_and_lifting(self):
        for key in controls.IDS:
            for values in _settings():
                b, t = controls.encode(key, values)
                for stops in (-.5, -.25, -.01, .01, .25, .5):
                    try:
                        matched = controls.matched(key, values, stops)
                    except ValueError:
                        # Every design must admit small movements from reset.
                        if not values and abs(stops) == .01:
                            raise
                        continue
                    after = _edits(values, matched)
                    b1, t1 = controls.encode(key, after)
                    self.assertAlmostEqual(b, b1, places=10)
                    self.assertGreater(stops * (t1 - t), 0.)
                    factor = controls.curve(values)[3][0] / controls.curve(after)[3][0]
                    self.assertAlmostEqual(math.log2(factor), stops, places=10)

    def test_unavailable_edits(self):
        with self.assertRaises(ValueError):
            controls.encode("unknown", {})
        for key in controls.IDS:
            b, t = controls.encode(key, {})
            (bmin, bmax), (tmin, tmax) = controls.limits(key, {})
            for value in (bmin - .01, bmax + .01, math.nan, math.inf, False):
                with self.assertRaises(ValueError):
                    controls.decode(key, {}, value, t)
            for value in (tmin - .01, tmax + .01, math.nan, math.inf, False):
                with self.assertRaises(ValueError):
                    controls.decode(key, {}, b, value)
            with self.assertRaises(ValueError):
                controls.encode(key, {sh.LOW: 10.5, "input_midtones_ev": -7.})
            with self.assertRaises(ValueError):
                controls.matched(key, {}, 30.)
        low = controls.limits("current", {})[1][0]
        with self.assertRaises(ValueError):
            controls.matched("fixed-input-1", {sh.LOW: low}, .1)
