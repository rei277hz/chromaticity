"""Check joint coordinates, complete physical range and continuous edit paths."""
from itertools import product
import math
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import jmh_controls as mc, jmh_joint as joint, jmh_shadow as sh


FIELDS = (sh.LOW, "shadow_contrast", "midtone_contrast")


def _settings():
    yield {}
    yield sh.mixed(sh.design("current"))
    for row in sh.frozen()["model"]["fits"]:
        yield row["controls"]


def _tone(curve, inputs):
    x, y, rates, slopes = curve
    i = np.searchsorted(x[1:-1], inputs, side="right")
    t = (inputs - x[i]) / np.diff(x)[i]
    r, a, b = rates[i], slopes[i], slopes[i + 1]
    cross = t * (1. - t)
    z = (r * t**2 + a * cross) / (r + (a + b - 2. * r) * cross)
    return y[i] + np.diff(y)[i] * z


class JointTests(unittest.TestCase):
    def test_grid_and_reset(self):
        self.assertEqual(len(set(joint.IDS)), 102)
        self.assertEqual(len(set(map(joint.label, joint.IDS))), 102)
        for key in joint.IDS:
            spec = joint.info(key)
            if spec["q"] == 0.:
                self.assertEqual(spec["family"], "bounded")
            self.assertEqual(joint.encode(key, {}), (0., 0., 0.))
            self.assertEqual(joint.decode(key, {}, 0., 0., 0.), dict.fromkeys(FIELDS, 0.))
            for control, step in product(("brightness", "toe"), (-.01, .01)):
                joint.matched(key, {}, control, step)

    def test_entire_original_domain_including_contrast_limits(self):
        for mid in (*mc._MID_EV, 0., math.log2(50. / mc._MID_N)):
            base = dict(input_midtones_ev=mid, white_contrast=.75)
            lo, hi = mc.limits("current", base)[1]
            for ev, c, contrast in product((lo, 0., hi - 1.e-6, hi), (-3., 0., 3.), (-3., -1., 0., 2., 3.)):
                point = base | dict(zip(FIELDS, (ev, c, contrast), strict=True))
                for key in joint.IDS:
                    ui = joint.encode(key, point)
                    # Decode from a different starting point. No original
                    # physical coordinate may be cached by the map.
                    new = joint.decode(key, base, *ui)
                    self.assertEqual(new["white_contrast"], base["white_contrast"])
                    for name in FIELDS:
                        self.assertAlmostEqual(new[name], point[name], delta=1.e-10, msg=(key, point, ui))

    def test_physical_axes_and_matched_edits(self):
        for values in _settings():
            before = mc.curve(values)
            x, m = before[0][1:3]
            y, mid = before[1][1:3]
            ref = mc.curve(values | {sh.LOW: 0., "shadow_contrast": 0.})
            inputs = np.r_[np.geomspace(.0001, m, 95), x]
            original = _tone(before, inputs)
            for key in joint.IDS:
                spec = joint.info(key)

                def axes(curve):
                    u = curve[0][1] / m
                    d = curve[-1][1] * m / (mid - y)
                    g = u if spec["family"] == "bounded" else u / (1. - u)
                    return math.asinh(d - spec["q"] * g), math.log2((u + spec["a"]) * d)

                f, z = axes(before)
                f0, z0 = axes(ref)
                ui = joint.encode(key, values)
                self.assertAlmostEqual(ui[0], (f - f0) / math.log(2.), places=11)
                self.assertAlmostEqual(ui[1], z - z0, places=11)
                new = joint.decode(key, values, *ui)
                for name in FIELDS:
                    self.assertAlmostEqual(new[name], values.get(name, 0.), places=10)
                for control, step in product(("brightness", "toe"), (-.5, -.25, .25, .5)):
                    try:
                        moved = joint.matched(key, values, control, step)
                    except ValueError:
                        if not values:
                            raise
                        continue
                    sign = step if control == "brightness" else -step
                    after = mc.curve(moved)
                    self.assertAlmostEqual(math.log2(x / after[0][1]), sign, places=10)
                    other = joint.encode(key, moved)
                    i = int(control == "toe")
                    self.assertGreater(step * (other[i] - ui[i]), 0.)
                    self.assertAlmostEqual(other[1 - i], ui[1 - i], places=10)
                    self.assertAlmostEqual(other[2], ui[2], places=10)
                    self.assertGreaterEqual(np.min(np.sign(sign) * (_tone(after, inputs) - original)), -1.e-10)
                    if spec["pin"] and -1. <= ui[2] <= 2.:
                        self.assertAlmostEqual(after[-1][2], before[-1][2], places=11)
                    if not spec["pin"]:
                        self.assertEqual(moved["midtone_contrast"], values.get("midtone_contrast", 0.))
                    undo = joint.matched(key, moved, control, -step)
                    for name in FIELDS:
                        self.assertAlmostEqual(undo[name], values.get(name, 0.), places=10)

    def test_pin_is_smooth_and_preserves_endpoints(self):
        key = "bounded-0-0-pin"
        for x in (mc._j(.00125), mc._MID - .1):
            values = {sh.LOW: math.log2(mc._n(x) / mc._LOW_N)}
            b, t, _ = joint.encode(key, values)
            def convert(M):
                out = joint.decode(key, values, b, t, M)
                self.assertAlmostEqual(joint.encode(key, out)[2], M, places=11)
                return out["midtone_contrast"]
            result = [convert(t) for t in np.linspace(-3., 3., 101)]
            self.assertTrue(np.all(np.diff(result) > 0.))
            self.assertEqual((result[0], result[-1]), (-3., 3.))
            for edge in (-1., 2.):
                for step in (-1.e-6, 1.e-6):
                    self.assertAlmostEqual((convert(edge + step) - convert(edge)) / step, 1., delta=1.e-5)

    def test_illegal_paths_between_legal_endpoints(self):
        # Construct two legal settings on opposite sides of an interior
        # maximum with contrast just above the allowed three stops.
        v = (mc._MID - mc._LOW) / mc._LOW
        for control, a, start, end in (("brightness", .25, .1, .9), ("toe", 0., .90, .995)):
            key = f"bounded-0-{a:g}-free"
            i = int(control == "toe")
            peak = v / (1. + v) if i else math.sqrt(a * a + (2. * v * a - 1.) / (v + 1.)) - a
            def factor(u):
                p = 1. + 2. * v * u - (v + 1.) * u**2
                return p if i else p / (u + a)
            scale = 24. / (.5 * (factor(peak) + max(factor(start), factor(end))))
            def point(u):
                return {sh.LOW: math.log2(mc._n(u * mc._MID) / mc._LOW_N),
                        "shadow_contrast": math.log2(scale * factor(u) / 3.)}
            initial, final = point(start), point(end)
            ui = list(joint.encode(key, initial))
            ui[i] = joint.encode(key, final)[i]
            with self.assertRaises(ValueError):
                joint.decode(key, initial, *ui)
            with self.assertRaises(ValueError):
                joint.matched(key, initial, control, math.log2(end / start) * (1. if i else -1.))

    def test_blocked_directions_and_invalid_input(self):
        with self.assertRaises(ValueError):
            joint.info("secant-0-0-pin")
        for key in joint.IDS:
            with self.assertRaises(ValueError):
                joint.matched(key, {}, "fake", .1)
            for step in (False, math.nan, math.inf, -1.e5, 1.e5):
                for name in ("toe", "brightness"):
                    with self.assertRaises(ValueError):
                        joint.matched(key, {}, name, step)
                for i in range(3):
                    ui = [0., 0., 0.]
                    ui[i] = step
                    with self.assertRaises(ValueError):
                        joint.decode(key, {}, *ui)
            with self.assertRaises(ValueError):
                joint.matched(key, {"shadow_contrast": 3.}, "toe", .2)
