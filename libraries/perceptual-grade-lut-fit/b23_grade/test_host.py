"""Exercise the B23 host against the unmodified B22 Resolve entry point."""
import os
import subprocess
import unittest

import numpy as np

from tests.support import oracle


GAMUTS = {"rec709": 4, "ap1": 2}
XYZ = np.array([
    [.18, .18, .18], [.67, .30, .02], [.14, .043, .88], [0., 0., 0.],
    [3., 1., .2], [-.16, .23, .63], [-.09, -.07, -.04], [1.e-6, 2.e-6, 5.e-6],
    [15., 24., 51.], [2., 1., .05], [.25, .18, .04],
], dtype="<f4")


def stream(args, data, check=True):
    return subprocess.run([os.environ["HOST"], *map(str, args)], input=data, capture_output=True, check=check)


def render(gamut, strength, knee, softness, density):
    result = stream([gamut, strength, knee, softness, density], XYZ.tobytes())
    return np.frombuffer(result.stdout, dtype="<f4").reshape(XYZ.shape)


def chart(xyz):
    return oracle.run(xyz, enter_only=True).astype(np.float64)


def chroma(points):
    return np.hypot(points[:, 1], points[:, 2])


class SoftnessHostTests(unittest.TestCase):
    def test_baseline_is_bit_identical_to_b22(self):
        for gamut, mode in GAMUTS.items():
            for strength, knee, density in ((.72, .55, 0.), (.6, .3, -.35), (1., .65, .35),
                                            (1., .99999, -.613), (.2, 0., 1.)):
                with self.subTest(gamut=gamut, density=density):
                    expected = oracle.run(XYZ, dict(ui_mode=mode, ui_compression_strength=strength,
                                                    ui_compression_knee=knee, ui_compression_density=density))
                    self.assertEqual(render(gamut, strength, knee, .75, density).tobytes(), expected.tobytes())

    def test_power_curve_and_ordering(self):
        # At zero Knee and full Strength, B22 gives C' = C/(1+sqrt(C/B))^2.
        # Recover its exact effective boundary from the independent DCTL host.
        c = chroma(chart(XYZ))
        for gamut, mode in GAMUTS.items():
            b22 = oracle.run(XYZ, dict(ui_mode=mode, ui_compression_strength=1., ui_compression_knee=0.))
            measured = chroma(chart(b22))
            active = (c > 1.) & (measured > 0.)
            ratio = (np.sqrt(c[active] / measured[active]) - 1.) ** 2
            self.assertLess(ratio.min(), .55)
            self.assertGreater(ratio.max(), 1.)
            capacity = c[active] / ratio
            x = np.maximum(0., (ratio - .55) / .45)
            previous = ratio
            for q in (.3, .75, .875):
                with self.subTest(gamut=gamut, softness=q):
                    p = -np.log(2.) / np.log1p(-q)
                    target = np.minimum(.55, ratio) + .45 * x / (1. + x**p)**(1. / p)
                    expected = .28 * ratio + .72 * target
                    xyz = render(gamut, .72, .55, q, 0.)
                    output = chroma(chart(xyz))[active] / capacity
                    np.testing.assert_allclose(output, expected, rtol=3.e-5, atol=1.e-5)
                    np.testing.assert_array_equal(xyz[active][ratio < .55], XYZ[active][ratio < .55])
                    self.assertTrue(np.all(output <= previous + 1.e-5))
                    self.assertTrue(np.all(np.diff(output[np.argsort(ratio)]) >= -1.e-5))
                    previous = output

    def test_density_direction_and_bypass(self):
        for gamut in GAMUTS:
            for q in (.3, .875):
                dark, flat, light = [abs(chart(render(gamut, .72, .55, q, d))[:, 0]) for d in (.35, 0., -.35)]
                self.assertTrue(np.all(dark <= flat + .001) and np.any(dark < flat - .1))
                self.assertTrue(np.all(flat <= light + .001) and np.any(flat < light - .1))
                data = XYZ.tobytes() * 500
                self.assertEqual(stream([gamut, 0., .55, q, .35], data).stdout, data)

    def test_reject_invalid_arguments_and_pixels(self):
        args = ["ap1", .72, .55, .3, 0.]
        for i, invalid in enumerate(["709", 1.1, 1., "nan", -.614]):
            changed = args.copy()
            changed[i] = invalid
            self.assertNotEqual(stream(changed, bytes(12), check=False).returncode, 0)
        for invalid in (bytes(11), np.array([np.nan, .2, .3], dtype="<f4").tobytes()):
            self.assertNotEqual(stream(args, invalid, check=False).returncode, 0)
