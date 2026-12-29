"""Check the standalone DCTL review hosts on synthetic XYZ inputs."""
import os
import subprocess
import unittest

import numpy as np

from color_tools.color_core import linear


GAMUTS = {"rec709": "Linear Rec.709", "ap1": "ACEScg"}


def samples(gamut):
    space = GAMUTS[gamut]
    to_d65 = linear.bradford(linear.SPACES[space][1], linear.D65)
    to_xyz = linear.mm(to_d65, linear.rgb_to_xyz(space))
    # Include a gray triplet, then three probes with one negative channel
    # each. These are outside the selected cone even at moderate luminance.
    rgb = np.array([[.2, .2, .2], [.85, .01, -.25], [-.12, .6, .09], [.32, -.04, .8]])
    return (rgb @ np.asarray(to_xyz).T).astype("<f4")


def evaluate(host, xyz, *args):
    result = subprocess.run([os.environ[host], *map(str, args)], input=xyz.tobytes(), capture_output=True)
    if result.returncode != 0:
        raise AssertionError(f"{host} {args} failed: {result.stderr.decode()}")
    pixels = np.frombuffer(result.stdout, dtype="<f4").reshape(xyz.shape)
    if not np.isfinite(pixels).all():
        raise AssertionError(f"{host} produced nonfinite pixels")
    return pixels


class GradeVariantTests(unittest.TestCase):
    def test_ray_uses_the_existing_shoulder_and_zero_density_path(self):
        for gamut in GAMUTS:
            xyz = samples(gamut)
            xyz = np.concatenate([xyz, -xyz, np.zeros((1, 3), dtype="<f4")])
            for host, before, after in (
                ("HOST_B16", ["original", .72, .55], []),
                ("HOST_B17", ["D", 1, .55, .25, .75], ["shared"]),
                ("HOST_B18", ["power", .72, .55, -.75], []),
            ):
                with self.subTest(gamut=gamut, host=host):
                    original = evaluate(host, xyz, gamut, *before, 0., 0., *after)
                    reset = evaluate(host, xyz, gamut, *before, 0., 0., *after, "ray")
                    np.testing.assert_array_equal(reset, original)
                    for d in (-.35, .35):
                        ray = evaluate(host, xyz, gamut, *before, d, 0., *after, "ray")
                        np.testing.assert_array_equal(ray[-1], xyz[-1])
                        np.testing.assert_array_equal(ray[0], xyz[0])
                        self.assertGreater(np.max(abs(ray[1:4] - original[1:4])), 1.e-5)

    def test_b18_shared_and_ray_use_the_same_half_power_geometry_as_b16(self):
        for gamut in GAMUTS:
            xyz = samples(gamut)
            for density in (-.35, .35):
                with self.subTest(gamut=gamut, density=density):
                    common = [gamut, "original", .72, .55, 0., density, 0.]
                    shared = evaluate("HOST_B18", xyz, *common, "shared")
                    other = evaluate("HOST_B16", xyz, gamut, "shared", .72, .55, density, 0.)
                    np.testing.assert_allclose(other, shared, atol=2e-6, rtol=2e-6)
                    ray = evaluate("HOST_B18", xyz, *common, "ray")
                    check = evaluate("HOST_B16", xyz, gamut, "shared", .72, .55, density, 0., "ray")
                    np.testing.assert_allclose(check, ray, atol=2e-6, rtol=2e-6)
                    self.assertGreater(np.max(abs(ray - shared)), 1.e-5)

    def test_ray_rejects_unavailable_density_slices(self):
        process = subprocess.run([os.environ["HOST_B18"], "rec709", "original", ".72",
                                  ".55", "0", ".3", "0", "ray"], input=b"", capture_output=True)
        self.assertNotEqual(process.returncode, 0)

    def test_b16_original_agrees_with_b18_original(self):
        for gamut in GAMUTS:
            xyz = samples(gamut)
            for density in (-.65, .65):
                with self.subTest(gamut=gamut, density=density):
                    original = evaluate("HOST_B16", xyz, gamut, "original", .72, .55, density, 0.)
                    b18 = evaluate("HOST_B18", xyz, gamut, "original", .72, .55, 0., density, 0.)
                    # The two half-power implementations use different float32 arithmetic.
                    np.testing.assert_allclose(original, b18, rtol=2e-6, atol=2e-6)

    def test_b16_density_path_picker(self):
        for gamut in GAMUTS:
            xyz = samples(gamut)
            without_density = [
                evaluate("HOST_B16", xyz, gamut, path, .72, .55, 0., 0.) for path in ("original", "shared")
            ]
            np.testing.assert_array_equal(without_density[0], without_density[1])
            for density in (-.65, .65):
                with self.subTest(gamut=gamut, density=density):
                    original, shared = [
                        evaluate("HOST_B16", xyz, gamut, path, .72, .55, density, 0.)
                        for path in ("original", "shared")
                    ]
                    np.testing.assert_allclose(original[0], shared[0], atol=2e-6, rtol=0.)
                    self.assertGreater(np.max(abs(original[1:] - shared[1:])), 1e-4)

    def test_b17_a_and_b_have_matching_parameterizations(self):
        for gamut in GAMUTS:
            xyz = samples(gamut)
            for path in ("original", "shared"):
                with self.subTest(gamut=gamut, path=path):
                    defaults = [evaluate("HOST_B17", xyz, gamut, model, 1, .65, .25, 0., .65, 0., path)
                                for model in ("A", "B")]
                    np.testing.assert_array_equal(defaults[0], defaults[1])
                    # B at Protection .4 and Edge .25 leaves headroom .2625
                    # with a .6 span. A needs retention 1 - .2625/.6 = .5625.
                    a = evaluate("HOST_B17", xyz, gamut, "A", 1, .4, .5625, 0., .65, 0., path)
                    b = evaluate("HOST_B17", xyz, gamut, "B", 1, .4, .25, 0., .65, 0., path)
                    np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-6)
                    self.assertGreater(np.max(abs(a[1:] - defaults[0][1:])), 1e-4)

    def test_b17_shape_and_tail_change_outside_gamut(self):
        for gamut in GAMUTS:
            xyz = samples(gamut)
            for model in ("C", "D"):
                for path in ("original", "shared"):
                    with self.subTest(gamut=gamut, model=model, path=path):
                        low, medium, high = [
                            evaluate("HOST_B17", xyz, gamut, model, 1, .55, .25, shape, 0., 0., path)
                            for shape in (-.75, 0., .75)
                        ]
                        np.testing.assert_array_equal(low[0], high[0])
                        self.assertGreater(np.max(abs(low[1:] - medium[1:])), 1e-4)
                        self.assertGreater(np.max(abs(high[1:] - medium[1:])), 1e-4)
                        self.assertGreater(np.max(abs(low[1:] - high[1:])), 1e-4)

    def test_b18_full_and_bypass_use_the_dctl_picker(self):
        for gamut in GAMUTS:
            with self.subTest(gamut=gamut):
                xyz = samples(gamut)
                full = evaluate("HOST_B18", xyz, gamut, "full", .72, .55, .75, .65, 0.)
                original = evaluate("HOST_B18", xyz, gamut, "original", 1., .55, 0., .65, 0.)
                np.testing.assert_array_equal(full, original)
                bypass = evaluate("HOST_B18", xyz, gamut, "bypass", .72, .55, .75, .65, 0.)
                np.testing.assert_array_equal(bypass, xyz)
