"""One-winding Warp, constant lightness and final-hue exposure."""
import unittest
from dataclasses import replace

import numpy as np

from color_tools.kernel.warp6 import (
    ANCHOR_DEGREES, FIELD_RANGES, Warp6Settings, apply_state, certificate,
    expose, project, project_pair, sectors,
)


def wheel(degrees, j=48., radius=20.):
    radians = np.radians(degrees)
    return np.stack((np.full_like(radians, j), radius*np.cos(radians), radius*np.sin(radians)), axis=-1)


def angle(chart):
    return np.rad2deg(np.arctan2(chart[..., 2], chart[..., 1]))


class Warp6Tests(unittest.TestCase):
    def test_exact_hue_knots_and_midpoints(self):
        grade = Warp6Settings(radial_hue_offset=(20., -20., 30., 10., -15., 20.),
                              midpoint_hue=(-90., -25., 0., 25., 90., 10.))
        knots = np.array(ANCHOR_DEGREES)
        expected = knots + grade.radial_hue_offset
        gaps = np.diff(np.r_[expected, expected[0] + 360.])
        mid = expected + gaps*(.5 + .005*np.array(grade.midpoint_hue))
        for start, destination in ((knots, expected), (knots + 30., mid)):
            moved = apply_state(wheel(start), grade)
            np.testing.assert_allclose((angle(moved) - destination + 180.) % 360., 180., atol=1.e-10)

    def test_single_winding_and_wrapped_rotation(self):
        settings = Warp6Settings(radial_hue_offset=(170., -170., -145., -155., -175., 165.))
        self.assertTrue(certificate(settings))
        moved = apply_state(wheel(np.linspace(-180., 180., 3601)), settings)
        self.assertTrue(np.all(np.diff(np.unwrap(np.radians(angle(moved)))) > 0.))
        for first in (60., 80., 175.):
            crossed = Warp6Settings(radial_hue_offset=(first, 0., 0., 0., 0., 0.))
            self.assertFalse(certificate(crossed))
            with self.assertRaises(ValueError):
                sectors(crossed)

    def test_signed_hdr_round_trip_all_hue_seams(self):
        grade = Warp6Settings(radial_density=(-95., 150., 0., 50., 100., -40.),
                              midpoint_density=(-1., .5, 1., -.2, .3, 1.),
                              radial_hue_offset=(20., -20., 30., 10., -15., 20.),
                              midpoint_hue=(-90., -25., 0., 25., 90., 10.))
        for j in (-1200., -24., 0., 65., 1050.):
            original = wheel(np.linspace(-180., 180., 3601), j)
            moved = apply_state(original, grade)
            radius = np.hypot(moved[:, 1], moved[:, 2])
            np.testing.assert_allclose(moved[:, 0]**2 + 50.*radius, j**2 + 50.*20., rtol=1.e-12)
            np.testing.assert_array_equal(np.sign(moved[:, 0]), np.sign(original[:, 0]))
            np.testing.assert_allclose(apply_state(moved, grade, invert=True), original, atol=5.e-10)

    def test_density_knots_and_compensated_brightness(self):
        grade = Warp6Settings(radial_density=(50., -50., 100., -40., 0., -5.),
                              midpoint_density=(1., -1., 0., -.5, .5, .25))
        gain = 1. + .01*np.array(grade.radial_density)
        mid = np.sqrt(gain*np.roll(gain, -1))*np.exp2(grade.midpoint_density)
        for t, expected in ((0., gain), (15., .5*(gain+mid)), (30., mid), (45., .5*(mid+np.roll(gain, -1)))):
            original = wheel(np.array(ANCHOR_DEGREES) + t)
            moved = apply_state(original, grade)
            radius = np.hypot(moved[:, 1], moved[:, 2])
            np.testing.assert_allclose(radius/moved[:, 0], expected * 20./48.)
            np.testing.assert_allclose(moved[:, 0]**2 + 50.*radius, 48.**2 + 50.*20.)
            self.assertTrue(np.all(moved[expected > 1., 0] < 48.))
            self.assertTrue(np.all(moved[expected < 1., 0] > 48.))

    def test_final_hue_exposure_and_neutral_protection(self):
        grade = Warp6Settings(exposure_stops=(1., -1., 0., .2, -.3, .5), neutral_protection=.25,
                              radial_hue_offset=(60.,) * 6)
        original = wheel([30., 60., 90., 0.], j=80.)
        moved = apply_state(original, grade)
        exposed = expose(moved, grade)
        np.testing.assert_allclose(exposed[:, 0] / 80., np.exp2(np.array([-1., -.5, 0., 0.])*.5))
        np.testing.assert_allclose(expose(exposed, grade, inverse=True), moved)
        gray = np.array([[0., 0., 0.], [1000., 0., 0.], [-12., 0., 0.]])
        np.testing.assert_array_equal(expose(gray, grade), gray)

    def test_clamps_only_the_authored_hue_and_remains_certified_in_rna(self):
        base = Warp6Settings(exposure_stops=(.2,) * 6)
        for index in range(6):
            for sign in (-1., 1.):
                grade = project_pair(base, active_fields=('radial_hue_offset', 'radial_density'),
                                     active_index=index, requested=(180.*sign, 200.))
                self.assertTrue(certificate(grade))
                self.assertTrue(59.99 < sign*grade.radial_hue_offset[index] < 60.)
                self.assertEqual(grade.radial_density[index], 150.)
                self.assertEqual(grade.exposure_stops, base.exposure_stops)
                self.assertEqual(np.count_nonzero(grade.radial_hue_offset), 1)
                self.assertEqual(project(grade), grade)

    def test_all_authored_ranges_and_nonfinite_rejection(self):
        base = Warp6Settings()
        for name, (low, high) in FIELD_RANGES.items():
            for value in (low, high):
                result = project(base, active_field=name, active_index=2, requested=value)
                self.assertTrue(certificate(result))
                self.assertTrue(low <= result.field(name)[2] <= high)
            with self.assertRaises(ValueError):
                replace(base, **{name: (np.nan,) * 6})
        for protection in (.008, 1.5):
            self.assertTrue(certificate(Warp6Settings(neutral_protection=protection)))
        for protection in (.007, 1.51):
            with self.assertRaises(ValueError):
                Warp6Settings(neutral_protection=protection)
