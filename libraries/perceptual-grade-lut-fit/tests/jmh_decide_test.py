"""Exercise conditional PG slider room and the frozen rounding decision."""
import json
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import b02_color, jmh_decide, ok_model, pg01_spec as spec


def _layout(key, mean=0., worst=None, *, grade=0, blocked=0, output=0, fine=0, refined=0, special=0):
    rows = []
    if worst is None:
        worst = mean
    for i in range(9):
        # Different baseline losses expose averaging raw losses in place of changes.
        loss = (i + 1.) * (1. + (worst if i == 0 else (9. * mean - worst) / 8.) / 100.)
        travel = {}
        if i == 8:
            for scope, kind, count in (("grade", "endpoint", grade), ("grade", "blocked", blocked),
                                       ("output", "endpoint", output), ("grade", "near", 1)):
                for j in range(count):
                    travel[f"{scope}-{kind}-{j}"] = dict(scope=scope, status=kind)
        rows.append(dict(grade=f"look-{i}", mode="xyz" if i < 2 else "aces", steps=500,
                         losses=dict(holdout=dict(mix=loss), validation=dict(mix=100. - loss)),
                         travel_status=travel, inverse_error=1.e-5))
    return dict(id=key, fits=rows, regional=dict(widths=[.2, .25, .3, .2], valid=True),
                fine=list(range(fine)), refined=list(range(refined)), special=list(range(special)))


def _rank(*models):
    return jmh_decide.decide([_layout("pg", 23.), _layout("free", -8.), _layout("fixed"), *models])


class DecisionTests(unittest.TestCase):
    def test_percentage_gates_are_inclusive_and_paired_with_fixed(self):
        winner = _layout("round-1", 2., 10.)
        winner["fits"].reverse()
        result = _rank(winner, _layout("round-2", 2.01), _layout("round-3", -3., 10.1))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["selected"], "round-1")
        self.assertEqual(result["ranking"], ["round-1", "round-2", "round-3"])
        record = result["comparisons"]["round-1"]
        self.assertEqual(record["worst_grade"], "look-0")
        self.assertAlmostEqual(record["mean"], 2.)
        self.assertAlmostEqual(record["worst"], 10.)
        self.assertAlmostEqual(record["changes"]["look-8"], 1.)
        self.assertEqual(record["near"], 1)
        self.assertFalse(result["comparisons"]["fixed"]["eligible"])

    def test_grade_pressure_then_close_band_and_ties(self):
        entries = [
            _layout("round-1", -5., grade=1), _layout("round-2", -4., blocked=1),
            _layout("round-3", -.5, output=1), _layout("round-4", .5, fine=2),
            _layout("round-5", .501), _layout("round-6", .5, fine=2, special=1),
            _layout("round-7", .5, fine=2, special=2, refined=1),
        ]
        result = _rank(*entries)
        self.assertEqual(result["selected"], "round-6")
        self.assertEqual(result["ranking"], [f"round-{i}" for i in (6, 4, 7, 3, 5, 1, 2)])
        self.assertEqual(_rank(*reversed(entries)), result)

    def test_misses_ordered_by_combined_excess_without_promotion(self):
        a = _layout("round-1", 2.5, 11.)
        b = _layout("round-2", -5., 11.4)
        c = _layout("round-3", 3.3, 9.)
        result = _rank(a, b, c)
        self.assertIsNone(result["selected"])
        self.assertEqual(result["ranking"], ["round-3", "round-2", "round-1"])
        a["regional"]["widths"][0] = .05
        self.assertIn("Regional geometry", _rank(a)["comparisons"]["round-1"]["reasons"])
        a["fits"][0]["mode"], a["fits"][-1]["mode"] = "aces", "xyz"
        with self.assertRaises(ValueError):
            _rank(a)
        b["fits"][0]["steps"] = 499
        with self.assertRaises(ValueError):
            _rank(b)
        c["fits"][0]["losses"]["holdout"]["mix"] = float("nan")
        with self.assertRaises(ValueError):
            _rank(c)


class PhysicalTests(unittest.TestCase):
    def setUp(self):
        self.d = ok_model.design("jmh")

    def test_true_heading_plane_and_white_polygon(self):
        controls = dict(spec.DEFAULTS, cr_heading=180., yb_heading=-180.)
        travel = jmh_decide.travel(self.d, controls)
        # Independently form the Cb/Cr coordinates of the two bar references.
        kr, _, kb = spec.REC709_LUMA
        red = np.array([-kr / spec.CB_SCALE, .5])
        blue = np.array([.5, -kb / spec.CR_SCALE])
        gap = (np.arctan2(*red[::-1]) - np.arctan2(*blue[::-1])) % np.pi / (2. * np.pi)
        for name, expected in (("cr_heading", [gap, .5 - gap]), ("yb_heading", [.5 - gap, gap])):
            self.assertEqual(travel[name]["status"], "interior")
            np.testing.assert_allclose(travel[name]["room"], expected, atol=1.e-14)
        controls["cr_heading"] -= 360. * gap
        with self.assertRaises(ValueError):
            jmh_decide.travel(self.d, controls)
        x = spec.DEFAULTS["source_x"] + spec.LIMITS["source_x"][1] * travel["source_x"]["room"][1]
        white = jmh_decide.travel(self.d, dict(spec.DEFAULTS, source_x=x))
        self.assertEqual(white["source_x"]["status"], "blocked")
        with self.assertRaises(ValueError):
            jmh_decide.travel(self.d, dict(spec.DEFAULTS, source_x=x + .001))
        with self.assertRaises(ValueError):
            jmh_decide.travel(self.d, dict(spec.DEFAULTS, cr_spread=-100.))

    def test_conditional_j_gap_and_warp_seam(self):
        d = self.d
        low = 1.
        mid = ok_model.nits(ok_model.neutral(low, d.space) + spec.MIN_TONE_GAP, d.space)
        controls = {k: spec.DEFAULTS[k] for k in spec.GRADE_NAMES}
        controls.update(input_low_midtones_ev=np.log2(low / d.reset[9]),
                        input_midtones_ev=np.log2(float(mid) / d.reset[10]))
        controls.update({f"warp_radial_hue_offset_{k}": 180. for k in spec.HUES})
        status = jmh_decide.travel(d, controls)
        self.assertEqual(len(status), 61)
        self.assertEqual(status["input_low_midtones_ev"]["status"], "blocked")
        self.assertEqual(status["input_midtones_ev"]["status"], "blocked")
        self.assertEqual(status["warp_radial_hue_offset_red"]["status"], "interior")
        controls["warp_radial_hue_offset_yellow"] = 120. + d.hue_gap + 1.e-8
        status = jmh_decide.travel(d, controls)
        for hue in ("red", "yellow"):
            self.assertEqual(status["warp_radial_hue_offset_" + hue]["status"], "blocked")
        controls["warp_radial_hue_offset_yellow"] = 119.
        with self.assertRaises(ValueError):
            jmh_decide.travel(d, controls)

    def test_inactive_output_and_warp_protection(self):
        controls = dict(spec.DEFAULTS, compression_knee=0., compression_density=1.,
                        warp_neutral_protection=1.5, white_contrast=2.7)
        travel = jmh_decide.travel(self.d, controls)
        self.assertEqual(travel["compression_strength"]["status"], "default")
        self.assertEqual(travel["merged_black_level"]["status"], "default")
        self.assertEqual(travel["white_contrast"]["status"], "near")
        for name in ("compression_knee", "compression_density", "warp_neutral_protection"):
            self.assertEqual(travel[name]["status"], "inactive")
        controls.update(compression_strength=1., warp_exposure_stops_green=.1)
        travel = jmh_decide.travel(self.d, controls)
        for name in (*spec.OUTPUT_NAMES, "warp_neutral_protection"):
            self.assertEqual(travel[name]["status"], "endpoint")

    def test_raw_stop_curvature_and_conditional_widths(self):
        layout = list(self.d.layout)
        layout[9:13] = [.1, .16, .35, .65]
        result = jmh_decide.regional(ok_model.design("jmh", layout))
        self.assertTrue(result["valid"])
        curvature = jax.grad(jax.grad(lambda t: 2. * b02_color._smooth_ramp(*layout[9:12], t)))
        self.assertAlmostEqual(float(curvature(.13)), result["peak_curvature"])
        self.assertGreater(result["peak_curvature"], 15.)
        layout[10] = .15
        self.assertTrue(jmh_decide.regional(ok_model.design("jmh", layout))["valid"])
        layout[10] = .14
        self.assertFalse(jmh_decide.regional(ok_model.design("jmh", layout))["valid"])
