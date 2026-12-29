"""B25 physical control travel and frozen Grade diagnostics."""
import json
import unittest
from dataclasses import replace

import numpy as np

from color_tools.perceptual_grade_lut_fit import a02_spec, b25_audit, b25_model as model, f9_model


def travel(d, z, mode="aces"):
    theta = np.asarray(model.decode(z, d.mask(mode), d))
    return b25_audit._controls(d, mode, z, theta, model.controls(d, theta, mode))


class AuditTests(unittest.TestCase):
    def test_resolve_labels_and_degrees(self):
        d = model.design()
        z = d.origin.copy()
        i = f9_model._ANCHORS[3]
        z[i] = .625, .7, .55, .4, .55
        records = travel(d, z)
        common = {r["name"] for r in a02_spec.controls() if r["stage"] in ("Linear", "Toning", "Warp")}
        expected = common | {"input_low_midtones_ev", "input_midtones_ev", "input_highlights_ev",
                             "midtone_contrast", "shadow_contrast", "merged_black_level",
                             "saturation_contrast", "saturation_stops", "shadow_saturation",
                             "highlight_saturation", "compression_strength", "compression_knee",
                             "compression_density"}
        self.assertEqual(set(records), expected)
        self.assertAlmostEqual(records["warp_exposure_stops_cyan"]["value"], .5)
        self.assertAlmostEqual(records["warp_radial_density_cyan"]["value"], 76.5)
        self.assertAlmostEqual(records["warp_midpoint_hue_cyan_blue"]["value"], 9.)
        self.assertAlmostEqual(records["warp_midpoint_density_cyan_blue"]["value"], -.2)
        cyan = records["warp_radial_hue_offset_cyan"]
        self.assertAlmostEqual(cyan["value"], 18.)
        np.testing.assert_allclose(cyan["room"], (np.array([78., 42.]) - d.hue_gap) / 360.)

    def test_cyclic_offsets_and_coupled_floor(self):
        d = model.design()
        z = d.origin.copy()
        hue = f9_model._ANCHORS[:, 2]
        z[hue] = 1.
        z[10] = 0.
        records = travel(d, z)
        self.assertEqual(records["input_midtones_ev"]["status"], "blocked")
        self.assertEqual(records["input_low_midtones_ev"]["status"], "blocked")
        self.assertEqual(records["cr_heading"]["status"], "interior")
        self.assertEqual(records["yb_heading"]["status"], "interior")
        self.assertEqual(sum(row["cyclic"] for row in records.values()), 8)
        for row in records.values():
            if row["cyclic"]:
                self.assertGreater(min(row["room"]), .05)
        z[hue] = .5
        z[hue[1]] += (d.hue_gap + 1.e-8 - 60.) / 360.
        records = travel(d, z)
        self.assertEqual(sum(r["cyclic"] and r["status"] == "blocked" for r in records.values()), 2)

    def test_deliberate_bypasses_and_endpoint(self):
        d = model.design()
        z = d.origin.copy()
        z[model.OUTPUT] = 0., 0., 1.
        records = travel(d, z)
        self.assertEqual(records["compression_strength"]["status"], "default")
        self.assertEqual(records["compression_knee"]["status"], "inactive")
        self.assertEqual(records["compression_density"]["status"], "inactive")
        self.assertEqual(records["merged_black_level"]["status"], "default")
        self.assertEqual(records["warp_neutral_protection"]["status"], "inactive")
        z[model.STRENGTH] = 1.
        z[0] = 0.
        records = travel(d, z)
        for name in ("compression_strength", "compression_knee", "compression_density", "exposure"):
            self.assertEqual(records[name]["status"], "endpoint")
        self.assertEqual(len(travel(d, z, "xyz")), 60)

    def test_signed_open_replay_and_numerics(self):
        d = replace(model.design(), saturation=(.05, .3, .55, .775, 1.))
        scene = np.array([[0., 0., 0.], [.1, .5, .7], [-.12, .03, .2], [1., 1., 1.], [16., 8., 2.]])
        z = d.origin.copy()
        z[model.OUTPUT] = 1., .55, 1.
        z[list(d.regional_indices)] = .3, .7
        rows = [dict(mode="aces", grade="display", unit=z.tolist())]
        result = b25_audit.audit(d, rows, scene)
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["output_endpoints"], 2)
        self.assertEqual(result["grade_endpoints"], 0)
        self.assertEqual(result["grade_blocked"], 0)
        self.assertEqual(result["roundtrip_failures"], 0)
        self.assertTrue(result["regional"]["unblended"])
        self.assertLess(result["regional"]["peak_curvature"], 15.)
        self.assertGreater(result["tone"]["residual_share"]["median"], 0.)
        json.dumps(result, allow_nan=False)
