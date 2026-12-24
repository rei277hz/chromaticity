"""Frozen winner provenance, graded masks and independent photo/stress scoring."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_model as model, alt_validate as check, alt_warp
from color_tools.perceptual_grade_lut_fit import chart_fit, linear, xyz


REF = model.BASELINE
WIDE = model.Design.make({"warp": ["exposure-2"]})
OUTPUT = model.Design.make({"output": ["power-half"]})
STAGES = (REF, WIDE, OUTPUT)


def entry(design):
    vector = design.reset.copy()
    names = design.names()
    if design == WIDE:
        vector[names.index("warp_exposure_stops_blue")] = .4
    exported = alt_warp.physical(dict(design.edits).get("warp", ()), vector)
    return {"winner": {"start": 5, "settings": dict(zip(names, exported.tolist(), strict=True))},
            "starts": [{"start": 5, "settings": vector.tolist()},
                       {"start": 0, "settings": design.reset.tolist()}]}


def study():
    targets = {}
    for stock in ("5219", "8547"):
        targets[f"ev0-rgc-{stock}"] = {"mode": "xyz", "designs": {d.key: entry(d) for d in (REF, WIDE)}}
        for before, after in (("ev0", "ev0"), ("evm1", "evp1"), ("evm2", "evp2")):
            targets[f"{before}-rgc-{stock}-{after}-rgc-2383fix"] = {
                "mode": "aces", "designs": {d.key: entry(d) for d in STAGES}}
    targets["ev0-2383fix"] = {"mode": "aces", "designs": {d.key: entry(d) for d in STAGES}}
    return {"study": "control-alternatives", "chart_sha256": "previous", "targets": targets,
            "designs": {d.key: dict(d.fields(), label=d.key) for d in STAGES}, "baseline": REF.key,
            "best": WIDE.key, "best_eligible": WIDE.key, "recommended": REF.key,
            "stage_best": {"tone": {"eligible": None}, "output": {"eligible": OUTPUT.key}}}


def source():
    # All source rows are outside the Rec.709 unit cube. Only grade values
    # should affect the display mask.
    return xyz.Chart(np.tile([[-.3, .1, 5.]], (16, 1)), np.arange(16) % 4,
                     np.arange(16) >= 8, ("signed_ap1", "hdr_ap1", "neutral_ramp", "ap1_edge_ramps"), 4, "test")


class ValidationTest(unittest.TestCase):
    def test_original_choices_and_winning_start(self):
        report = study()
        before = json.dumps(report)
        designs, targets, data = check.freeze(report)
        self.assertEqual(json.dumps(report), before)
        self.assertEqual(list(designs), [d.key for d in STAGES])
        self.assertEqual(data["designs"][REF.key]["roles"], ["baseline", "recommended"])
        self.assertNotIn("tone", data["choices"])
        self.assertEqual(data["choices"]["output"], OUTPUT.key)
        self.assertEqual(len(targets), 9)
        for mode, records in targets.values():
            self.assertEqual(OUTPUT.key in records, mode == "aces")
            win, theta = records[WIDE.key]
            self.assertEqual(win, 5)
            self.assertEqual(theta[WIDE.names().index("warp_exposure_stops_blue")], .4)
        broken = entry(WIDE)
        broken["winner"]["settings"]["warp_exposure_stops_blue"] = .4
        with self.assertRaisesRegex(ValueError, "Exported settings"):
            check.frozen_settings(broken, WIDE)
        broken = entry(WIDE)
        broken["starts"].append(broken["starts"][0])
        with self.assertRaisesRegex(ValueError, "one winning start"):
            check.frozen_settings(broken, WIDE)
        reset = entry(REF)
        reset["winner"]["start"] = None
        reset["starts"] = []
        start, theta = check.frozen_settings(reset, REF)
        self.assertIsNone(start)
        np.testing.assert_array_equal(theta, REF.reset)
        report["targets"].pop("ev0-2383fix")
        with self.assertRaisesRegex(ValueError, "seven display"):
            check.freeze(report)

    def test_graded_mask_zero_mass_stress_and_half_balance(self):
        chart = source()
        weights = np.tile([1., 2., 0., 1.], 4)
        rgb = np.full_like(chart.pixels, .5)
        rgb[[3, 7, 9, 11, 13, 15], 0] = 1.1
        graded = rgb @ linear.REC709_TO_XYZ_D65.T
        delta = np.zeros_like(chart.pixels)
        delta[:, 0] = [1., 1., 30., 60.] * 2 + [3., 90., 30., 60.] * 2
        settings = {REF.key: (None, REF.reset)}
        with patch.object(model, "render", return_value=(None, delta)), patch.object(
                chart_fit, "target_coordinates", side_effect=lambda p, mode: np.zeros_like(p)):
            masked = check.score_target(chart, chart.pixels, graded, weights, "aces", {REF.key: REF}, settings)
            opened = check.score_target(chart, chart.pixels, graded, weights, "xyz",
                                        {REF.key: REF, OUTPUT.key: OUTPUT}, settings)
        self.assertEqual(masked["retained"], 10)
        self.assertEqual(masked["supported"], 6)
        self.assertAlmostEqual(masked["filter"]["fit"]["mass"], .75)
        self.assertAlmostEqual(masked["filter"]["holdout"]["mass"], .25)
        result = masked["designs"][REF.key]
        self.assertAlmostEqual(result["weighted"]["fit"]["loss"], 1.)
        self.assertAlmostEqual(result["weighted"]["holdout"]["loss"], 9.)
        self.assertAlmostEqual(result["weighted"]["full"]["loss"], 5.)
        self.assertEqual(result["regions"]["neutral_ramp"]["unweighted"]["loss"], 900.)
        self.assertIsNone(result["regions"]["ap1_edge_ramps"]["unweighted"])
        self.assertEqual(result["regions"]["hdr_ap1"]["pixels"], 2)
        self.assertEqual(opened["retained"], 16)
        self.assertNotIn("filter", opened)
        self.assertEqual(opened["designs"][OUTPUT.key]["reused"], REF.key)
        self.assertEqual(opened["designs"][OUTPUT.key]["weighted"], opened["designs"][REF.key]["weighted"])
        self.assertGreater(opened["designs"][REF.key]["weighted"]["full"]["loss"], 5.)

    def test_frozen_render_and_summary(self):
        chart = source()
        scene = chart.pixels @ linear.XYZ_D65_TO_AP1.T
        weights = np.arange(1., 17.)
        graded = np.tile([.3, .31, .32], (16, 1))
        choices, targets, report = check.freeze(study())
        mode, records = targets["ev0-rgc-5219"]
        with patch.object(check, "BLOCK", 4):
            result = check.score_target(chart, scene, graded, weights, mode, choices, records)
        _, colors = model.render(records[WIDE.key][1], scene, mode=mode, design=WIDE)
        expected = np.mean(np.sum((np.asarray(colors) - chart_fit.target_coordinates(graded, mode))**2, axis=1))
        self.assertAlmostEqual(result["designs"][WIDE.key]["weighted"]["full"]["loss"], expected)
        report["targets"] = {"ev0-rgc-5219": result}
        check.summarize(report)
        self.assertEqual(report["designs"][OUTPUT.key]["mean_change_pct"], 0.)
        self.assertEqual(report["choices"]["recommended"], REF.key)
        self.assertIn("neutral_ramp", check.markdown(report))
        json.dumps(report, allow_nan=False)
