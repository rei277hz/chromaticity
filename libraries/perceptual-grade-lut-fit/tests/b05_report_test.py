"""B05 matched checkpoints, continuous landmark exports and peak attribution."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    b02_model, b03_report, b04_model, b05_diagnostics, b05_layout, b05_model as model,
    b05_replay, b05_report as report, b05_screen, b05_search, control_appearance,
)


def _selection():
    prior = b04_model.Design(12)
    rows, screens = [], {}
    for i in range(b05_screen.LANES):
        for args in b05_screen.lane(i):
            d = b05_screen.initial(prior, *args)
            fields = d.fields()
            rows.append(dict(code=d.key, design=fields, ratio=1. + .01 * len(rows),
                             sample=dict(iterations=30), boundaries=b05_layout.boundaries(d)))
            screens[d.key] = dict(design=fields, standardized={}, fitted={})
    _, selected = b05_search.shortlist(rows)
    placements = [dict(row, chart="train", iterations=40) for row in selected]
    return (b05_search.select(placements, dict(chart="train", screen=rows)),
            dict(chart="train", screen=screens))


class B05ReportTests(TestCase):
    def test_only_an_exactly_closed_band_can_drop_the_sixth_height(self):
        v = (.12, .55, .65, .65, .92, .99)
        d = model.Design(12, response=7, spacing=5, saturation=v)
        effective = report.effective_design(d)
        self.assertEqual(effective.response, 2)
        self.assertEqual(effective.saturation, v[:3] + v[4:])
        self.assertEqual(effective.locations, d.locations)
        opened = replace(d, saturation=v[:3] + (np.nextafter(v[3], 1.),) + v[4:])
        self.assertEqual(report.effective_design(opened), opened)
        theta = d.reset.copy()
        theta[[control_appearance.FOLLOW, -2, control_appearance.PIVOT]] = [.9, -.74, .55]
        scene = np.geomspace(1.e-5, 18., 129)[:, None] * np.array([-.05, .8, .35])
        for mode in ("aces", "xyz"):
            before = b02_model.render(theta, scene, mode=mode, design=d)
            after = b02_model.render(theta, scene, mode=mode, design=effective)
            np.testing.assert_array_equal(before, after)

    def test_no_drift_or_additional_steps_in_resumed_placements(self):
        selection, diagnostics = _selection()
        data = report._selection(selection, diagnostics)
        self.assertEqual(len(data["screen"]), 38)
        self.assertEqual(len(data["next"]), 6)
        self.assertRaises(ValueError, report._selection, dict(selection, chart="different"), diagnostics)
        self.assertRaises(ValueError, report._selection, dict(selection, next=selection["next"][::-1]), diagnostics)
        selection["placements"][0]["iterations"] = 41
        self.assertRaises(ValueError, report._selection, selection, diagnostics)
        selection["placements"][0]["iterations"] = 40
        selection["screen"][0]["sample"]["iterations"] = 31
        self.assertRaises(ValueError, report._selection, selection, diagnostics)

    def test_matched_replay_only(self):
        selection, _ = _selection()
        designs = (report.A02_1000, b04_model.Design(12, geometry=2),
                   b04_model.Design(12, color=7, geometry=8, response=2))
        references = {code: dict(design=d.fields(), reset=dict(passed=True), passed_fits=18)
                      for code, d in zip(report.REFERENCES, designs, strict=True)}
        grades = {str(i): dict(mode="xyz" if i < 2 else "aces", validation_sha256=str(i), validation_retained=10)
                  for i in range(9)}
        archive = dict(chart="train", validation_chart="validation", budget=model.BUDGET, models=references,
                       targets={g: dict(t, orders=dict.fromkeys(report.REFERENCES)) for g, t in grades.items()})
        rows = [dict(row, chart="train", validation_chart="validation", budget=model.BUDGET, reset={},
                     standardized=b05_replay.standardized(model.Design.read(row["design"])),
                     targets={g: dict(t, values={}) for g, t in grades.items()}) for row in selection["next"]]
        entries, targets = report._merge(selection, rows, archive)
        self.assertEqual(len(entries), 9)
        self.assertEqual(targets["0"]["orders"].keys(), entries.keys())
        self.assertRaises(ValueError, report._merge, selection, rows, dict(archive, budget=[4, 150]))
        self.assertRaises(ValueError, report._merge, selection, rows[:-1], archive)
        rows[1]["targets"]["0"]["validation_sha256"] = "stale"
        self.assertRaises(ValueError, report._merge, selection, rows, archive)

    def test_band_export_and_dynamic_peak_measurement(self):
        d = model.Design(12, response=7, saturation=(.04, .3, .55, .62, .86, .95))
        moved = replace(d, locations=(*d.locations[:-1], .57), saturation=(0., .32, .6, .6, .94, 1.))
        for design in (d, moved):
            levels = b03_report.landmarks(design)
            self.assertEqual(levels["saturation_shadow_end"]["value"], design.saturation[2])
            self.assertEqual(levels["saturation_highlight_start"]["value"], design.saturation[-3])
            self.assertLessEqual(levels["saturation_shadow_end"]["nits"], levels["saturation_highlight_start"]["nits"])
            z = design.origin.copy()
            z[[control_appearance.FOLLOW, -2, control_appearance.PIVOT]] = [.2, .97, .58]
            mask = design.mask("xyz")
            bands = b05_diagnostics.bands(z[None], mask[None], np.asarray(design.locations),
                                          np.asarray(design.saturation), program=d)
            data = b05_replay.curves(design, b02_model.decode(z, mask, design))
            expected = b05_replay.peaks(design, data["guides"])
            actual = b05_replay._peaks(design, np.asarray(bands[0]))
            for a, b in zip(actual["halves"], expected["halves"], strict=True):
                self.assertAlmostEqual(a["max_curvature"], b["max_curvature"], places=10)
                self.assertAlmostEqual(a["max_second_derivative"], b["max_second_derivative"], places=10)

    def test_envelope_tracks_independent_maxima(self):
        a = b05_replay.standardized(model.Design(12))
        b = b05_replay.standardized(model.Design(12))
        a["halves"][1]["max_curvature"] = 1000.
        b["halves"][1]["max_second_derivative"] = 2000.
        env = b05_diagnostics.envelope([("a", "uniform", a), ("b", "photo", b)])
        self.assertEqual(env["max_curvature"], 1000.)
        self.assertEqual(env["max_second_derivative"], 2000.)
        self.assertEqual(env["halves"][1]["curvature_grade"], "a")
        self.assertEqual(env["halves"][1]["second_derivative_weight"], "photo")
