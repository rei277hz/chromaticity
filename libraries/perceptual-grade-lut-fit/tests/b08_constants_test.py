"""Coverage of all 17 S3 coordinates and independent fixed-setting cost changes."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    alt_order_run as run, b07_model, b08_constants as audit, b08_layout as layout,
    b08_model as model, b08_screen as screen,
)


class ConstantTests(TestCase):
    def test_probe_bounds_effect_sizes_and_placement_ownership(self):
        d = model.Design(saturation=(.15, .52, .62, .9498, .9999), geometry_values=(.66, 1.), seed=3)
        domain = layout.Domain(d)
        base = np.arange(1., 19.)
        inputs = [(f"grade{i}.exr", "xyz", "profile") for i in range(9)]
        rows = [("xyz", None, None, 2.) for _ in base]
        targets = {}
        for i in range(9):
            fits = {w: dict(loss=2. * base[2 * i + j], unit=d.origin.tolist())
                    for j, w in enumerate(run.OBJECTIVES)}
            targets[f"grade{i}"] = dict(orders={screen.PARENT: fits})
        placements = []
        for i in range(10):
            old = (b07_model.Design(seed=i) if i < 7 else
                   b07_model.Design(seed=i - 6, smooth=True, shadow_id="detail", beta=4.,
                                    geometry_values=d.geometry_values, saturation=d.saturation))
            placements.append(dict(code=old.key, design=old.fields()))
        archive = dict(chart="chart", budget=[2, 60], best=screen.PARENT,
                       models={screen.PARENT: dict(effective_design=placements[-1]["design"])},
                       targets=targets, selection=dict(placements=placements))
        probes = []

        def evaluate(fixed_rows, changed, steps, *, fixed):
            self.assertTrue(fixed)
            self.assertEqual(steps, 0)
            self.assertTrue(all(np.array_equal(r[1], d.origin) for r in fixed_rows))
            values = layout.Domain(changed).base
            self.assertTrue(domain.valid(values))
            probes.append(values)
            return changed, dict(ratios=base * (1. + values[18] - domain.base[18]))

        with patch.object(screen, "solver", return_value=evaluate) as solver:
            report = audit.audit(archive, "chart", rows, inputs, 2)
            solver.assert_called_once_with(d, 2)
        self.assertEqual(len(report["pairs"]), 18)
        self.assertEqual(len(probes), 1 + 33 + len(report["joint"]))
        cells = report["constants"]
        self.assertEqual(len(cells), 17)
        width = cells["shadow_width"]
        self.assertIsNone(width["plus"])
        self.assertEqual(width["placements"]["count"], 3)
        self.assertEqual(width["placements"]["high_hits"], 3)
        endpoint = cells["saturation_high"]
        self.assertEqual(endpoint["placements"]["count"], 10)
        self.assertAlmostEqual(endpoint["lower"], .9998)
        self.assertTrue(endpoint["minus"]["clipped"])
        self.assertAlmostEqual(endpoint["plus"]["change_pct"], .01)
        self.assertAlmostEqual(endpoint["minus"]["change_pct"], -.01)
        self.assertAlmostEqual(report["joint"]["peak"]["change_pct"], .01)
        self.assertAlmostEqual(report["joint"]["plateau"]["change_pct"], -5.99)
        self.assertLess(report["joint"]["widen"]["curvature"], report["curvature"])
        self.assertIn("ev", cells["tone_midtones"])
        json.dumps(report, allow_nan=False)

    def test_inconsistent_base_stops_before_perturbations(self):
        domain = layout.Domain(model.Design())
        self.assertRaises(ValueError, audit._measure, domain, [], lambda v: np.ones(18), np.arange(18))
