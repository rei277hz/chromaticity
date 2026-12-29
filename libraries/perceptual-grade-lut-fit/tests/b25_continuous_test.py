"""All continuous starts must finish with interior landmarks."""
import unittest
from unittest.mock import patch

from color_tools.perceptual_grade_lut_fit import b25_continuous, b25_layout, b25_model, b25_place


class ContinuousTests(unittest.TestCase):
    def test_boundary_in_nonwinning_start_blocks_rounding(self):
        design = b25_model.design()
        domain = b25_layout.Domain(design)
        unit = domain.unit()
        unit[0] = 0.
        boundary = b25_layout.updated(design, domain.unpack(unit)[0])
        self.assertIn("tone_low_midtones", b25_layout.boundaries(boundary))
        trials = [dict(seed=i, design=design.fields(), inputs=[], steps=b25_place.STEPS, objective=float(i))
                  for i in range(4)]
        with patch.object(b25_place.run, "read", side_effect=trials):
            self.assertEqual(b25_continuous.collect(range(4))["next"], [trials[0]])
        trials[3]["design"] = boundary.fields()
        with patch.object(b25_place.run, "read", side_effect=trials):
            with self.assertRaisesRegex(ValueError, "3: .*tone_low_midtones"):
                b25_continuous.collect(range(4))
