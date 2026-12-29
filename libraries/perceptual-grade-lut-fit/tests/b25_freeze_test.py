"""Only accepted rounds can generate a new landmark record."""
import unittest

from color_tools.perceptual_grade_lut_fit.b25_freeze import specification


class FreezeTests(unittest.TestCase):
    def setUp(self):
        ev = dict(tone_low_midtones=-8., tone_midtones=-2., tone_peak=.5,
                  toning_shadows=-9., toning_low_midtones=-4., toning_midtones=-1.,
                  toning_highlights=2.5, regional_peak=2.3)
        coords = {name: dict(nits=203. * 2.**value) for name, value in ev.items()}
        coords["tone_midtones"]["nits"] = .18 * 203.
        coords["regional_peak"]["nits"] = 1000.
        grid = dict(ev, saturation_low=.1, saturation_lower_bend=.3, saturation_mid=.55,
                    saturation_upper_bend=.75, black_endpoint=50., saturation_pivot=.45)
        self.record = dict(selected="B26-001", grid=grid, coordinates=coords, grades=dict.fromkeys(range(9)),
                           model="B26-precision", design=dict(law="precision"), budget=[4, 500],
                           view="opendrt-1.1.0-standard")

    def test_special_anchors_and_law(self):
        for code in ("B26-001", "B26R-003"):
            value = specification(dict(self.record, selected=code), precision=True)
            self.assertIn(f'MODEL = "{code}"', value)
            self.assertIn('LAW = "precision"', value)
            self.assertIn("REGIONAL_PEAK_NITS = 1000.", value)
            self.assertIn(".18 * REFERENCE", value)
        legacy = specification(dict(self.record, selected="B25-000"))
        self.assertIn("REGIONAL_PEAK = neutral(1000.)", legacy)
        self.assertNotIn("LAW", legacy)

    def test_block_failed_or_mismatched_studies(self):
        for change in (dict(selected=None), dict(selected="B25-001"), dict(model="B26-original"),
                       dict(design=dict(law="linear")), dict(budget=[4, 200]), dict(view="aces"), dict(grades={})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                specification(dict(self.record, **change), precision=True)
