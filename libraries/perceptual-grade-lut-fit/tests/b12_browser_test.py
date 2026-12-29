"""Exercise the offline B12 preview against the LUT fitting model."""
from unittest import TestCase

from color_tools.perceptual_grade_lut_fit.b12_browser import check_offline


class BrowserTests(TestCase):
    def test_offline(self):
        check_offline()
