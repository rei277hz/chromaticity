"""Tie the production Adaptance coefficients to the fit and certificate."""

import unittest

import numpy as np

from color_tools.template_build.adaptance_inverse import DENOMINATOR, NUMERATOR
from tools.perceptual_grade.adaptance_fit.fit_adaptance import (
    fit_rational_candidate,
    production_certificate,
)


class ProductionCoefficientTests(unittest.TestCase):
    def test_production_coefficients_match_deterministic_fit(self):
        candidate = fit_rational_candidate(3, 6, 2, 4)
        np.testing.assert_allclose(candidate["numerator"], NUMERATOR, rtol=0.0, atol=2e-12)
        np.testing.assert_allclose(candidate["denominator"], DENOMINATOR, rtol=0.0, atol=2e-12)

    def test_production_coefficients_have_closed_domain_certificate(self):
        certificate = production_certificate(NUMERATOR, DENOMINATOR)
        self.assertTrue(certificate["certified"], certificate)
        self.assertTrue(certificate["denominator_strictly_positive"])
        self.assertEqual(certificate["rho_range"], [0.5, 2.0])
        self.assertLessEqual(certificate["residual_upper_bound"], 0.001)
        self.assertIn("residual_witness", certificate)
        self.assertGreater(certificate["rho_error_upper_bound"], 0.0)


if __name__ == "__main__":
    unittest.main()
