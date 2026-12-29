"""Check both full decoders and the independently selected 8547 control groups."""
from unittest import TestCase

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_domain as study


class DomainTests(TestCase):
    def test_domain_and_reset(self):
        for bits in study.CASES:
            d = study.Design(bits)
            np.testing.assert_allclose(study.decode(d.origin, d.mask("xyz"), d), study.A02.reset, atol=1.e-10)
            self.assertTrue(d.certified(d.warp_values(d.origin)))
            self.assertEqual(len(list(study.starts(d))), 4)
        active = study.A02.mask("xyz")
        np.testing.assert_allclose(study.Design(15).origin[active], study.COMMON.origin[:-3][active], atol=1.e-12)
        np.testing.assert_array_equal(study.A02.mask("xyz"), study.COMMON.mask("xyz")[:-3])

    def test_controls_match_native_and_bridge(self):
        d = study.Design(15)
        unit = np.random.default_rng(312).uniform(.05, .95, len(d.origin))
        native = study.f9_model.decode(unit, study.A02.mask("xyz"), study.A02)
        full = np.r_[unit, study.COMMON.origin[-3:]]
        common = study.bridge.decode(full, study.COMMON.mask("xyz"), study.COMMON)[:-3]
        active = d.mask("xyz")
        np.testing.assert_allclose(study.decode(unit, active, d)[active], common[active], atol=1.e-10)
        for bits in study.CASES:
            variant = study.Design(bits)
            z = study.decode(unit, variant.mask("xyz"), variant)
            np.testing.assert_allclose(z, np.where(variant.selected, common, native), atol=1.e-10)
            np.testing.assert_allclose(variant.warp_values(unit), z[study.full.WARP], atol=1.e-10)

    def test_split_masks_and_matched_starts(self):
        self.assertEqual(len(set(study.CASES)), 14)
        combined = study.Design(study.WARP).selected
        all_controls = study.Design(study.ALL).selected
        for bit, other, count in ((study.EXPOSURE, study.PROTECTION, 6), (study.PROTECTION, study.EXPOSURE, 1)):
            alone = study.Design(bit)
            omitted = study.Design((study.ALL ^ study.WARP) | other)
            self.assertEqual(alone.selected.sum(), count)
            np.testing.assert_array_equal(alone.selected | study.Design(other).selected, combined)
            np.testing.assert_array_equal(omitted.selected, all_controls & ~alone.selected)
            for d in (alone, omitted):
                native = study.b25_a02.starts("xyz")
                for (_, i, unit), (_, j, expected) in zip(study.starts(d), native, strict=True):
                    self.assertEqual(i, j)
                    actual = study.decode(unit, d.mask("xyz"), d)
                    np.testing.assert_allclose(actual, study.b25_a02.settings(expected, "xyz"), atol=1.e-10)

    def test_warp_admission_obeys_each_range_and_the_shared_geometry(self):
        for bits in study.CASES:
            d = study.Design(bits)
            warp = d.warp_values(d.origin)
            for indices, value in ((study.f9_model._ANCHORS[:, 0], .8), ([study.f9_model._PROTECTION], .01),
                                   ([study.f9_model._PROTECTION], 1.4)):
                edited = warp.copy()
                edited[np.asarray(indices) - study.full.WARP.start] = value
                self.assertEqual(d.certified(edited), bool(d.selected[indices].all()))
            warp[2] = 60.  # First destination now coincides with the second.
            self.assertFalse(d.certified(warp))

    def test_endpoint_cost_and_starts(self):
        for bits, model, reserve in ((0, study.A02, study.b25_a02.reserve), (15, study.COMMON, study.bridge.reserve)):
            d = study.Design(bits)
            unit = np.full_like(d.origin, .012)
            expected = reserve(model, "xyz", .5)
            cost = study.reserve(d, "xyz", .5)
            z = np.r_[unit, model.origin[len(unit):]]
            self.assertAlmostEqual(expected.penalty(z)[0], cost.penalty(unit)[0])
            np.testing.assert_allclose(expected.penalty(z)[1][:len(unit)], cost.penalty(unit)[1])
            for (_, _, z), (_, _, original) in zip(study.starts(d), study.b25_fit.starts(model, "xyz"), strict=True):
                active = d.mask("xyz")
                np.testing.assert_allclose(z[active], original[:len(z)][active], atol=1.e-12)

    def test_transfer_preserves_ordinary_edits_and_surfaces_clipping(self):
        unit = study.A02.origin.copy()
        for indices in study.GROUPS.values():
            unit[indices] += .04
        moved, result = study.translate(unit)
        self.assertTrue(result["representable"], result["changes"])
        active = study.A02.mask("xyz")
        np.testing.assert_allclose(moved[active], study.b25_a02.settings(unit, "xyz")[active], atol=1.e-9)
        unit[study.alt_tone.FIT] = 1.
        unit[7:9] = [.9, .1]
        _, result = study.translate(unit)
        self.assertFalse(result["representable"])
        self.assertGreaterEqual(len(result["changes"]), 3)

    def test_summary_requires_all_paired_rows(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(study.summarize([]))
