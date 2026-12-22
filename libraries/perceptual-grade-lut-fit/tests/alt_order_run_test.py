"""Matched training supports, reference imports and the switch for extra split schedules."""
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_order_run as study, linear, xyz


class OrderRunTest(unittest.TestCase):
    def test_paired_refinement_starts(self):
        for code in ("WTBNA", "TDBLHUCSE", "DHTBeNSCe"):
            peak = study.model.control_landmarks.PEAK
            layout = study.model.control_protection
            constants = (*layout.TONE, *layout.TONING, 71., 59., peak + 1., peak - 1., .28, .63)
            design = study.model.Design(code, constants + ((.2,) if "e" in code else ()))
            for mode in ("xyz", "aces"):
                with self.subTest(order=code, mode=mode):
                    jobs = study.jobs_for(design, mode, True)
                    self.assertEqual([i for _, i, _ in jobs], list(range(16)))
                    full = study.search.tasks([design], mode, starts=32)
                    short = study.jobs_for(design, mode, False)
                    np.testing.assert_array_equal([z for _, _, z in jobs],
                                                  [z for _, _, z in full[:8] + full[16:24]])
                    np.testing.assert_array_equal([z for _, _, z in jobs[:4] + jobs[8:12]],
                                                  [z for _, _, z in short])

    def test_eligible_rows(self):
        rgb = np.array([[.3, .1, .5], [-.1, .5, .3], [.6, .2, .8], [.1, .4, 1.2]])
        grade = np.tile(rgb @ linear.REC709_TO_XYZ_D65.T, (2, 1))
        chart = xyz.Chart(np.tile([[-.3, .1, 5.]], (8, 1)), np.zeros(8), np.arange(8) >= 4,
                          ("all",), 1, "test")
        photo = np.tile([1., 0., 0., 0.], 2)
        keep, mass = study.objectives(chart, grade, "aces", photo)
        np.testing.assert_array_equal(keep, [True, False] * 4)
        np.testing.assert_array_equal(mass["uniform"], np.tile([.5, 0., .5, 0.], 2))
        keep, mass = study.objectives(chart, grade, "xyz", photo)
        self.assertTrue(keep.all())
        np.testing.assert_array_equal(mass["uniform"], np.full(8, .25))
        with self.assertRaises(ValueError):
            study.objectives(chart, grade, "aces", np.ones(8))

    def test_switch(self):
        rows = np.array([[0., 0., 0.], [.6, .1, .1], [1., .3, 5.], [-.3, .9, .7]])
        d = study.model.BASELINE
        data = rows, np.ones_like(rows), np.full(len(rows), .25)
        for mode in ("xyz", "aces"):
            unit = study.search.tasks([d], mode, starts=8)[3][-1]
            theta = study.model.decode(unit, d.mask(mode), d)
            switch = jax.jit(study.dynamic, static_argnums=3)
            codes = ["PHTBCLSRUE", "dHETBcNdSc", "eHTDBNSCe"]
            for code in codes:
                design = study.model.Design(code)
                direct = study.model.predict(theta, rows, mode=mode, design=design)[1]
                np.testing.assert_allclose(switch(theta, rows, study.indices(code), mode), direct,
                                           atol=1.e-8, rtol=1.e-8)
            losses = study.split_fit(codes, data, data, unit, mode, steps=2)
            self.assertTrue(np.isfinite(losses).all())
            jax.clear_caches()
