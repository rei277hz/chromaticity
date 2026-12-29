"""Verify that switching the view preserves native Output and the Open XYZ path."""
import unittest
from unittest.mock import patch

import numpy as np

from color_tools.perceptual_grade_lut_fit import b26_view as view


class ViewTests(unittest.TestCase):
    def test_native_output_then_opendrt_on_display_grades_only(self):
        scene = np.array([[.18, .18, .18], [.02, .7, .05], [-.3, .15, 2.], [8., 1., .3]])
        precision = view.b26_model.design_from(view.b26_model.b25_model.design(), "precision")
        for engine, design in ((view.f9_model, view.b25_a02.DESIGN),
                               (view.b22_model, view.b22_model.design()),
                               (view.b26_model, precision)):
            with self.subTest(model=engine.__name__):
                jobs = (view.b25_a02.starts("aces") if engine is view.f9_model
                        else view.b25_fit.starts(design, "aces"))
                _, _, start = list(jobs)[3]
                theta = engine.decode(start, design.mask("aces"), design)
                ap1 = engine.grade(theta, scene, design=design, display=True)
                display = view.b26_opendrt.display_linear(ap1)
                xyz, ucs = view.predict(theta, scene, mode="aces", design=design)
                np.testing.assert_allclose(xyz, display @ view.linear.REC709_TO_XYZ_D65.T)
                np.testing.assert_allclose(ucs, view.metric.ucs(display))
                opened = view.predict(theta, scene, mode="xyz", design=design)
                np.testing.assert_allclose(opened, engine.predict(theta, scene, mode="xyz", design=design))

    def test_require_the_matching_display_pilot_and_normalizer(self):
        record = dict(fit_steps=view.b22_fit.FIT_STEPS, fit=dict(normalizer=.7), pilot=dict(loss=.7))
        data = ((), record, {})
        with patch.object(view.b25_fit, "training", return_value=data):
            self.assertEqual(view.training(None, None, None, "xyz", None), data)
            with self.assertRaisesRegex(ValueError, "OpenDRT"):
                view.training(None, None, None, "aces", None)
            record.update(view=view.VIEW)
            self.assertEqual(view.training(None, None, None, "aces", None), data)
            record["fit"]["normalizer"] = 1.
            with self.assertRaisesRegex(ValueError, "OpenDRT"):
                view.training(None, None, None, "aces", None)
