"""Check frozen artifact provenance and separation of training and evaluation."""
import unittest
from types import SimpleNamespace

import numpy as np

from color_tools.perceptual_grade_lut_fit import b25_effective as study


class EffectiveStudyTests(unittest.TestCase):
    def test_training_is_independent_of_holdout_and_zero_weight(self):
        before = np.array([[1., .1, 0.], [2., .2, 0.], [3., .5, 0.], [4., .9, 0.]])
        after = before * [1., .75, 1.]
        weights = np.array([.1, .9, 0., .3])
        holdout = np.array([False, True, False, False])
        curve = study.training_curve(before, after, weights, holdout)
        before[1:3] = np.nan
        after[1:3] = np.nan
        weights[1] = 900.
        self.assertEqual(study.training_curve(before, after, weights, holdout), curve)

    def test_projection_cannot_be_estimated_on_independent_chart(self):
        source = SimpleNamespace(size=512, pixels=np.zeros((4, 3)))
        fits = {"a02": (study.model.DESIGN, study.model.DESIGN.reset, None)}
        with self.assertRaisesRegex(ValueError, "frozen on 512"):
            study.replay(fits, source, None, None)

    def test_wrong_profile_or_changed_winner_is_rejected(self):
        a02 = study.b25_a02
        base = study.b25_model.design()
        designs = (a02.DESIGN, base, study.sat.design_from(base, study.sat.LGG))
        inputs = [dict(grade=x, photo_count=100, objective="photo") for x in study.GRADES]
        models = {}
        for label, design in zip(study.LGG_LABELS, designs, strict=True):
            code = a02.CODE if design == a02.DESIGN else design.key
            unit = design.origin.tolist()
            trials = [dict(start=i, objective=i + 1., best_unit=unit) for i in range(4)]
            row = dict(grade=study.GRADES[0], mode="xyz", trials=trials, unit=unit, start=0, inputs={})
            models[label] = dict(inputs=inputs, design=design.fields(), code=code, budget=[4, 200], grades=[row])
        record = dict(baseline=a02.LABEL, budget=[4, 200], inputs=inputs, models=models)
        verified = study.frozen(record, study.GRADES[0])
        self.assertEqual(set(verified), {"a02", "b25", "lgg"})
        inputs[0]["photo_count"] = 26
        with self.assertRaisesRegex(ValueError, "inputs"):
            study.frozen(record, study.GRADES[0])
        inputs[0]["photo_count"] = 100
        models[a02.LABEL]["grades"][0]["start"] = 3
        with self.assertRaisesRegex(ValueError, "winner"):
            study.frozen(record, study.GRADES[0])
