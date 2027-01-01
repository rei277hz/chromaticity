"""Physical slider stacks preserve the signed Grade and one optional forward Output."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    ok_model as model, ok_reference as ref, ok_space, pg01_fixtures as fixtures, pg01_reference,
)


PIXELS = np.array([[0., 0., 0.], [-.2, .02, .4], [.35, -.25, .9], [1., 3., 5.]])
GRADES = [fixtures.mixed(), dict(saturation_contrast=.85, shadow_contrast=.2)]
DIRECTIONS = ["forward", "inverse"]
SPACES = ("cam", *ok_space.SPACES, "jmh")


class StudyReferenceTests(unittest.TestCase):
    def test_stack_reverses_order_and_direction(self):
        for space in SPACES:
            d = model.design(space)
            result = ref.evaluate_stack(d, PIXELS, GRADES, DIRECTIONS)
            undone = ref.evaluate_stack(d, result, GRADES, DIRECTIONS, inverse=True)
            np.testing.assert_allclose(undone, PIXELS, rtol=2.e-8, atol=2.e-8)
            with self.assertRaises(ValueError):
                ref.evaluate_stack(d, PIXELS, GRADES, DIRECTIONS, inverse=True, gamut="ap1")
            with self.assertRaises(ValueError):
                ref.evaluate_stack(d, PIXELS, GRADES, DIRECTIONS, clip_negative=True)
            with self.assertRaises(ValueError):
                ref.evaluate(d, PIXELS, dict(cr_spread=-100.), inverse=True)

    def test_output_is_applied_once_after_the_stack(self):
        for space in SPACES:
            d = model.design(space)
            controls = fixtures.mixed() | fixtures.OUTPUT
            canceled = ref.evaluate_stack(d, PIXELS, [controls, controls], DIRECTIONS, space="ACEScg",
                                          gamut="ap1", output=fixtures.OUTPUT)
            target = ref.evaluate_stack(d, PIXELS, [], space="ACEScg", gamut="ap1", output=fixtures.OUTPUT)
            np.testing.assert_allclose(canceled, target, rtol=2.e-8, atol=2.e-8)
            fused = model.grade(model.parameters(d, controls), PIXELS, design=d, display=True)
            result = ref.evaluate(d, PIXELS, controls, space="ACEScg", gamut="ap1")
            np.testing.assert_allclose(result, fused, rtol=1.e-9, atol=1.e-10)

    def test_destination_clip_and_cam_parity(self):
        for space in SPACES:
            d = model.design(space)
            options = dict(space="Linear Rec.709", gamut="rec709", clip_negative=True)
            clipped = ref.evaluate_stack(d, PIXELS, [], **options)
            np.testing.assert_allclose(clipped, np.maximum(PIXELS, 0.), atol=1.e-12)
            if space == "cam":
                options["output"] = fixtures.OUTPUT
                result = ref.evaluate_stack(d, PIXELS, GRADES, DIRECTIONS, **options)
                target = pg01_reference.evaluate_stack(PIXELS, GRADES, DIRECTIONS, **options)
                np.testing.assert_allclose(result, target, rtol=1.e-9, atol=1.e-10)


if __name__ == "__main__":
    unittest.main()
