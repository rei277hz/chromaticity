"""Study invariants independent of the private grade targets."""
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import pg01_model as model, pg01_pivot as study


class PivotTests(unittest.TestCase):
    def test_only_pivot_changes_even_above_one(self):
        domain = study.Domain(model.design(pivot=1.1))
        self.assertTrue(domain.valid(domain.base))
        unit = domain.unit()
        values, jac = domain.unpack(unit)
        np.testing.assert_allclose(values, domain.base)
        np.testing.assert_array_equal(jac[:-1], 0.)
        delta = 1.e-6
        np.testing.assert_allclose(jac[:, 0], (domain.unpack(unit + delta)[0] - domain.unpack(unit - delta)[0])
                                   / (2. * delta), rtol=1.e-8)
        for bound in study.BOUNDS:
            self.assertTrue(study.Layout.boundaries(model.design(pivot=bound)))

    def test_all_four_seeds_must_be_interior(self):
        trials = [dict(inputs=[], seed=s, pivot=s, bounds=study.BOUNDS, steps=study.STEPS, ratio=i + 1.,
                       boundaries=[]) for i, s in enumerate(study.SEEDS)]
        self.assertEqual(study.collect(trials)["pivot"], study.SEEDS[0])
        trials[-1]["boundaries"] = ["upper"]
        with self.assertRaisesRegex(ValueError, "Expand"):
            study.collect(trials)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            study.collect(trials[:-1])

    def test_placement_gradient_uses_raw_pivot(self):
        d = model.design(pivot=.24)
        theta = d.reset.copy()
        theta[model.control_appearance.CONTRAST] = 1.4
        scene = np.array([[.6, .12, .08], [.33, .34, .46]])
        def predict(p):
            return model.predict_at_pivot(theta, scene, mode="xyz", design=d, pivot=p)[0]
        np.testing.assert_allclose(predict(.24), model.predict(theta, scene, mode="xyz", design=d)[0])
        jac = jax.jacfwd(predict)(.24)
        self.assertGreater(np.linalg.norm(jac), 1.e-6)
        np.testing.assert_allclose(jac, (predict(.240001) - predict(.239999)) / 2.e-6, rtol=1.e-5, atol=1.e-8)
