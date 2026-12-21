"""One shared join, fixed anchors, deterministic full refits and one snap per curve."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    control_density as density, control_landmarks as model, control_protection as previous,
    control_slope as study, control_slope_select as select, control_toning_search as search,
)


class SlopeSelectionTest(unittest.TestCase):
    def test_starts_and_locations(self):
        for mode in ("xyz", "aces"):
            baseline = study.BASELINE
            active = baseline.mask(mode)
            self.assertFalse(active[model.TRANSITION])
            expected = np.stack([z for _, _, z in search.tasks([baseline], mode, starts=64)])
            self.assertEqual(len(np.unique(expected, axis=0)), 64)
            for name, a in zip(study.SHAPES, (90., 65., 40.), strict=True):
                d = study.design(name, a)
                self.assertEqual(study.Design.read(d.fields()), d)
                self.assertFalse(d.landmarks.middle_contrast)
                self.assertEqual(d.curve, "current")
                self.assertEqual(d.count(mode), 62 if mode == "xyz" else 69)
                self.assertEqual(previous.decode(d.origin, active, d)[model.TRANSITION], a)
                positions = np.log2(model.parent.nits((*d.tone, *d.toning)) / 203.)
                np.testing.assert_allclose(positions, [-9., -2.5, -6.5, -3.5, -2.])
                starts = np.stack([z for _, _, z in search.tasks([d], mode, starts=study.STARTS)])
                np.testing.assert_array_equal(starts[:, active], expected[:, active])

    def test_shared_gradient(self):
        scene = np.array([[.001, .04, .025], [.03, .2, .1], [.01, .05, .2], [.25, .01, .02], [-.03, .12, .09]])
        d = study.BASELINE
        z = d.origin.copy()
        z[density.SHOULDER] = [.5, .16, .9]
        warped = select.previous._warped(d.reset, scene, d)
        a = (np.array([65.]),)
        rows = []
        for mode in ("xyz", "aces"):
            _, target = study.render(d.reset, scene, mode=mode, design=d)
            data = (warped, target, np.arange(1., 6.))
            blocks = search._blocks(data, 3)
            rows.append((mode, z, data, 1.))
            for shape in study.SHAPES.values():
                def cost(value):
                    return select.gradient(z, value, blocks, mode, d.landmarks, shape=shape)
                loss, (dz, (da,)) = cost(a)
                self.assertTrue(np.isfinite(dz).all())
                self.assertEqual(dz[model.TRANSITION], 0.)
                self.assertNotEqual(da[0], 0.)
                delta = (cost((a[0] + .0001,))[0] - cost((a[0] - .0001,))[0]) / .0002
                np.testing.assert_allclose(delta, da[0], atol=1.e-6, rtol=1.e-4)
                candidate = study.Design("current", 65., "rounded", d.tone, d.toning, shape)
                theta = previous.decode(z, candidate.mask(mode), candidate)
                _, rendered = study.render(theta, scene, mode=mode, design=candidate)
                expected = np.average(np.sum((rendered - target)**2, axis=-1), weights=data[2])
                self.assertAlmostEqual(float(loss), float(expected), places=8)
        joint = select.problem(rows, "strong")
        result = select.fit(joint, "strong", 0, steps=4)
        self.assertGreater(result["iterations"], 0)
        self.assertAlmostEqual(result["ratio"], np.mean(result["grades"]))

    def test_seeds_and_selection(self):
        x = select.seeds()
        self.assertEqual(len(np.unique(x)), 64)
        a = select.knots(x, None)[0]
        self.assertEqual((min(a), max(a)), (1., 100.))
        self.assertAlmostEqual(a[0], 65.)
        self.assertAlmostEqual(select.knots_jac(x[:1], None)[0][0, 0], 65. * np.log(100.))
        self.assertEqual([select.nearest(n) for n in [1., 7.4999, 7.5, 99., 100.]], [5., 5., 10., 100., 100.])
        training = {study.BASELINE.key: {"design": study.BASELINE.fields(), "grades": {"xyz": {}, "aces": {}}}}
        records = []
        for shape, best in zip(study.SHAPES, (89., 64., 64.), strict=True):
            for i in range(select.SEEDS):
                ratio = 1. if i == 11 else 1.1
                records.append(dict(seed=i, shape=shape, initial=a[i], transition=best if i == 11 else 12.,
                                    ratio=ratio, grades=[ratio, ratio], iterations=20))
        result = select.select(training, records[::-1])
        self.assertEqual([r["winner"] for r in result["studies"]], [11] * 3)
        self.assertEqual(select.previous.batches(result), [[study.design("gentle", 90.)], [],
                                                         [study.design("strong", 65.)]])
        for invalid in (records[1:], [records[1], *records[1:]], [dict(records[0], transition=101.), *records[1:]]):
            with self.assertRaises(ValueError):
                select.select(training, invalid)
