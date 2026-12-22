"""Exhaustive order coverage and agreement between screening and the real pipeline."""
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_model as model, alt_orders as orders
from color_tools.perceptual_grade_lut_fit import control_toning_search as search


class OrderTest(unittest.TestCase):
    def test_topologies(self):
        variants = orders.catalog()
        self.assertEqual(len(variants), 41040)
        self.assertEqual(len(set(variants)), len(variants))
        self.assertEqual(len(set(map(orders.family, variants))), 6)
        self.assertEqual(sum(orders.family(k) == ("W", True) for k in variants), 120)
        for order in variants:
            model.Design(order=order)
        for invalid in ("LWTBNA", "WTBNAO", "XTBNA", "HDWETBNA", "WTBNAC", "WTBSSN"):
            with self.assertRaises(ValueError):
                model.Design(order=invalid)
        with self.assertRaises(ValueError):
            model.Design.make({"warp": ["exposure-1"]}, order="XTBNEA")
        measured = np.random.default_rng(21).uniform(.5, 2., (9, len(variants)))
        short = orders.shortlist(variants, measured, orders.SHORT)
        self.assertEqual(sum(orders.family(k) == ("W", True) for k in short), 120)
        final = orders.shortlist(short, measured[:, :len(short)], orders.FINAL + 1)
        self.assertTrue(set(orders.MANDATORY) <= set(final))
        self.assertEqual(len(final), orders.FINAL + 1)
        self.assertEqual(len(set(map(orders.equivalence, final))), len(final))

    def test_switch(self):
        scene = np.array([[0., 0., 0.], [.05, .1, .2], [-.4, .5, .4], [8., 2., 4.], [-.1, -.1, -.1]])
        codes = ["WTBNA", "XTBNAE", "HTSBNDCE", "CNSBTEX"]
        for mode in ("xyz", "aces"):
            theta = model.decode(search.tasks([model.BASELINE], mode, starts=8)[3][-1],
                                 model.BASELINE.mask(mode), model.BASELINE)
            data = scene, np.ones_like(scene), np.full(len(scene), .2)
            losses = orders.sweep(theta, data, np.stack(list(map(orders.indices, codes))), mode)
            for order, value in zip(codes, losses, strict=True):
                d = model.Design(order=order)
                self.assertEqual(model.Design.read(d.fields()), d)
                self.assertTrue(d.mask(mode)[:9].all())
                coords = model.predict(theta, scene, mode=mode, design=d)[1]
                np.testing.assert_allclose(value, np.sum((coords - data[1])**2) / len(scene), rtol=1.e-8)
            first = model.BASELINE.origin.copy()
            values = orders.fit(codes, data, data, first, mode, steps=2)
            self.assertTrue(np.isfinite(values).all())
            jax.clear_caches()
