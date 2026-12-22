"""Check the shared-control split designs and paired selection on synthetic losses."""
from collections import Counter
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_creative_pool as study, alt_orders as orders


class CreativePoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        catalog = orders.catalog()
        uniform = np.ones((9, len(catalog)))
        prior = orders.shortlist(catalog, uniform, orders.FINAL + 1)
        cls.full = {s: [1.] * 9 for s in prior}
        cls.full["HTSBNDCE"] = [.7] * 9
        uniform[:, catalog.index("XTBNAE")] = .5
        cls.uniform = uniform
        cls.pool = study.pool(cls.full, uniform)

    def test_shared_controls(self):
        self.assertEqual(len(self.pool), 512)
        self.assertEqual(len(set(map(study._key, self.pool))), 512)
        self.assertTrue(all(map(study._valid, self.pool)))
        self.assertEqual(Counter(map(len, self.pool)), {9: 322, 10: 190})
        families = Counter(map(study._splits, self.pool))
        self.assertEqual(len(families), 7 + 19)
        for parts, count in families.items():
            self.assertEqual(count, 46 if len(parts) == 1 else 10)
        for seed in ("HTSBNDCE", "DHTBNSCE"):
            self.assertTrue(set(study._variants(seed, ["ee"])).intersection(self.pool))
        full = dict(reversed(list(self.full.items())))
        self.assertEqual(study.pool(full, self.uniform * np.arange(1, 10)[:, None]), self.pool)

    def test_commuting_and_interacting_passes(self):
        for order in ("eeDHTBNSC", "dTdHEBNSC", "PTRHEBNSC", "sHsDETBNC", "cHcDETBNS", "LBUDHETSC"):
            self.assertFalse(study._valid(order), order)
        for order in ("eDHTBNSCe", "dHdETBNSC", "PHRETBNSC", "sNsDETBHC", "cScDETBHN", "LTUBDHESC"):
            self.assertTrue(study._valid(order), order)
        self.assertEqual(study._key("eDHTBNSCe"), study._key("eTDBHNSCe"))
        self.assertNotEqual(study._key("eddeHTBNSC"), study._key("deedHTBNSC"))

    def test_reference_normalized_shortlist(self):
        photo = np.ones((9, len(self.pool)))
        uniform = photo.copy()
        photo[:, -1] = .1
        uniform[:, -2] = .1
        photo[:, -3] = uniform[:, -3] = .4
        ref = np.ones(9)
        selected = study.select(self.pool, photo, uniform, ref, ref)
        self.assertEqual(selected[:3], [self.pool[-3], self.pool[-1], self.pool[-2]])
        self.assertEqual(len(selected), 12)
        self.assertEqual(len(set(selected)), 12)
        self.assertGreaterEqual(sum(len(k) == 10 for k in selected), 2)
        self.assertEqual({p for k in selected for p in study._splits(k)}, set(study.SPLITS))
        scale = np.exp2(np.arange(9))
        self.assertEqual(study.select(self.pool, photo * scale[:, None], uniform, scale, ref), selected)
        with self.assertRaises(ValueError):
            study.select(self.pool, photo, uniform, ref, ref * 0.)
        with self.assertRaises(ValueError):
            study.select(self.pool, photo, uniform[:-1], ref, ref)
        with self.assertRaises(ValueError):
            study.select([self.pool[1], *self.pool[1:]], photo, uniform, ref, ref)
