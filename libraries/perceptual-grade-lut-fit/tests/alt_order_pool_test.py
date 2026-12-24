"""Selection, coverage and scale invariance of paired training-only order screens."""
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_order_pool as study, alt_orders as orders


class OrderPoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = orders.catalog()
        rng = np.random.default_rng(78)
        uniform = rng.uniform(.8, 1.2, (9, len(cls.catalog)))
        keys = orders.shortlist(cls.catalog, uniform, orders.SHORT)
        photo = rng.uniform(.8, 1.2, (9, len(keys)))
        prior = orders.shortlist(keys, photo, orders.FINAL + 1)
        cls.previous = {"orders": keys, "loss": photo.tolist(),
                        "next": [{"order": k} for k in prior if k != orders.REFERENCE]}
        cls.full = {k: [1.] * 9 for k in prior}
        cls.full["HTSBNDCE"] = [.71] * 9
        cls.full["XTBNAE"] = [.72] * 9
        cls.uniform = uniform
        cls.pool = study.pool(cls.previous, cls.full, uniform)

    def test_pool(self):
        chosen = set(map(orders.equivalence, self.pool))
        self.assertEqual(self.pool[0], orders.REFERENCE)
        self.assertEqual(len(self.pool), 1024)
        self.assertEqual(len(chosen), len(self.pool))
        self.assertTrue(set(self.full) <= set(self.pool) <= set(self.catalog))
        self.assertEqual(sum(orders.family(k) == ("W", True) for k in self.pool), 120)
        for row in self.uniform:
            self.assertIn(orders.equivalence(self.catalog[row.argmin()]), chosen)
        for suffix in ("E", "CS", "N"):
            self.assertGreaterEqual(sum(k.endswith(suffix) for k in self.pool), 16)
        # Every single relocation around each leader, also when detaching
        # Saturation from Compression or Density from Hue.
        for leader in ("HTSBNDCE", "XTBNAE"):
            raw = orders.expand(leader)
            for token in raw:
                others = raw.replace(token, "")
                for i in range(len(raw)):
                    moved = others[:i] + token + others[i:]
                    self.assertIn(orders.equivalence(moved), chosen)
        self.assertIn(orders.equivalence("TBXNAE"), chosen)
        self.assertIn(orders.equivalence("AXTBNE"), chosen)

    def test_paired_choices(self):
        photo = np.ones((9, len(self.pool)))
        uniform = photo.copy()
        known = set(map(study.equivalence, self.full))
        fresh = {study.equivalence(x): x for x in self.pool if study.equivalence(x) not in known}
        leaders = list(fresh.values())[-3:]
        i, j, k = (self.pool.index(x) for x in leaders)
        photo[:, i] = .1
        uniform[:, j] = .1
        photo[:, k] = uniform[:, k] = .8
        result = study.select(self.pool, photo, uniform, self.full)
        self.assertEqual(result[0], orders.REFERENCE)
        self.assertEqual(len(result), 36)
        chosen = set(map(study.equivalence, result))
        self.assertEqual(len(chosen), len(result))
        self.assertGreaterEqual(len(chosen - known), 18)
        self.assertEqual(set(map(orders.family, result)), set(map(orders.family, self.catalog)))
        self.assertTrue({"XTBNAE", "HTSBNDCE", *leaders} <= set(result))
        # Per-grade units and prior map insertion order cannot change the result.
        scale = np.exp2(np.arange(9))[:, None]
        reversed_full = dict(reversed(list(self.full.items())))
        self.assertEqual(study.select(self.pool, photo * scale, uniform / scale, reversed_full), result)
        self.assertEqual(study.pool(self.previous, reversed_full, self.uniform * scale), self.pool)

    def test_commuting_density_tone_and_hue(self):
        key = study.equivalence
        self.assertEqual(key("DTHBCNSE"), key("TXBCNSE"))
        self.assertEqual(key("DTHBCNSE"), key("TDBCHNSE"))
        self.assertEqual(key("HTDBNAE"), key("HDTBNAE"))
        self.assertNotEqual(key("HTDBNAE"), key("TDHBNAE"))
        self.assertNotEqual(key("DTBHCNSE"), key("DBTHCNSE"))
        self.assertNotEqual(key("WTBNA"), key("TWBNA"))

    def test_reject_stale_inputs(self):
        with self.assertRaises(ValueError):
            study.pool(self.previous, self.full, self.uniform[:-1])
        with self.assertRaises(ValueError):
            study.pool({**self.previous, "next": []}, self.full, self.uniform)
        photo = np.ones((9, len(self.pool)))
        with self.assertRaises(ValueError):
            study.select([*self.pool[:-1], orders.REFERENCE], photo, photo, self.full)
        with self.assertRaises(ValueError):
            study.select(self.pool, photo, photo * np.nan, self.full)
        with self.assertRaises(ValueError):
            study.select(self.pool, photo * 0., photo, self.full)
