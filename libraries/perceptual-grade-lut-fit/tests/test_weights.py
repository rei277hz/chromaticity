from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit.weights import (
    VERTEX_COUNT, load_profile, write_profile,
)


class WeightProfileTests(unittest.TestCase):
    def test_default_and_uniform(self):
        weights, info = load_profile()
        self.assertEqual(weights.shape, (33 ** 3,))
        self.assertEqual(weights.dtype, np.float64)
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertEqual(info["weights"], "photo")
        self.assertGreater(info["photo_count"], 0)
        self.assertEqual(info["supported_vertices"], np.count_nonzero(weights))
        self.assertEqual(len(info["weights_sha256"]), 64)
        self.assertEqual(load_profile("uniform"), (None, {
            "weights": "uniform", "supported_vertices": 33 ** 3,
        }))

    def test_round_trip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.npz"
            mass = np.zeros(VERTEX_COUNT)
            mass[[1, 33, 1089]] = [11., 2., 4.]
            write_profile(path, mass, photo_count=2)
            data = path.read_bytes()
            write_profile(path, mass, photo_count=2)
            self.assertEqual(data, path.read_bytes())
            weights, info = load_profile(path)
            np.testing.assert_allclose(weights, mass / mass.sum(), rtol=1e-7)
            self.assertEqual(info, {"weights": "photo", "photo_count": 2,
                                    "weights_sha256": sha256(data).hexdigest(),
                                    "supported_vertices": 3})
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(archive["weights"].dtype, np.float32)

    def test_rejects_incompatible_or_corrupt_profile(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.npz"
            write_profile(path, np.ones(VERTEX_COUNT), photo_count=1)
            with np.load(path, allow_pickle=False) as archive:
                valid = dict(archive)
            for key, value in (
                ("format_version", 2), ("recipe_version", 2), ("lattice_size", 17),
                ("order", "blue-fastest"), ("photo_count", 0), ("photo_count", 2.5),
                ("order", ["red-fastest"]), ("weights", np.ones(VERTEX_COUNT)),
                ("weights", np.ones((33, 33, 33), dtype=np.float32)),
                *(("weights", np.full(VERTEX_COUNT, x, dtype=np.float32))
                  for x in (0, -1, np.inf, np.nan)),
            ):
                with self.subTest(field=key, shape=np.shape(value)):
                    np.savez_compressed(path, **{**valid, key: value})
                    with self.assertRaisesRegex(ValueError, "profile.npz"):
                        load_profile(path)
            del valid["weights"]
            np.savez_compressed(path, **valid)
            with self.assertRaisesRegex(ValueError, "weights"):
                load_profile(path)
            path.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "profile.npz"):
                load_profile(path)
