"""B22 frozen photography and signed full-resolution chart weights."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import b22_collect, b22_project, b22_weights, xyz


class ProfileTests(unittest.TestCase):
    def test_pins_and_exclusions(self):
        manifest = b22_weights.corpus()
        frames, excluded = manifest["frames"], manifest["excluded"]
        self.assertEqual(len(frames), 100)
        self.assertEqual(len({pin["sha256"] for pin in frames.values()}), 100)
        self.assertEqual(Counter(pin["cohort"] for pin in frames.values()),
                         {"SRIC": 52, "ACES graded": 47, "ACES": 1})
        self.assertEqual(len(excluded), 22)
        self.assertEqual(sum(reason == "B21 confirmation reserve" for reason in excluded.values()), 18)
        self.assertFalse(frames.keys() & excluded.keys())
        self.assertIn("SRIC_hdm-vmlab-hdr.01018.exr", excluded)
        self.assertIn("ACES_OT_VWG_SampleFrames.0059.exr", excluded)
        for name, pin in frames.items():
            self.assertTrue(name.startswith(("SRIC_", "ACES_OT_VWG_SampleFrames.")))
            self.assertTrue(pin["url"].endswith("/" + name))
            self.assertRegex(pin["sha256"], "^[0-9a-f]{64}$")

    def test_signed_projection_and_equal_scene_mass(self):
        # Every exposure has an exact hit, including colors with negative Y.
        samples = np.array([[1.7, -.4, 9.], [.02, .32, .5]])
        points = (samples[:, None] * np.exp2(np.arange(-2, 3))[None, :, None]).reshape(-1, 3)
        shadow = xyz.Chart(np.vstack((points, points[::-1])), np.zeros(20, np.uint8),
                           np.arange(20) >= 10, ("test",), 256, "shadow_chart")
        # Shift each half so swapping the two weight vectors would fail.
        validation = replace(shadow, pixels=np.roll(shadow.pixels.reshape(2, 10, 3), 1, axis=1).reshape(-1, 3),
                             size=512, digest="validation_chart")
        charts = [shadow, validation]
        short = b22_project.project(samples[:1], charts)
        long = b22_project.project(samples[[1, 1, 1]], charts, chunk_pixels=2)
        with TemporaryDirectory() as tmp:
            paths = []
            for i, (name, pin) in enumerate(sorted(b22_weights.corpus()["frames"].items())):
                path = Path(tmp) / (name + ".npz")
                paths.append(path)
                np.savez(path, name=name, sha256=pin["sha256"], cohort=pin["cohort"],
                         size=(1, 3 if i % 2 else 1), **(long if i % 2 else short))
            result, _ = b22_collect.collect(paths, charts)
            with self.assertRaisesRegex(ValueError, "Mismatched source"):
                b22_collect.collect(paths[::-1], charts)
            with self.assertRaises(ValueError):
                b22_collect.collect(paths[:-1], charts)
        half = np.tile([.05, .10, .20, .10, .05], 2)
        for key, shift in (("shadow", 0), ("validation", 1)):
            expected = np.r_[np.roll(half, shift), np.roll(half[::-1], shift)]
            np.testing.assert_allclose(result[key + "_weights"], expected)
            np.testing.assert_allclose(result[key + "_mean_nearest_delta_e"], 0., atol=1.e-11)

    def test_vendored_profile(self):
        path = Path(os.environ["B22_PROFILE"])
        for name in ("SHADOW", "VALIDATION"):
            chart = xyz.load_chart(os.environ[name])
            weights, meta = b22_weights.load_profile(path, chart)
            self.assertEqual(meta["weights_sha256"], sha256(path.read_bytes()).hexdigest())
            self.assertEqual(meta["corpus_sha256"], sha256(b22_weights.manifest_bytes()).hexdigest())
            self.assertEqual(meta["photo_count"], 100)
            for mask in chart.halves():
                self.assertAlmostEqual(weights[mask].sum(), 1.)
                self.assertTrue(np.isfinite(weights[mask]).all())
                self.assertTrue((weights[mask] >= 0.).all())
            with self.assertRaisesRegex(ValueError, "source chart"):
                b22_weights.load_profile(path, replace(chart, digest="old"))

    def test_reject_invalid_bundles(self):
        chart = xyz.load_chart(os.environ["SHADOW"])
        with np.load(os.environ["B22_PROFILE"], allow_pickle=False) as profile:
            valid = dict(profile)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt.npz"
            for field, wrong in (("corpus_sha256", "stale"), ("photo_count", 26), ("recipe", "old"),
                                 ("manifest", np.zeros(1)), ("shadow_weights", np.zeros(chart.holdout.shape)),
                                 ("shadow_weights", np.full(chart.holdout.shape, np.nan, dtype=np.float32))):
                np.savez(path, **{**valid, field: wrong})
                with self.assertRaises(ValueError):
                    b22_weights.load_profile(path, chart)
