"""Validation coverage and overlap checks independent of any private grades or photos."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import OpenEXR

from color_tools.grading_image_study.chart_io import fingerprint, write_xyz
from color_tools.perceptual_grade_lut_fit import alt_chart_audit as audit, linear, xyz


def sample():
    pixels = np.asarray([[0., 0., 0.], xyz.WHITE, [-.25, .05, 2.], [1., 2., 3.]], np.float32)
    region = np.array([0, 0, 1, 1], np.uint8)
    holdout = np.array([True, False, False, True])
    return xyz.Chart(pixels.astype(float), region, holdout, ("neutral_ramp", "samples"), 2,
                     fingerprint(pixels, region, holdout))


class ChartAuditTest(unittest.TestCase):
    def test_overlap(self):
        source = sample()
        pixels = source.pixels.copy()
        pixels[2:] *= .75
        pixels[0] *= -1.
        shared = audit._overlap(source, replace(source, pixels=pixels))
        self.assertEqual(shared["exact_xyz_matches"], 2)
        self.assertCountEqual(shared["canonical_probes"], ["black", "D65 white"])
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            audit._overlap(source, source)
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            audit._overlap(source, replace(source, pixels=pixels, regions=("random", "samples")))

    def test_float_channels_and_fingerprint(self):
        source = sample()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "chart.exr"
            write_xyz(image, source.pixels, source.size)
            np.savez(root / "split.npz", region=source.region, holdout=source.holdout)
            data = {
                "width": 2, "height": 2, "schema_version": 1, "viewing_reference_nits": 203.,
                "image_file": image.name, "compression": "ZIP",
                "channel_encoding": {"channel_type": "float32", "color_space": "Linear CIE XYZ D65",
                                     "R": "X", "G": "Y", "B": "Z"},
                "fit_split": {"file": "split.npz", "chart_sha256": source.digest},
                "sampling": {"profile": "validation-regions", "region_counts": [2, 2],
                             "regions": [{"name": n} for n in source.regions]},
            }
            (root / "metadata.json").write_text(json.dumps(data))
            loaded, _ = audit._read_chart(root, "validation-regions", 2)
            self.assertEqual(loaded.digest, source.digest)
            with self.assertRaisesRegex(ValueError, "512"):
                audit._read_chart(root, "validation-regions", 512)
            np.savez(root / "split.npz", region=source.region, holdout=~source.holdout)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                audit._read_chart(root, "validation-regions", 2)
            np.savez(root / "split.npz", region=source.region, holdout=source.holdout)
            planes = {k: np.zeros((2, 2), dtype="f2") for k in "RGB"}
            planes["B"][0, 1] = 2.
            header = {"compression": OpenEXR.ZIP_COMPRESSION, "colorSpace": "Linear CIE XYZ D65"}
            with OpenEXR.File(header, dict(planes)) as exr:
                exr.write(str(image))
            data["fit_split"]["chart_sha256"] = fingerprint(
                np.stack(list(planes.values()), axis=-1), source.region, source.holdout)
            (root / "metadata.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "FLOAT"):
                audit._read_chart(root, "validation-regions", 2)

    def test_full_mass_and_stress(self):
        source = replace(sample(), regions=audit._REGIONS, region=np.array([5, 5, 4, 3], np.uint8))
        result = audit._coverage(source, np.array([0., .75, .25, 1.]))
        self.assertAlmostEqual(result["full"]["effective_samples"], 4. / (1. + .75**2 + .25**2))
        self.assertEqual(result["full"]["groups"]["All ramps"]["mass"], .375)
        self.assertEqual(result["fit"]["groups"]["Any XYZ negative"]["mass"], .25)
        self.assertEqual(result["holdout"]["groups"]["Exact black"]["effective_samples"], 0.)
        self.assertEqual(result["holdout"]["groups"]["Any XYZ above one"]["supported"], 1)

    def test_edges_cross_in_both_halves(self):
        info = {"samples_per_ramp": 4, "ramp_count": 72, "fit_parity": 0}
        rgb = np.tile([[.5, .5, -.02], [.5, .5, .02]], (144, 1))
        def check():
            return audit._ramps("ap1_edge_ramps", info, np.arange(len(rgb)),
                                rgb @ linear.AP1_TO_XYZ_D65.T, np.ones(len(rgb)))
        self.assertEqual(check()["ramps_with_photo_mass"], 72)
        rgb[-2, -1] = .01
        with self.assertRaisesRegex(ValueError, "boundary"):
            check()
