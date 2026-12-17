"""Build-time working-space capacity tables and immutable loading."""
import hashlib
from importlib import resources
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from color_tools.kernel import prepare_tone
from color_tools.kernel import boundary
from tools.build_boundary import generate_boundary, resource_payload, write_resource


class BoundaryResourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = prepare_tone()
        cls.context = (context.fl, context.aw, context.gamma)
        cls.asset = resources.files(boundary.__package__).joinpath(boundary.RESOURCE_NAME).read_bytes()
        cls.prepared = boundary.prepare_boundary(*cls.context)
        cls.generated = generate_boundary(*cls.context)
        cls.payload = resource_payload(cls.generated)

    def test_packaged_resource_and_build_report(self):
        report = json.loads((Path(__file__).parent/'boundary_build_report.json').read_text())
        self.assertTrue(report['passed'])
        self.assertTrue(report['sources_stable_during_run'])
        self.assertEqual(report['asset_sha256'], hashlib.sha256(self.asset).hexdigest())
        self.assertEqual(report['pixel_bytes'], int(np.prod(boundary.CAPACITY_SHAPE) * 2))
        self.assertEqual(report['capacity_sampling']['spaces'], len(boundary.SPACES))
        self.assertEqual(report['capacity_sampling']['lightness_cells'], boundary.CAPACITY_SHAPE[1])
        self.assertEqual(report['capacity_sampling']['hue_cells'], boundary.CAPACITY_SHAPE[2])
        self.assertEqual(self.prepared.tables.shape, boundary.CAPACITY_SHAPE)
        self.assertEqual(self.prepared.tables.dtype, np.uint16)
        atlas = self.prepared.atlas_pixels
        self.assertEqual(atlas.shape, boundary.ATLAS_SHAPE)
        np.testing.assert_array_equal(atlas[..., 3], 1.)
        codes = self.prepared.tables.reshape(boundary.ATLAS_SHAPE[:2]).astype(np.float64)
        expected = boundary.LOG_SATURATION_MIN + (
            codes / 65535. * (boundary.LOG_SATURATION_MAX - boundary.LOG_SATURATION_MIN))
        np.testing.assert_allclose(atlas[..., 0], expected, rtol=1.e-7)
        for value in (self.prepared.tables, atlas):
            self.assertFalse(value.flags.writeable)
            with self.assertRaises(ValueError):
                value.flat[0] = 0

    def test_generation_matches_packaged_tables_and_deterministic_archive(self):
        np.testing.assert_array_equal(self.generated['tables'], self.prepared.tables)
        self.assertEqual(self.generated['white'], self.prepared.white)
        with tempfile.TemporaryDirectory() as directory:
            first, second = (Path(directory)/name for name in ('first.npz', 'second.npz'))
            write_resource(first, self.payload)
            write_resource(second, dict(reversed(tuple(self.payload.items()))))
            self.assertEqual(first.read_bytes(), self.asset)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_loading_does_not_regenerate_capacity_tables(self):
        with mock.patch.object(boundary, 'build_capacity_tables',
                               side_effect=AssertionError('runtime capacity solve')):
            first = boundary.prepare_boundary(*self.context)
            second = boundary.prepare_boundary(*self.context)
        np.testing.assert_array_equal(first.tables, second.tables)
        self.assertFalse(np.shares_memory(first.tables, second.tables))

    def test_invalid_resource_contract_is_rejected(self):
        mutations = {
            'schema': lambda data: data.update(schema=np.array(99, dtype=np.int64)),
            'field_inventory': lambda data: data.update(unexpected=np.array(0)),
            'scalar_dtype': lambda data: data.update(fl=np.array(data['fl'], dtype=np.float32)),
            'white': lambda data: data.update(white=np.array(1., dtype=np.float64)),
            'tables_shape': lambda data: data.update(tables=data['tables'][:-1]),
            'tables_dtype': lambda data: data.update(tables=data['tables'].astype(np.float32)),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                data = {key: value.copy() for key, value in self.payload.items()}
                mutate(data)
                archive = io.BytesIO()
                np.savez(archive, **data)
                archive.seek(0)
                with self.assertRaises(ValueError):
                    boundary._load_boundary(archive, *self.context)
        with self.assertRaisesRegex(ValueError, 'context mismatch'):
            boundary.prepare_boundary(self.context[0]*1.01, *self.context[1:])

    def test_missing_or_corrupt_resource_never_falls_back(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(boundary.resources, 'files', return_value=Path(directory)), \
             mock.patch.object(boundary, 'build_capacity_tables',
                               side_effect=AssertionError('runtime capacity solve')):
            with self.assertRaisesRegex(FileNotFoundError, 'boundary_resource'):
                boundary.prepare_boundary(*self.context)
            (Path(directory)/boundary.RESOURCE_NAME).write_bytes(b'not an NPZ archive')
            with self.assertRaises(ValueError):
                boundary.prepare_boundary(*self.context)


if __name__ == '__main__':
    unittest.main()
