"""Solver identity is validated with complete Stack helper receipts."""

import unittest

import numpy as np

from color_tools.kernel import lut
from color_tools.features.grade.stack.lut_codec import freeze_prepared, thaw_prepared
from color_tools.features.grade.stack.lut_gpu import PreparedStack


def prepared(backend="GPU"):
    size = lut.PREVIEW_SIZE
    values = np.zeros((size, size, size, 3), dtype=np.float32)
    edges = np.zeros((3, size, size, size, 3), dtype=np.float32)
    cube = lut.LinearCube(values, edges, "signature", "ACEScg", np.eye(3),
                          np.eye(3), size)
    return PreparedStack((), "ACEScg", cube, backend=backend)


class LUTCodecTests(unittest.TestCase):
    def test_solver_identity_roundtrips_and_defaults_to_gpu(self):
        self.assertEqual(thaw_prepared(freeze_prepared(prepared())).backend, "GPU")
        self.assertEqual(thaw_prepared(freeze_prepared(prepared("CPU"))).backend, "CPU")

    def test_missing_or_invalid_solver_identity_is_rejected(self):
        payload = freeze_prepared(prepared())
        payload.pop("backend")
        with self.assertRaises(KeyError):
            thaw_prepared(payload)
        for backend in (None, "cpu", "UNKNOWN"):
            with self.subTest(backend=backend):
                payload["backend"] = backend
                with self.assertRaisesRegex(ValueError, "solver backend"):
                    thaw_prepared(payload)


if __name__ == "__main__":
    unittest.main()
