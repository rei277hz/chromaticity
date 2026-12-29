"""Expensive, explicit reproducibility check of the full B22 corpus."""
import os
from pathlib import Path
import unittest


class RebuildTest(unittest.TestCase):
    def test_vendored_bytes(self):
        self.assertTrue(Path(os.environ["B22_REBUILT"]).read_bytes() == Path(os.environ["B22_PROFILE"]).read_bytes(),
                        "The regenerated B22 profile differs from the vendored copy")
