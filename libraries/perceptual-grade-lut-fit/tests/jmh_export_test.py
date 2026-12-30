"""The pinned JMh study file comes directly from the holdout-selected export."""
import os
from pathlib import Path
import unittest


class ExportTests(unittest.TestCase):
    def test_selected_bytes(self):
        actual = Path(os.environ["GENERATED"]).read_bytes()
        expected = Path(os.environ["FROZEN"]).read_bytes()
        self.assertTrue(actual == expected, "The selected JMh layout or its nine fitted looks changed")
