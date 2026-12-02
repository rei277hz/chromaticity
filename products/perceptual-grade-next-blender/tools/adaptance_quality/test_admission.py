"""Require complete native evidence before admitting the direct approximation."""

from importlib.resources import files
import json
import unittest

from tools.perceptual_grade.adaptance_quality import admission, report


class NativeAdmissionTests(unittest.TestCase):
    def test_cpu_software_gpu_and_live_auto_full_reports(self):
        resources = files(__package__)
        current_sources = report.source_identity()
        corpus = report.corpus()
        display_identity = None
        for backend in admission.BACKENDS:
            with self.subTest(backend=backend):
                path = resources / (backend + ".json")
                receipt = json.loads(path.read_text())
                admission.validate(receipt, backend=backend, sources=current_sources, corpus=corpus)
                display = receipt["display"]
                if display_identity is None:
                    display_identity = display
                self.assertEqual(display, display_identity)
