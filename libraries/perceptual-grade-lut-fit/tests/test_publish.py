"""Check the real study snapshot and the single-file publication boundary."""

import hashlib
from html import unescape
import json
import os
from pathlib import Path
import tempfile
import unittest
import zipfile

from lut_fit_publish.publish import main
from web_build.site_publish import publish_archive


class StudyPublishTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.checkout = self.root / "website"
        (self.checkout / ".git").mkdir(parents=True)
        self.destination = self.checkout / "lut-fit"

    def test_publish_only_the_built_explorer(self):
        sibling = self.checkout / "lut-editor"
        sibling.mkdir()
        (sibling / "index.html").write_bytes(b"editor")
        args = ["--destination", str(self.destination)]
        main(args)
        page = self.destination / "index.html"
        expected = Path(os.environ["STUDY_HTML"]).read_bytes()
        self.assertEqual(page.read_bytes(), expected)
        self.assertIn(b'id="study" type="application/json"', expected)
        self.assertIn(b'href="#history"', expected)
        self.assertIn(b'href="#f9"', expected)
        self.assertIn(b'id="variants"', expected)
        self.assertIn(b'id="f9Archive"', expected)
        self.assertEqual(expected.count(b"srcdoc='"), 2)
        self.assertIn(b'id="ranking"', expected)
        self.assertIn(b'id="placements"', expected)
        current, encoded = expected.split(b"srcdoc='", 1)
        self.assertGreaterEqual(current.count(b"<polyline"), 4)
        historical = unescape(encoded.split(b"'></iframe>", 1)[0].decode()).encode()
        preview = historical.split(b'<div id="preview">', 1)[1].split(b'<div id="explorer" hidden>', 1)[0]
        self.assertEqual(preview.count(b"<polyline"), 4)
        self.assertEqual(preview.count(b"<table"), 2)
        self.assertNotIn(b"<!--initial-view-->", historical)
        self.assertNotIn(b"validation_sha256", expected)
        self.assertNotIn(b"best_unit", expected)
        self.assertNotIn(b'"unit":', expected)
        self.assertNotIn(b'"units":', expected)
        (self.destination / "stale.txt").write_bytes(b"previous snapshot")
        main(args)
        self.assertEqual(list(self.destination.iterdir()), [page])
        self.assertEqual(page.read_bytes(), expected)
        self.assertEqual((sibling / "index.html").read_bytes(), b"editor")

    def test_reject_extra_files_even_with_matching_checksums(self):
        self.destination.mkdir()
        page = self.destination / "index.html"
        page.write_bytes(b"previous snapshot")
        archive = self.root / "site.zip"
        manifest = self.root / "manifest.json"
        for extra in (None, "report.json", "grades/example.exr", "images/"):
            with self.subTest(extra=extra):
                entries = {"index.html": b"replacement"}
                if extra:
                    entries[extra] = b""
                with zipfile.ZipFile(archive, "w") as bundle:
                    for name, data in entries.items():
                        bundle.writestr(name, data)
                manifest.write_text(json.dumps({
                    "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                    "files": {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()
                              if not name.endswith("/")},
                }))
                # The default WebAssembly application contract remains strict.
                with self.assertRaises(ValueError):
                    publish_archive(archive, manifest, self.destination, standalone_html=extra is not None)
                self.assertEqual(page.read_bytes(), b"previous snapshot")
