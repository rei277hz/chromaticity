"""Acceptance checks for replacing only the LUT editor in a site checkout."""

import hashlib
from importlib.resources import as_file, files
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from perceptual_grade_lut_editor_publish.publish import main, publish_archive


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.checkout = self.root / "website"
        self.checkout.mkdir()
        (self.checkout / ".git").mkdir()
        (self.checkout / ".git" / "config").write_bytes(b"keep Git metadata")
        (self.checkout / "color-picker").mkdir()
        (self.checkout / "color-picker" / "index.html").write_bytes(b"keep sibling")
        self.destination = self.checkout / "lut-editor"
        self.destination.mkdir()
        (self.destination / "stale.txt").write_bytes(b"old publication")
        self.archive = self.root / "site.zip"
        self.manifest = self.root / "manifest.json"
        self.site = {
            "index.html": b'<script type="module" src="./assets/main.js"></script>',
            "THIRD_PARTY_NOTICES.txt": b"dependency notices",
            "assets/main.js": b'console.log("lut editor");',
            "assets/main.css": b"body { margin: 0; }",
            "assets/editor.wasm": bytes(range(256)),
        }

    def write_archive(self, extra=(), inventory=None):
        with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_STORED) as bundle:
            for name, data in self.site.items():
                bundle.writestr(name, data)
            for name, data in extra:
                bundle.writestr(name, data)
        if inventory is None:
            inventory = {name: hashlib.sha256(data).hexdigest() for name, data in self.site.items()}
        self.manifest.write_text(json.dumps({
            "files": inventory,
            "sha256": hashlib.sha256(self.archive.read_bytes()).hexdigest(),
        }))

    def snapshot(self):
        result = {}
        for path in self.checkout.rglob("*"):
            relative = str(path.relative_to(self.checkout))
            result[relative] = ("link", str(path.readlink())) if path.is_symlink() else (
                ("directory",) if path.is_dir() else ("file", path.read_bytes()))
        return result

    def test_replaces_only_editor_with_exact_bytes(self):
        (self.destination / ".hidden").write_bytes(b"stale")
        (self.destination / "old-dir").mkdir()
        (self.destination / "old-dir" / "old").write_bytes(b"stale")
        self.write_archive()
        self.assertEqual(
            publish_archive(self.archive, self.manifest, self.destination,
                            site_name="Perceptual Grade LUT Editor"),
            len(self.site),
        )
        self.assertEqual({str(path.relative_to(self.destination)): path.read_bytes()
                          for path in self.destination.rglob("*") if path.is_file()}, self.site)
        self.assertEqual((self.checkout / "color-picker" / "index.html").read_bytes(), b"keep sibling")
        self.assertEqual((self.checkout / ".git" / "config").read_bytes(), b"keep Git metadata")

    def test_rejects_invalid_archive_without_replacing_target(self):
        self.write_archive()
        before = self.snapshot()
        self.archive.write_bytes(b"not a ZIP")
        self.manifest.write_text(json.dumps({
            "files": {name: hashlib.sha256(data).hexdigest() for name, data in self.site.items()},
            "sha256": hashlib.sha256(self.archive.read_bytes()).hexdigest(),
        }))
        with self.assertRaises((ValueError, zipfile.BadZipFile)):
            publish_archive(self.archive, self.manifest, self.destination,
                            site_name="Perceptual Grade LUT Editor")
        self.assertEqual(self.snapshot(), before)

    def test_rejects_checksum_and_unsafe_destination(self):
        self.write_archive()
        manifest = json.loads(self.manifest.read_text())
        manifest["sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            publish_archive(self.archive, self.manifest, self.destination,
                            site_name="Perceptual Grade LUT Editor")
        with self.assertRaises(ValueError):
            publish_archive(self.archive, self.manifest, self.checkout,
                            site_name="Perceptual Grade LUT Editor")

    def test_cli_publishes_the_built_site_zip_and_preserves_checkout_siblings(self):
        resources = files("perceptual_grade_lut_editor_publish")
        with as_file(resources / "perceptual-grade-lut-editor.zip") as archive, \
                as_file(resources / "manifest.json") as manifest_path:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(main(["--destination", str(self.destination)]), None)
            published = {path.relative_to(self.destination).as_posix(): path.read_bytes()
                         for path in self.destination.rglob("*") if path.is_file()}
            self.assertEqual(set(published), set(manifest["files"]))
            for name, data in published.items():
                self.assertEqual(hashlib.sha256(data).hexdigest(), manifest["files"][name])
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), manifest["sha256"])
        self.assertEqual((self.checkout / "color-picker" / "index.html").read_bytes(), b"keep sibling")
        self.assertEqual((self.checkout / ".git" / "config").read_bytes(), b"keep Git metadata")


if __name__ == "__main__":
    unittest.main()
