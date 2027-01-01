"""Check the artifacts submitted as Perceptual Grade release attachments."""

from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import stat
import tempfile
import time
import tomllib
import unittest
import zipfile

import perceptual_grade_release as release


RESOURCES = files("tests.perceptual_grade_blender")
RECORD = json.loads((RESOURCES / "release.json").read_bytes())
SOURCE_EPOCH = RECORD["source_epoch"]
PRODUCTS = tomllib.loads((RESOURCES / "versions.toml").read_text(encoding="utf-8"))
PRODUCT_VERSION = PRODUCTS["perceptual_grade"]["version"]
RELEASE_TAG = f"v{PRODUCT_VERSION}-beta"
BLENDER_ZIP = f"perceptual_grade-{RELEASE_TAG}.zip"
DCTL_ZIP = f"perceptual_grade_dctl-{RELEASE_TAG}.zip"
# The DOS timestamp field rounds down to an even UTC second.
MEMBER_DATE = time.gmtime(SOURCE_EPOCH - SOURCE_EPOCH % 2)[:6]
DCTL_FILES = {"en": "Perceptual-Grade.dctl", "zh-Hans": "Perceptual-Grade-zh-HANS.dctl"}
LICENSES = ("LICENSE-MIT", "LICENSE-APACHE")


class ReleaseBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = RESOURCES
        cls.work = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.release = cls.work / "release"
        cls.template = cls.work / "node_templates.blend"
        # Exercise today's packages even after the registry or product has moved
        # past the last release. Only the public build uses the frozen digests.
        with zipfile.ZipFile(RESOURCES / "extension.zip") as extension:
            template = extension.read(release.TEMPLATE)
            index = extension.read(release.INDEX)
        cls.template.write_bytes(template)
        cls.record = dict(
            RECORD, tag=RELEASE_TAG, template_sha256=sha256(template).hexdigest(),
            index_sha256=sha256(index).hexdigest(), blender_sha256="", dctl_sha256="",
        )
        sums = cls.work / "SHA256SUMS"
        cls.build(sums, checksums=True)
        cls.hashes = {}
        for line in sums.read_text(encoding="ascii").splitlines():
            digest, name = line.split("  ")
            cls.hashes[name] = digest
        cls.record.update(blender_sha256=cls.hashes[BLENDER_ZIP], dctl_sha256=cls.hashes[DCTL_ZIP])
        cls.build(cls.release)

    @classmethod
    def build(cls, output, *, blender=RESOURCES / "extension.zip", checksums=False, **changes):
        record_path = cls.work / "release.json"
        record_path.write_text(json.dumps(cls.record | changes), encoding="utf-8")
        release.main([
            "--record", str(record_path),
            "--versions-file", str(RESOURCES / "versions.toml"),
            "--blender", str(blender),
            "--dctl", str(RESOURCES / "dctl.zip"),
            "--template", str(cls.template),
            "--candidate-checksums" if checksums else "--output-dir", str(output),
        ])

    def test_has_only_the_tagged_attachments(self):
        self.assertEqual(
            {entry.name for entry in self.release.iterdir()},
            {BLENDER_ZIP, DCTL_ZIP},
        )
        self.assertEqual(self.hashes, {
            path.name: sha256(path.read_bytes()).hexdigest() for path in self.release.iterdir()
        })

    def test_different_blender_serialization_produces_identical_attachments(self):
        rebuilt = self.work / "rebuilt.zip"
        other = b"another serialization of the same graphs"
        with zipfile.ZipFile(RESOURCES / "extension.zip") as source, zipfile.ZipFile(rebuilt, "w") as dest:
            dest.comment = source.comment
            for member in source.infolist():
                data = source.read(member)
                if member.filename == release.TEMPLATE:
                    data = other
                elif member.filename == release.INDEX:
                    data = data.replace(
                        self.record["template_sha256"].encode(), sha256(other).hexdigest().encode()
                    )
                dest.writestr(member, data)

        replay = self.work / "replay"
        self.build(replay, blender=rebuilt)
        for name in (BLENDER_ZIP, DCTL_ZIP):
            self.assertEqual((replay / name).read_bytes(), (self.release / name).read_bytes())

    def test_rejects_inconsistent_or_changed_graphs_even_during_checksum_review(self):
        for inconsistent in (True, False):
            with self.subTest(inconsistent=inconsistent):
                archive = self.work / "changed.zip"
                with zipfile.ZipFile(archive, "w") as dest:
                    dest.writestr(release.TEMPLATE, b"new serialization")
                    dest.writestr(release.INDEX, json.dumps({
                        "blend_sha256": "0" * 64 if inconsistent else sha256(b"new serialization").hexdigest(),
                        "graphs": ["different"],
                    }))
                sums = self.work / "rejected-sums"
                error = "disagree" if inconsistent else "node_templates.json SHA-256 mismatch"
                with self.assertRaisesRegex(ValueError, error):
                    self.build(sums, blender=archive, checksums=True)
                self.assertFalse(sums.exists())

    def test_release_fails_before_exporting_either_zip_on_bad_pins(self):
        output = self.work / "rejected"
        for field, value, error in (
            ("tag", "v9.9.9-beta", "does not match product version"),
            ("source_epoch", 0, "DOS date range"),
            ("template_sha256", "0" * 64, "node_templates.blend SHA-256 mismatch"),
            ("blender_sha256", "0" * 64, "perceptual_grade-v.* SHA-256 mismatch"),
            ("dctl_sha256", "0" * 64, "perceptual_grade_dctl-v.* SHA-256 mismatch"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                self.build(output, **{field: value})
            self.assertFalse(output.exists())

    def test_product_registry_has_publishable_versions_and_repositories(self):
        for product, metadata in PRODUCTS.items():
            with self.subTest(product=product):
                self.assertRegex(product, r"\A[A-Za-z0-9_-]+\Z")
                self.assertIsInstance(metadata, dict)
                version = metadata.get("version")
                repository = metadata.get("release_repository")
                self.assertIsInstance(version, str)
                self.assertIsInstance(repository, str)
                self.assertRegex(version, r"\A(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}\Z")
                self.assertRegex(repository, r"\A[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")

        self.assertEqual(PRODUCTS["perceptual_grade"]["release_repository"],
                         "rei277hz/perceptual-grade")

    def test_blender_archive_matches_the_packaged_extension(self):
        with (
            (self.release / BLENDER_ZIP).open("rb") as bundle,
            (self.resources / "extension.zip").open("rb") as extension,
            zipfile.ZipFile(bundle) as archive,
            zipfile.ZipFile(extension) as packaged,
        ):
            self.assertEqual(archive.namelist(), packaged.namelist())
            for entry, original in zip(archive.infolist(), packaged.infolist()):
                with self.subTest(member=entry.filename):
                    self.assertEqual(archive.read(entry), packaged.read(original))
                    self.assertEqual(entry.create_system, original.create_system)
                    self.assertEqual(entry.external_attr, original.external_attr)
                    self.assertEqual(entry.compress_type, original.compress_type)
                    self.assertEqual(entry.date_time, MEMBER_DATE)
                    self.assertEqual(entry.extra, b"")

    def test_dctl_archive_contains_both_locales_and_licenses(self):
        expected_sources = {name: self.resources / name for name in LICENSES}
        generated = self.resources / "dctl"
        self.assertEqual({path.name for path in generated.iterdir()}, set(DCTL_FILES.values()))
        for directory, filename in DCTL_FILES.items():
            expected_sources[f"{directory}/{filename}"] = generated / filename

        with (self.release / DCTL_ZIP).open("rb") as bundle, zipfile.ZipFile(bundle) as archive:
            self.assertEqual(archive.namelist(), sorted(expected_sources))
            for entry in archive.infolist():
                with self.subTest(member=entry.filename):
                    contents = archive.read(entry)
                    self.assertEqual(contents, expected_sources[entry.filename].read_bytes())
                    if entry.filename.endswith(".dctl"):
                        first_line = contents.decode("utf-8").splitlines()[0]
                        self.assertTrue(
                            first_line.startswith(f"// Perceptual Grade {PRODUCT_VERSION} |"),
                            first_line,
                        )
                    self.assertEqual(entry.date_time, MEMBER_DATE)
                    self.assertEqual(entry.extra, b"")
                    self.assertEqual(entry.create_system, 3)
                    self.assertEqual(entry.external_attr >> 16, stat.S_IFREG | 0o644)
                    self.assertEqual(entry.compress_type, zipfile.ZIP_DEFLATED)

    def test_blender_and_dctl_metadata_share_the_registry_version(self):
        with (self.release / BLENDER_ZIP).open("rb") as bundle, zipfile.ZipFile(bundle) as archive:
            manifest = tomllib.loads(archive.read("blender_manifest.toml").decode("utf-8"))
            self.assertIn(b'MODEL = "PG 0.1.4"', archive.read("kernel/pg014_spec.py"))
        self.assertEqual(manifest["version"], PRODUCT_VERSION)

        generated = self.resources / "dctl"
        for filename in DCTL_FILES.values():
            first_line = (generated / filename).read_text(encoding="utf-8").splitlines()[0]
            self.assertTrue(first_line.startswith(f"// Perceptual Grade {PRODUCT_VERSION} | PG 0.1.4 |"), first_line)
