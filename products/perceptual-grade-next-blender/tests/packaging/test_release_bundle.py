"""Check the artifacts submitted as Perceptual Grade release attachments."""

from importlib.resources import files
import os
import stat
import time
import unittest
import zipfile


BLENDER_ZIP = "perceptual_grade-v0.1.0-alpha.zip"
DCTL_ZIP = "perceptual_grade_dctl-v0.1.0-alpha.zip"
SOURCE_EPOCH = int(os.environ["PG_RELEASE_SOURCE_EPOCH"])
# The DOS timestamp field rounds down to an even UTC second.
MEMBER_DATE = time.gmtime(SOURCE_EPOCH - SOURCE_EPOCH % 2)[:6]
DCTL_STAGES = (
    "1-Linear",
    "1B-XYZ-Input",
    "2-Cone-Warp",
    "3-Cone-Tone",
    "4-Cone-Adaptation",
    "5-Cone-Appearance",
    "6-XYZ-Output",
)
LICENSES = ("LICENSE-MIT", "LICENSE-APACHE")


class ReleaseBundleTests(unittest.TestCase):
    def setUp(self):
        self.resources = files("tests.perceptual_grade_blender")
        self.release = self.resources / "release"

    def test_has_only_the_tagged_attachments(self):
        self.assertEqual(
            {entry.name for entry in self.release.iterdir()},
            {BLENDER_ZIP, DCTL_ZIP},
        )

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
        for directory, suffix in (("en", ""), ("zh-Hans", "-zh-HANS")):
            for stage in DCTL_STAGES:
                filename = f"Perceptual-Grade-{stage}{suffix}.dctl"
                expected_sources[f"{directory}/{filename}"] = generated / filename

        with (self.release / DCTL_ZIP).open("rb") as bundle, zipfile.ZipFile(bundle) as archive:
            self.assertEqual(archive.namelist(), sorted(expected_sources))
            for entry in archive.infolist():
                with self.subTest(member=entry.filename):
                    self.assertEqual(archive.read(entry), expected_sources[entry.filename].read_bytes())
                    self.assertEqual(entry.date_time, MEMBER_DATE)
                    self.assertEqual(entry.extra, b"")
                    self.assertEqual(entry.create_system, 3)
                    self.assertEqual(entry.external_attr >> 16, stat.S_IFREG | 0o644)
                    self.assertEqual(entry.compress_type, zipfile.ZIP_DEFLATED)
