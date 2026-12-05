"""Tests for the manual published-release version bump."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

from bump_product_version import bump_product_version


REGISTRY = """[perceptual_grade]
version = "0.2.0"
release_repository = "rei277hz/perceptual-grade"

[future_product]
version = "4.8.2"
release_repository = "example/future-product"
"""


class BumpProductVersionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.registry = Path(self.temporary.name) / "versions.toml"
        self.registry.write_text(REGISTRY, encoding="utf-8")
        self.run = Mock(return_value=Mock(stdout=json.dumps({
            "tag_name": "v0.2.0-alpha",
            "draft": False,
            "published_at": "2026-12-05T00:00:00Z",
        })))

    def test_published_matching_release_bumps_only_selected_product(self):
        self.assertEqual(
            bump_product_version(
                "perceptual_grade", "v0.2.0-alpha", versions_path=self.registry,
                run=self.run,
            ),
            ("0.2.0", "0.2.1"),
        )
        self.assertEqual(
            self.registry.read_text(encoding="utf-8"),
            REGISTRY.replace('version = "0.2.0"', 'version = "0.2.1"'),
        )
        self.run.assert_called_once_with(
            ["gh", "api", "repos/rei277hz/perceptual-grade/releases/tags/v0.2.0-alpha"],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_rejects_tag_for_different_version_before_gh_lookup(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            bump_product_version(
                "perceptual_grade", "v0.1.0-alpha", versions_path=self.registry,
                run=self.run,
            )
        self.run.assert_not_called()
        self.assertEqual(self.registry.read_text(encoding="utf-8"), REGISTRY)

    def test_rejects_missing_release_without_changing_registry(self):
        self.run.side_effect = subprocess.CalledProcessError(1, ["gh", "api"])
        with self.assertRaises(subprocess.CalledProcessError):
            bump_product_version(
                "perceptual_grade", "v0.2.0-alpha", versions_path=self.registry,
                run=self.run,
            )
        self.assertEqual(self.registry.read_text(encoding="utf-8"), REGISTRY)

    def test_rejects_draft_release_without_changing_registry(self):
        self.run.return_value.stdout = json.dumps({
            "tag_name": "v0.2.0-alpha",
            "draft": True,
            "published_at": None,
        })
        with self.assertRaisesRegex(ValueError, "not published"):
            bump_product_version(
                "perceptual_grade", "v0.2.0-alpha", versions_path=self.registry,
                run=self.run,
            )
        self.assertEqual(self.registry.read_text(encoding="utf-8"), REGISTRY)

    def test_rejects_unknown_product_without_changing_registry(self):
        with self.assertRaisesRegex(ValueError, "not listed"):
            bump_product_version(
                "unknown_product", "v0.2.0-alpha", versions_path=self.registry,
                run=self.run,
            )
        self.run.assert_not_called()
        self.assertEqual(self.registry.read_text(encoding="utf-8"), REGISTRY)
