"""Exercise publication against disposable worktrees without network access."""

from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from product_install import publish_extension


class PublishExtensionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.destination = Path(temporary.name) / "perceptual-grade"
        self.destination.mkdir()
        (self.destination / ".git").mkdir()
        self.old_file = self.destination / ".stale"
        self.old_file.write_bytes(b"previous checkout")
        self.git_file = self.destination / ".git" / "config"
        self.git_file.write_bytes(b"keep git metadata")
        self.registry_version = "0.2.0"
        self.archive_version = "0.2.0"
        self.template_files = {"kernel/node_templates.blend": b"graphs", "kernel/node_templates.json": b"{}\n"}
        self.origin = "git@github.com:rei277hz/perceptual-grade.git"
        self.worktree_root = self.destination
        self.buck_build_fails = False
        self.source_fetch_fails = False
        self.buck_commands = []
        self.commit = "a" * 40
        self.expected_fetch_ref = "refs/heads/main"
        self.output = io.StringIO()
        patches = (
            patch.object(publish_extension.shutil, "which", return_value="/tools/buck2"),
            patch.object(publish_extension.subprocess, "run", side_effect=self.run_command),
            redirect_stdout(self.output),
        )
        for context in patches:
            self.enterContext(context)

    def run_command(self, args, **kwargs):
        if args[:3] == ["git", "init", "--quiet"]:
            self.assertTrue(kwargs["check"])
            self.checkout = Path(args[3])
            self.checkout.mkdir()
        elif args[:2] == ["git", "fetch"]:
            self.assertEqual(args[2:], [
                "--quiet", "--no-tags", "--depth", "1",
                "https://github.com/rei277hz/chromaticity.git",
                self.expected_fetch_ref,
            ])
            self.assertEqual(kwargs["cwd"], self.checkout)
            self.assertTrue(kwargs["check"])
            if self.source_fetch_fails:
                raise subprocess.CalledProcessError(1, args)
        elif args[:2] == ["git", "checkout"]:
            self.assertEqual(args[2:], ["--quiet", "--detach", "FETCH_HEAD"])
            self.assertEqual(kwargs["cwd"], self.checkout)
            self.assertTrue(kwargs["check"])
            versions = self.checkout / publish_extension.VERSIONS_PATH
            versions.parent.mkdir(parents=True)
            versions.write_text(self.versions(self.registry_version), encoding="utf-8")
        elif args[:2] == ["git", "-C"]:
            answers = {
                ("rev-parse", "--show-toplevel"): str(self.worktree_root),
                ("config", "--local", "--get", "remote.origin.url"): self.origin,
                ("rev-parse", "HEAD"): self.commit,
                ("show", "-s", "--format=%ct", "HEAD"): "1798822407",
            }
            if args[-1] == "HEAD":
                self.assertEqual(Path(args[2]), self.checkout)
            else:
                self.assertEqual(Path(args[2]), self.destination)
            return subprocess.CompletedProcess(args, 0, stdout=answers[tuple(args[3:])] + "\n")
        else:
            self.buck_commands.append(args)
            self.assertEqual(args[:3], ["/tools/buck2", "--isolation-dir", "v2"])
            self.assertEqual(kwargs["cwd"], self.checkout)
            if args[3] == "build":
                self.assertEqual(args[4:-1], [
                    "--remote-only", "//products/perceptual-grade-blender:extension[zip]",
                    "--out",
                ])
                self.assertTrue(kwargs["check"])
                if self.buck_build_fails:
                    raise subprocess.CalledProcessError(1, args)
                archive = Path(args[-1])
                with zipfile.ZipFile(archive, "w") as bundle:
                    bundle.writestr("__init__.py", b"# extension\n")
                    bundle.writestr("blender_manifest.toml", self.manifest(self.archive_version))
                    for name, contents in self.template_files.items():
                        bundle.writestr(name, contents)
                self.digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            else:
                self.assertEqual(args[3:], ["kill"])
        return subprocess.CompletedProcess(args, 0)

    @staticmethod
    def manifest(version):
        return f'id = "perceptual_grade"\nversion = "{version}"\n'

    @staticmethod
    def versions(version):
        return f'[perceptual_grade]\nversion = "{version}"\n'

    def test_builds_upstream_zip_and_replaces_downstream_files(self):
        publish_extension.publish_latest(self.destination)

        self.assertEqual({path.name for path in self.destination.iterdir()}, {
            ".git", "__init__.py", "blender_manifest.toml", "kernel",
        })
        self.assertEqual(self.git_file.read_bytes(), b"keep git metadata")
        self.assertEqual((self.destination / "__init__.py").read_bytes(), b"# extension\n")
        self.assertEqual((self.destination / "blender_manifest.toml").read_bytes(),
                         self.manifest("0.2.0").encode())
        self.assertFalse(self.checkout.exists())
        self.assertEqual([command[3] for command in self.buck_commands], ["build", "kill"])
        self.assertIn(self.commit, self.output.getvalue())
        self.assertIn(self.digest, self.output.getvalue())
        self.assertIn("Source epoch: 1798822407", self.output.getvalue())
        for name in self.template_files:
            digest = hashlib.sha256((self.destination / name).read_bytes()).hexdigest()
            self.assertIn(f"{name} SHA-256: {digest}", self.output.getvalue())

    def test_missing_release_input_preserves_worktree(self):
        del self.template_files["kernel/node_templates.json"]
        with self.assertRaisesRegex(ValueError, "node_templates.json"):
            publish_extension.publish_latest(self.destination)
        self.assertTrue(self.old_file.exists())

    def test_rejects_different_origin_and_nested_worktree_before_clone(self):
        self.origin = "https://github.com/rei277hz/chromaticity.git"
        with self.assertRaisesRegex(ValueError, "Destination origin"):
            publish_extension.publish_latest(self.destination)
        self.origin = "https://github.com/rei277hz/perceptual-grade.git"
        self.worktree_root = self.destination.parent
        with self.assertRaisesRegex(ValueError, "root of its Git worktree"):
            publish_extension.publish_latest(self.destination)
        self.assertFalse(hasattr(self, "checkout"))
        self.assertTrue(self.old_file.exists())

    def test_rejects_invalid_registry_versions_before_build(self):
        self.expected_fetch_ref = self.commit
        for version in ("0.2", "00.2.0", "0.2.0-alpha"):
            with self.subTest(version=version):
                self.registry_version = version
                with self.assertRaisesRegex(ValueError, "invalid.*version"):
                    publish_extension.publish_latest(
                        self.destination,
                        source_commit=self.commit,
                    )
                self.assertEqual(self.buck_commands, [])
                self.assertTrue(self.old_file.exists())

    def test_rejects_wrong_zip_version_before_replacement(self):
        self.archive_version = "0.3.0"
        self.expected_fetch_ref = self.commit
        with self.assertRaisesRegex(ValueError, r"0\.2\.0"):
            publish_extension.publish_latest(self.destination, source_commit=self.commit)
        self.assertTrue(self.old_file.exists())

    def test_failed_build_stops_nested_daemon_and_preserves_worktree(self):
        self.buck_build_fails = True
        with self.assertRaises(subprocess.CalledProcessError):
            publish_extension.publish_latest(self.destination)
        self.assertEqual([command[3] for command in self.buck_commands], ["build", "kill"])
        self.assertFalse(self.checkout.exists())
        self.assertTrue(self.old_file.exists())

    def test_pinned_source_derives_manifest_version_and_verifies_checkout(self):
        self.expected_fetch_ref = self.commit
        self.registry_version = self.archive_version = "0.3.0"
        publish_extension.main(["--source-commit", self.commit, "--destination", str(self.destination)])

        self.assertIn(f"Perceptual Grade 0.3.0 from upstream commit {self.commit}",
                      self.output.getvalue())
        self.assertIn(f"Source commit: {self.commit}", self.output.getvalue())
        self.assertEqual((self.destination / "blender_manifest.toml").read_text(),
                         self.manifest("0.3.0"))

    def test_rejects_source_checkout_that_does_not_match_requested_sha(self):
        self.expected_fetch_ref = "b" * 40
        with self.assertRaisesRegex(ValueError, "Checked out source commit"):
            publish_extension.publish_latest(self.destination, source_commit=self.expected_fetch_ref)

        self.assertEqual(self.buck_commands, [])
        self.assertTrue(self.old_file.exists())

    def test_rejects_invalid_or_abbreviated_source_sha_before_clone(self):
        with self.assertRaisesRegex(ValueError, "full 40-character"):
            publish_extension.publish_latest(self.destination, source_commit="b" * 12)
        self.assertFalse(hasattr(self, "checkout"))

    def test_failed_pinned_fetch_preserves_destination(self):
        self.expected_fetch_ref = self.commit
        self.source_fetch_fails = True

        with self.assertRaises(subprocess.CalledProcessError):
            publish_extension.publish_latest(self.destination, source_commit=self.commit)

        self.assertEqual(self.buck_commands, [])
        self.assertTrue(self.old_file.exists())


if __name__ == "__main__":
    unittest.main()
