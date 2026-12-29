"""Protect the agreed formatting boundary, including before the first commit."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import format as formatting


PRODUCT = formatting.PRODUCT.as_posix()
FORMAT_TOOLS = ["--buildifier", "/tools/buildifier", "--taplo", "/tools/taplo", "--ruff", "/tools/ruff"]


def format_argv(*arguments):
    return ["format.py", *FORMAT_TOOLS, *arguments]


class FormattingInventoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        root = patch.object(formatting, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        self.write(".gitignore", ".cargo/\nbuck-out/\nnode_modules/\n")

    def write(self, name, contents="example = 1\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)

    def track(self, names):
        subprocess.run(["git", "add", "--force", "--", *names], cwd=self.root, check=True)

    def maintained(self):
        tracked = [f"{PRODUCT}/{name}" for name in
                   ("BUCK", "PACKAGE", "proofs/inventory.bzl", "proofs/active_proof.py", "blender_manifest.toml.in")]
        tracked.append("products/versions.toml")
        untracked = [f"{PRODUCT}/{name}" for name in
                     ("tests/BUCK", "tools/BUCK_TREE", "tools/query.bxl", "tools/untracked.bzl", "tests/fixture.toml", "tests/manifest.toml.in")]
        untracked.append(f"{PRODUCT}/proofs/other/new_proof.py")
        for name in tracked + untracked:
            self.write(name)
        self.track(tracked)
        return set(tracked + untracked)

    def test_collects_tracked_and_untracked_maintained_files(self):
        expected = self.maintained()
        groups = formatting.inventory()
        self.assertEqual({name for names in groups.values() for name in names}, expected)
        self.assertEqual(groups["build"], [f"{PRODUCT}/BUCK", f"{PRODUCT}/tests/BUCK"])
        self.assertIn(f"{PRODUCT}/PACKAGE", groups["starlark"])
        self.assertIn(f"{PRODUCT}/tests/fixture.toml", groups["toml"])
        self.assertIn(f"{PRODUCT}/blender_manifest.toml.in", groups["toml"])
        self.assertIn("products/versions.toml", groups["toml"])
        self.assertIn(f"{PRODUCT}/proofs/inventory.bzl", groups["starlark"])
        self.assertEqual(groups["proofs"], [f"{PRODUCT}/proofs/active_proof.py",
                                            f"{PRODUCT}/proofs/other/new_proof.py"])

    def test_excludes_programs_generated_files_caches_and_symlinks(self):
        expected = self.maintained()
        protected = [f"{PRODUCT}/src/example.{suffix}" for suffix in
                     ("py", "rs", "ts", "js", "mjs", "css", "html", "c", "h", "dctl", "wgsl", "lean", "sh", "json", "yaml")]
        protected += ["BUCK", "build_defs/rules.bzl", "third_party/rust/Cargo.toml",
                      "third_party/rust/BUCK", "third_party/web/dependencies.bzl",
                      "libraries/perceptual-grade-core/BUCK",
                      "libraries/perceptual-grade-core/requirements/inventory.bzl",
                      "libraries/perceptual-grade-core/proofs/output_proof.py",
                      "products/hdr-color-picker-blender/BUCK",
                      "products/hdr-color-picker-blender/proofs/output_proof.py",
                      "products/hdr-color-picker-blender/blender_manifest.toml",
                      "products/perceptual-grade-dctl/product.toml.in", "products/other.toml",
                      "products/perceptual-grade-blender-backup/BUCK",
                      f"{PRODUCT}/.cargo/tracked.toml", f"{PRODUCT}/buck-out/tracked.bzl"]
        for name in protected:
            self.write(name)
        self.track(protected)
        for name in [f"{PRODUCT}/.cargo/untracked.toml", f"{PRODUCT}/buck-out/untracked.bzl",
                     f"{PRODUCT}/node_modules/package/BUCK", f"{PRODUCT}/src/untracked.py"]:
            self.write(name)
        (self.root / PRODUCT / "linked.toml").symlink_to(self.root / "third_party/rust/Cargo.toml")
        (self.root / PRODUCT / "proofs/linked_proof.py").symlink_to(self.root / PRODUCT / "src/example.py")
        self.write(f"{PRODUCT}/proofs/__pycache__/stale_proof.py")
        self.track([f"{PRODUCT}/linked.toml"])
        actual = {name for names in formatting.inventory().values() for name in names}
        self.assertEqual(actual, expected)

    def test_empty_inventory_fails_instead_of_passing_silently(self):
        self.write(f"{PRODUCT}/src/program.py")
        self.write(f"{PRODUCT}/tools/package_inventory.json", '{"key":1}')
        self.write("libraries/perceptual-grade-core/BUCK")
        self.write("products/hdr-color-picker-blender/blender_manifest.toml")
        with self.assertRaisesRegex(ValueError, "refusing an empty formatting check"):
            formatting.inventory()

    def test_sapling_inventory_collects_tracked_and_unignored_unknown_files(self):
        expected = self.maintained()
        tracked = [f"{PRODUCT}/{name}" for name in
                   ("BUCK", "PACKAGE", "proofs/inventory.bzl", "proofs/active_proof.py", "blender_manifest.toml.in")]
        tracked.append("products/versions.toml")
        unknown = [f"{PRODUCT}/{name}" for name in
                   ("tests/BUCK", "tools/BUCK_TREE", "tools/query.bxl", "tools/untracked.bzl", "tests/fixture.toml", "tests/manifest.toml.in")]
        unknown.append(f"{PRODUCT}/proofs/other/new_proof.py")
        unknown += ["libraries/perceptual-grade-core/BUCK", "products/hdr-color-picker-blender/BUCK"]
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            if command[:3] == ["git", "rev-parse", "--show-toplevel"]:
                return subprocess.CompletedProcess(command, 128, b"", b"")
            if command == ["sl", "root"]:
                return subprocess.CompletedProcess(command, 0, str(self.root).encode(), b"")
            if command == ["sl", "files", "--print0"]:
                return subprocess.CompletedProcess(command, 0, ("\0".join(tracked) + "\0").encode(), b"")
            if command == ["sl", "status", "--unknown", "--no-status", "--print0"]:
                return subprocess.CompletedProcess(command, 0, ("\0".join(unknown) + "\0").encode(), b"")
            self.fail(f"Unexpected command: {command}")

        with patch.dict(formatting.os.environ, {"CHROMATICITY_SAPLING_BIN": "sl"}), \
                patch.object(formatting.subprocess, "run", side_effect=run):
            groups = formatting.inventory()

        actual = {name for names in groups.values() for name in names}
        self.assertEqual(actual, expected)
        self.assertIn(["sl", "files", "--print0"], commands)
        self.assertIn(["sl", "status", "--unknown", "--no-status", "--print0"], commands)

    def test_check_and_fix_run_formatters_then_starlark_lint(self):
        self.write(f"{PRODUCT}/BUCK")
        self.write(f"{PRODUCT}/PACKAGE")
        self.write(f"{PRODUCT}/tools/example.bzl")
        self.write(f"{PRODUCT}/tools/query.bxl")
        self.write(f"{PRODUCT}/blender_manifest.toml.in")
        self.write("products/versions.toml")
        self.write(f"{PRODUCT}/proofs/example_proof.py")
        self.write("libraries/perceptual-grade-core/BUCK")
        self.write("products/hdr-color-picker-blender/blender_manifest.toml")
        for arguments, mode in (([], "check"), (["--fix"], "fix")):
            results = [int(mode == "check"), 0, 0, 0, 0, 0]
            with self.subTest(mode=mode), patch.object(formatting.sys, "argv", format_argv(*arguments)), \
                    patch.object(formatting, "tool", return_value="/tools/buck2") as tool, \
                    patch.object(formatting, "run", side_effect=results) as run:
                self.assertEqual(formatting.main(), int(mode == "check"))
            self.assertEqual(run.call_args_list[0].args[0],
                             ["/tools/buildifier", f"-mode={mode}", "-lint=off", "-type=build", f"{PRODUCT}/BUCK"])
            self.assertEqual(run.call_args_list[1].args[0],
                             ["/tools/buildifier", f"-mode={mode}", "-lint=off", "-type=bzl",
                              f"{PRODUCT}/PACKAGE", f"{PRODUCT}/tools/example.bzl",
                              f"{PRODUCT}/tools/query.bxl"])
            self.assertEqual(run.call_args_list[2].args[0],
                             ["/tools/taplo", "fmt", "--config", str(formatting.TAPLO_CONFIG),
                              *([] if arguments else ["--check"]),
                              f"{PRODUCT}/blender_manifest.toml.in", "products/versions.toml"])
            options = ["--isolated", "--no-cache", "--line-length", "100"]
            self.assertEqual(run.call_args_list[3].args[0],
                             ["/tools/ruff", "format", *options, *([] if arguments else ["--check"]),
                              f"{PRODUCT}/proofs/example_proof.py"])
            self.assertEqual(run.call_args_list[4].args[0],
                             ["/tools/ruff", "check", *options, "--ignore", "E712",
                              f"{PRODUCT}/proofs/example_proof.py"])
            self.assertEqual(run.call_args_list[5].args[0],
                             ["/tools/buck2", "starlark", "lint",
                              f"{PRODUCT}/tools/example.bzl", f"{PRODUCT}/tools/query.bxl"])
            self.assertEqual(run.call_count, 6)
            tool.assert_called_once_with("buck2")

    def test_starlark_lint_only_runs_for_product_bzl_or_bxl_files(self):
        self.write(f"{PRODUCT}/BUCK")
        self.write("products/hdr-color-picker-blender/rules.bzl")
        with patch.object(formatting.sys, "argv", format_argv()), \
                patch.object(formatting, "tool") as tool, patch.object(formatting, "run", return_value=0) as run:
            self.assertEqual(formatting.main(), 0)
        tool.assert_not_called()
        run.assert_called_once_with(
            ["/tools/buildifier", "-mode=check", "-lint=off", "-type=build", f"{PRODUCT}/BUCK"])

    def test_empty_format_group_never_invokes_a_recursive_default(self):
        self.write(f"{PRODUCT}/BUCK")
        with patch.object(formatting.sys, "argv", format_argv()), \
                patch.object(formatting, "tool") as tool, \
                patch.object(formatting, "run", return_value=0) as run:
            self.assertEqual(formatting.main(), 0)
        tool.assert_not_called()
        run.assert_called_once_with(
            ["/tools/buildifier", "-mode=check", "-lint=off", "-type=build", f"{PRODUCT}/BUCK"])

    def test_starlark_lint_failure_fails_check(self):
        self.write(f"{PRODUCT}/BUCK")
        self.write(f"{PRODUCT}/tools/example.bzl")
        with patch.object(formatting.sys, "argv", format_argv()), \
                patch.object(formatting, "tool", return_value="/tools/buck2") as tool, \
                patch.object(formatting, "run", side_effect=[0, 0, 1]) as run:
            self.assertEqual(formatting.main(), 1)
        self.assertEqual(run.call_args_list[-1].args[0],
                         ["/tools/buck2", "starlark", "lint", f"{PRODUCT}/tools/example.bzl"])
        tool.assert_called_once_with("buck2")

    def test_formatter_paths_are_required_arguments(self):
        with patch.object(formatting.sys, "argv", ["format.py", "--taplo", "/tools/taplo"]), \
                redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as raised:
                formatting.main()
        self.assertEqual(raised.exception.code, 2)

    def test_ruff_formats_only_proofs_and_reports_real_lint_errors(self):
        path = f"{PRODUCT}/proofs/gesture_proof.py"
        text = ("from typing import Optional\nfrom invariant_spec import claim\n\n\n"
                "@claim\ndef explicit_false(value: Optional[bool]) -> None:\n    assert value == False\n")
        unformatted = text.replace("value == False", "value==False")
        self.write(path, unformatted)
        # A user's Python settings must not bypass the CI checks.
        self.write("ruff.toml", 'lint.ignore = ["F821"]\n')

        def check(*args):
            argv = format_argv(*args)
            argv[argv.index("--ruff") + 1] = str(Path(__file__).with_name("ruff"))
            with patch.object(formatting.sys, "argv", argv):
                return formatting.main()

        self.assertEqual(check(), 1)
        self.assertEqual((self.root / path).read_text(), unformatted)
        self.assertEqual(check("--fix"), 0)
        self.assertEqual((self.root / path).read_text(), text)
        self.assertEqual(check(), 0)
        self.write(path, text.replace("assert value", "assert typo"))
        self.assertEqual(check(), 1)
        self.assertEqual(check("--fix"), 1)
        self.write(path, "def broken(\n")
        self.assertEqual(check(), 1)

    def test_other_programs_and_legacy_requirements_are_outside_the_proof_formatter(self):
        self.write(f"{PRODUCT}/BUCK")
        excluded = [f"{PRODUCT}/tools/package_inventory.json", f"{PRODUCT}/proofs/example.py",
                    f"{PRODUCT}/src/example_proof.py", f"{PRODUCT}/proofs/example.inv",
                    "libraries/invariant/proofs/lifecycle_proof.py",
                    "libraries/perceptual-grade-core/proofs/output_proof.py",
                    "products/hdr-color-picker-blender/proofs/output_proof.py"]
        original = "deliberately invalid syntax"
        for name in excluded:
            self.write(name, original)
        for arguments in ([], ["--fix"]):
            with patch.object(formatting.sys, "argv", format_argv(*arguments)), \
                    patch.object(formatting, "run", return_value=0) as run:
                self.assertEqual(formatting.main(), 0)
            mode = "fix" if arguments else "check"
            run.assert_called_once_with(
                ["/tools/buildifier", f"-mode={mode}", "-lint=off", "-type=build", f"{PRODUCT}/BUCK"])
            for name in excluded:
                self.assertEqual((self.root / name).read_bytes(), original.encode("utf-8"))


if __name__ == "__main__":
    unittest.main()
