"""Exercise the downstream publisher using local Git remotes and command fakes."""

import errno
import json
import os
import pty
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from importlib.resources import files


RACING_UPSTREAM_COMMIT = "c" * 40
SIGNING_KEY = "35C91C0361F52209"
SIGNING_FINGERPRINT = "16C91356883950CF319E9B7A35C91C0361F52209"
PACKAGE_FILES = {
    "__init__.py": "# Perceptual Grade package\n",
    "blender_manifest.toml": 'id = "perceptual_grade"\nversion = "0.2.0"\n',
}
UPSTREAM_VERSIONS = (
    '[perceptual_grade]\nversion = "0.2.0"\n'
    'release_repository = "rei277hz/perceptual-grade"\n'
)
class SyncDownstreamTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.real_git = shutil.which("git")
        self.assertIsNotNone(self.real_git, "Git is required for the offline publication fixture")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.upstream_remote = self.root / "chromaticity.git"
        self.upstream_seed = self.root / "upstream-seed"
        self.remote = self.root / "downstream.git"
        self.seed = self.root / "seed"
        self.state_path = self.root / "scenario.json"
        self.git_log = self.root / "git-commands.jsonl"
        self.gpg_log = self.root / "gpg-commands.jsonl"
        self.gh_log = self.root / "gh-commands.jsonl"
        self.script = files("tests.perceptual_grade_blender") / "sync_downstream.sh"
        self.repo = self.root / "chromaticity"
        self.script_copy = (
            self.repo
            / "products"
            / "perceptual-grade-next-blender"
            / "tools"
            / "sync_downstream.sh"
        )
        self.script_copy.parent.mkdir(parents=True)
        shutil.copyfile(self.script, self.script_copy)
        self.script_copy.chmod(0o755)

        self._write_executable("gh", self._gh_program())
        self._write_executable("buck2", self._buck_program())
        self._write_executable("gpg", self._gpg_program())
        self._write_executable("sl", self._sl_program())
        self._write_executable("git", self._git_program())
        self._create_upstream()
        self._create_remote()
        self._write_state()

    def _write_executable(self, name, contents):
        path = self.bin / name
        path.write_text(contents, encoding="utf-8")
        path.chmod(0o755)
        return path

    @staticmethod
    def _gh_program():
        return """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys

arguments = sys.argv[1:]
with Path(os.environ["GH_LOG"]).open("a", encoding="utf-8") as log:
    log.write(json.dumps(arguments) + "\\n")
if not arguments or arguments[0] != "api":
    raise SystemExit("unexpected gh command")
endpoint = next((value.lstrip("/") for value in arguments[1:]
                 if value.startswith("repos/") or value.startswith("/repos/")
                 or value == "user"), "")
state_path = Path(os.environ["SCENARIO_PATH"])
state = json.loads(state_path.read_text(encoding="utf-8"))

def emit(value):
    print(value)

if endpoint == "user":
    emit("rei277hz")
elif endpoint == "repos/rei277hz/chromaticity":
    emit("main")
elif endpoint == "repos/rei277hz/perceptual-grade":
    emit("main")
elif endpoint == "repos/rei277hz/chromaticity/commits/main":
    count = state.get("upstream_ref_reads", 0) + 1
    state["upstream_ref_reads"] = count
    state_path.write_text(json.dumps(state), encoding="utf-8")
    emit(state.get("racing_upstream") if count >= 2 and state.get("racing_upstream")
         else state["upstream_sha"])
elif endpoint == "repos/rei277hz/perceptual-grade/commits/main":
    count = state.get("downstream_ref_reads", 0) + 1
    state["downstream_ref_reads"] = count
    if count == 2 and state.get("race_downstream"):
        environment = dict(os.environ)
        environment["GIT_DIR"] = state["remote"]
        tree = subprocess.check_output(
            [os.environ["REAL_GIT"], "--git-dir", state["remote"], "rev-parse",
             state["downstream_sha"] + "^{tree}"], text=True).strip()
        environment.update({"GIT_AUTHOR_NAME": "Race", "GIT_AUTHOR_EMAIL": "race@example.invalid",
                            "GIT_COMMITTER_NAME": "Race", "GIT_COMMITTER_EMAIL": "race@example.invalid"})
        commit = subprocess.check_output(
            [os.environ["REAL_GIT"], "--git-dir", state["remote"], "commit-tree",
             tree, "-p", state["downstream_sha"], "-m", "Concurrent downstream update"],
            env=environment, text=True).strip()
        subprocess.run(
            [os.environ["REAL_GIT"], "--git-dir", state["remote"], "update-ref",
             "refs/heads/main", commit, state["downstream_sha"]], check=True)
    state_path.write_text(json.dumps(state), encoding="utf-8")
    if state.get("race_downstream") and count >= 2:
        emit(subprocess.check_output(
            [os.environ["REAL_GIT"], "--git-dir", state["remote"], "rev-parse",
             "refs/heads/main"], text=True).strip())
    else:
        emit(subprocess.check_output(
            [os.environ["REAL_GIT"], "--git-dir", state["remote"], "rev-parse",
             "refs/heads/main"], text=True).strip())
elif endpoint.startswith("repos/rei277hz/chromaticity/compare/"):
    comparison = endpoint.rsplit("/", 1)[1]
    base, separator, head = comparison.partition("...")
    if not separator or head != state["upstream_sha"]:
        raise SystemExit("unexpected upstream comparison: " + comparison)
    emit(state["compare_status"])
elif endpoint.startswith("repos/rei277hz/chromaticity/contents/"):
    import base64
    version = state.get("upstream_version", "0.2.0")
    registry = (
        f"[other]\\nversion='9.9.9'\\n[perceptual_grade]  # selected product\\nversion='{version}'\\n"
        'release_repository = "rei277hz/perceptual-grade"\\n'
    )
    emit(base64.b64encode(registry.encode("ascii")).decode("ascii"))
elif endpoint.startswith("repos/rei277hz/perceptual-grade/commits/"):
    query = next((value for value in arguments if value.startswith(".commit.")), "")
    if query == ".commit.verification.verified":
        emit("true")
    else:
        emit(state["recorded_message"])
else:
    raise SystemExit("unexpected gh api endpoint: " + endpoint)
"""

    @staticmethod
    def _buck_program():
        return """#!/usr/bin/env python3
import os
from pathlib import Path
import subprocess
import sys

arguments = sys.argv[1:]
if "kill" in arguments:
    raise SystemExit(0)
if "run" not in arguments or "//products/perceptual-grade-next-blender:publish" not in arguments:
    raise SystemExit("unexpected Buck2 command: " + " ".join(arguments))
try:
    destination = Path(arguments[arguments.index("--destination") + 1])
except (ValueError, IndexError):
    raise SystemExit("Buck2 publisher did not receive --destination")
source_commit = arguments[arguments.index("--source-commit") + 1]
if source_commit != os.environ["EXPECTED_UPSTREAM_SHA"]:
    raise SystemExit("Buck2 publisher received the wrong source commit")
checkout_commit = subprocess.check_output(
    [os.environ["REAL_GIT"], "rev-parse", "HEAD"],
    cwd=Path.cwd(),
    text=True,
).strip()
if checkout_commit != source_commit:
    raise SystemExit("Buck2 publisher did not run from the pinned upstream checkout")
if os.environ.get("PACKAGE_UNCHANGED") != "1":
    for relative_path, contents in {
        "__init__.py": "# Published package update\\n",
        "blender_manifest.toml": 'id = "perceptual_grade"\\nversion = "0.2.0"\\n',
    }.items():
        (destination / relative_path).write_text(contents, encoding="utf-8")
"""

    @staticmethod
    def _gpg_program():
        return """#!/usr/bin/env python3
import json
import os
import sys

arguments = sys.argv[1:]
with open(os.environ["GPG_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(arguments) + "\\n")
if "--list-secret-keys" in arguments or "--list-keys" in arguments:
    print("sec:u:4096:1:" + os.environ["SIGNING_KEY"] + ":0:0:::::scSC:::#::")
    print("fpr:::::::::" + os.environ["SIGNING_FINGERPRINT"] + ":")
    raise SystemExit(0)
if "--verify" in arguments:
    status_fd = next((value.split("=", 1)[1] for value in arguments
                      if value.startswith("--status-fd=")), "2")
    status_stream = sys.stdout if status_fd == "1" else sys.stderr
    print("[GNUPG:] NEWSIG", file=status_stream)
    print("[GNUPG:] GOODSIG " + os.environ["SIGNING_KEY"] +
          " Test Publisher", file=status_stream)
    print("[GNUPG:] VALIDSIG " + os.environ["SIGNING_FINGERPRINT"] +
          " 2026-12-05 1796440000 0 4 0 1 10 00 " +
          os.environ["SIGNING_FINGERPRINT"],
          file=status_stream)
    print("[GNUPG:] TRUST_ULTIMATE 0 pgp", file=status_stream)
    raise SystemExit(0)
if os.environ.get("SIGNING_FAIL") == "1":
    raise SystemExit(2)
status_fd = next((int(value.split("=", 1)[1]) for value in arguments
                  if value.startswith("--status-fd=")), 2)
os.write(status_fd, (
    "[GNUPG:] SIG_CREATED D 1 10 00 1796440000 " +
    os.environ["SIGNING_FINGERPRINT"] + "\\n"
).encode("utf-8"))
signature = "-----BEGIN PGP SIGNATURE-----\\n\\nZmFrZS1zaWduYXR1cmU=\\n-----END PGP SIGNATURE-----\\n"
output_index = next((index for index, value in enumerate(arguments)
                     if value in {"--output", "-o"}), None)
if output_index is None:
    sys.stdout.write(signature)
elif arguments[output_index + 1] == "-":
    sys.stdout.write(signature)
else:
    with open(arguments[output_index + 1], "w", encoding="ascii") as output:
        output.write(signature)
"""

    @staticmethod
    def _sl_program():
        return """#!/usr/bin/env sh
if [ "$1" = root ]; then
    printf '%s\\n' "$EXPECTED_ROOT"
elif [ "$1" = config ]; then
    case "$2" in
        gpg.enabled) printf 'true\\n' ;;
        signing.backend) printf 'gpg\\n' ;;
        signing.key) printf '%s\\n' "$SIGNING_KEY" ;;
        *) exit 1 ;;
    esac
fi
"""

    @staticmethod
    def _git_program():
        return """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

arguments = sys.argv[1:]
with Path(os.environ["GIT_LOG"]).open("a", encoding="utf-8") as log:
    log.write(json.dumps(arguments) + "\\n")
if "verify-commit" in arguments:
    raise SystemExit(0)
if "show" in arguments and any(value == "--format=%GP" for value in arguments):
    print(os.environ["SIGNING_FINGERPRINT"])
    raise SystemExit(0)
arguments = [
    os.environ["DOWNSTREAM_REMOTE"]
    if value == "https://github.com/rei277hz/perceptual-grade.git"
    else os.environ["UPSTREAM_REMOTE"]
    if value == "https://github.com/rei277hz/chromaticity.git"
    else value
    for value in arguments
]
os.execv(os.environ["REAL_GIT"], [os.environ["REAL_GIT"], *arguments])
"""

    def _create_upstream(self):
        self._run_git("init", "--bare", "--initial-branch=main", str(self.upstream_remote))
        self._run_git("init", "--initial-branch=main", str(self.upstream_seed))
        self._run_git("-C", str(self.upstream_seed), "config", "user.name", "Upstream")
        self._run_git("-C", str(self.upstream_seed), "config", "user.email", "upstream@example.invalid")
        manifest = (
            self.upstream_seed
            / "products"
            / "perceptual-grade-next-blender"
            / "blender_manifest.toml"
        )
        manifest.parent.mkdir(parents=True)
        manifest.write_text(PACKAGE_FILES["blender_manifest.toml"], encoding="utf-8")
        versions = self.upstream_seed / "products" / "versions.toml"
        versions.parent.mkdir(parents=True, exist_ok=True)
        versions.write_text(UPSTREAM_VERSIONS, encoding="utf-8")
        self._run_git("-C", str(self.upstream_seed), "add", "--all")
        self._run_git("-C", str(self.upstream_seed), "commit", "--message", "Upstream source")
        self.upstream_previous_sha = self._run_git(
            "-C", str(self.upstream_seed), "rev-parse", "HEAD"
        ).stdout.strip()
        (self.upstream_seed / "README.md").write_text(
            "Pinned upstream commit\n", encoding="utf-8"
        )
        self._run_git("-C", str(self.upstream_seed), "add", "--all")
        self._run_git("-C", str(self.upstream_seed), "commit",
                      "--message", "New downstream release")
        self._run_git("-C", str(self.upstream_seed), "remote", "add", "origin", str(self.upstream_remote))
        self._run_git("-C", str(self.upstream_seed), "push", "origin", "main")
        self.upstream_sha = self._run_git(
            "-C", str(self.upstream_seed), "rev-parse", "HEAD"
        ).stdout.strip()
        self.sync_message = (
            "Sync from https://github.com/rei277hz/chromaticity/commit/"
            + self.upstream_previous_sha
        )

    def _create_remote(self):
        self._run_git("init", "--bare", "--initial-branch=main", str(self.remote))
        self._run_git("init", "--initial-branch=main", str(self.seed))
        self._run_git("-C", str(self.seed), "config", "user.name", "Initial Publisher")
        self._run_git("-C", str(self.seed), "config", "user.email", "publisher@example.invalid")
        for name, contents in PACKAGE_FILES.items():
            (self.seed / name).write_text(contents, encoding="utf-8")
        self._run_git("-C", str(self.seed), "add", "--all")
        self._run_git("-C", str(self.seed), "commit", "--message", self.sync_message)
        self._run_git("-C", str(self.seed), "remote", "add", "origin", str(self.remote))
        self._run_git("-C", str(self.seed), "push", "origin", "main")
        self.downstream_sha = self._run_git(
            "-C", str(self.seed), "rev-parse", "HEAD"
        ).stdout.strip()

    def _run_git(self, *arguments):
        return subprocess.run(
            ["git", *arguments],
            check=True,
            capture_output=True,
            text=True,
            env={**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"},
        )

    def _write_state(self, *, recorded_message=None, **overrides):
        state = {
            "remote": str(self.remote),
            "upstream_sha": self.upstream_sha,
            "downstream_sha": getattr(self, "downstream_sha", ""),
            "recorded_message": (
                recorded_message if recorded_message is not None else self.sync_message
            ),
            "compare_status": "ahead",
            "published_sha": "",
            "downstream_ref_reads": 0,
            "upstream_ref_reads": 0,
            **overrides,
        }
        self.state_path.write_text(json.dumps(state), encoding="utf-8")

    def _environment(self, **overrides):
        environment = {
            **os.environ,
            "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
            "GH_BIN": str(self.bin / "gh"),
            "BUCK2_BIN": str(self.bin / "buck2"),
            "GPG_BIN": str(self.bin / "gpg"),
            "SL_BIN": str(self.bin / "sl"),
            "SIGNING_KEY": SIGNING_KEY,
            "SIGNING_FINGERPRINT": SIGNING_FINGERPRINT,
            "REAL_GIT": self.real_git,
            "DOWNSTREAM_REMOTE": str(self.remote),
            "UPSTREAM_REMOTE": str(self.upstream_remote),
            "GIT_LOG": str(self.git_log),
            "GPG_LOG": str(self.gpg_log),
            "GH_LOG": str(self.gh_log),
            "SCENARIO_PATH": str(self.state_path),
            "EXPECTED_UPSTREAM_SHA": self.upstream_sha,
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": "Sync Test",
            "GIT_AUTHOR_EMAIL": "sync-test@example.invalid",
            "GIT_COMMITTER_NAME": "Sync Test",
            "GIT_COMMITTER_EMAIL": "sync-test@example.invalid",
            "EXPECTED_ROOT": str(self.repo),
        }
        environment.update(overrides)
        return environment

    def _run_script(self, **overrides):
        master, slave = pty.openpty()
        process = None
        try:
            process = subprocess.Popen(
                [str(self.script_copy)],
                stdin=slave,
                stdout=slave,
                stderr=subprocess.PIPE,
                text=True,
                env=self._environment(**overrides),
            )
            os.close(slave)
            slave = -1
            try:
                _, stderr = process.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                self.fail("Sync script exceeded the 60 second test limit")
            output = bytearray()
            while True:
                try:
                    chunk = os.read(master, 4096)
                except OSError as error:
                    if error.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                output.extend(chunk)
            return subprocess.CompletedProcess(
                [str(self.script_copy)],
                process.returncode,
                stdout=output.decode("utf-8", errors="replace"),
                stderr=stderr,
            )
        finally:
            if slave >= 0:
                os.close(slave)
            os.close(master)

    def _remote_tip(self):
        return self._run_git(
            "--git-dir", str(self.remote), "rev-parse", "refs/heads/main"
        ).stdout.strip()

    def _git_invocations(self):
        if not self.git_log.exists():
            return []
        return [json.loads(line) for line in self.git_log.read_text().splitlines()]

    def test_publishes_a_signed_commit_for_an_identical_package(self):
        self._write_state()

        result = self._run_script(PACKAGE_UNCHANGED="1")

        self.assertEqual(
            result.returncode,
            0,
            result.stdout + result.stderr + self.gpg_log.read_text(),
        )
        tip = self._remote_tip()
        self.assertNotEqual(tip, self.downstream_sha)
        self.assertEqual(
            self._run_git("--git-dir", str(self.remote), "show", "-s", "--format=%B", tip)
            .stdout.strip(),
            "Sync from https://github.com/rei277hz/chromaticity/commit/" + self.upstream_sha,
        )
        self.assertEqual(
            self._run_git("--git-dir", str(self.remote), "rev-parse", tip + "^")
            .stdout.strip(),
            self.downstream_sha,
        )
        self.assertEqual(
            self._run_git("--git-dir", str(self.remote), "rev-parse", tip + "^{tree}")
            .stdout.strip(),
            self._run_git("--git-dir", str(self.remote), "rev-parse",
                          self.downstream_sha + "^{tree}").stdout.strip(),
        )
        commit_args = next(args for args in self._git_invocations()
                           if "commit" in args and "--allow-empty" in args)
        self.assertTrue(any(argument.startswith("-S") for argument in commit_args))
        self.assertIn("gpgsig -----BEGIN PGP SIGNATURE-----", self._run_git(
            "--git-dir", str(self.remote), "cat-file", "-p", tip
        ).stdout)
        self.assertTrue(any("verify-commit" in args for args in self._git_invocations()))
        self.assertTrue(any("format=%GP" in " ".join(args)
                            for args in self._git_invocations()))
        self.assertIn("compare", self.gh_log.read_text())
        self.assertIn("products/versions.toml?ref=", self.gh_log.read_text())

    def test_publishes_the_pinned_package_snapshot(self):
        self._write_state()

        result = self._run_script()

        self.assertEqual(
            result.returncode,
            0,
            result.stdout + result.stderr + self.gpg_log.read_text(),
        )
        tip = self._remote_tip()
        self.assertEqual(
            self._run_git("--git-dir", str(self.remote), "show",
                          f"{tip}:__init__.py").stdout,
            "# Published package update\n",
        )
        self.assertEqual(
            self._run_git("--git-dir", str(self.remote), "show",
                          f"{tip}:blender_manifest.toml").stdout,
            'id = "perceptual_grade"\nversion = "0.2.0"\n',
        )
        self.assertEqual(
            self._run_git("--git-dir", str(self.remote), "show", "-s",
                          "--format=%B", tip).stdout.strip(),
            "Sync from https://github.com/rei277hz/chromaticity/commit/" + self.upstream_sha,
        )

    def test_rejects_an_already_recorded_upstream_commit(self):
        self._write_state(
            recorded_message=(
                "Sync from https://github.com/rei277hz/chromaticity/commit/"
                + self.upstream_sha
            ),
            compare_status="identical",
        )

        result = self._run_script()

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self._remote_tip(), self.downstream_sha)
        self.assertFalse(any("push" in args for args in self._git_invocations()))

    def test_rejects_diverged_upstream_history(self):
        self._write_state(compare_status="diverged")

        result = self._run_script()

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self._remote_tip(), self.downstream_sha)
        self.assertFalse(any("push" in args for args in self._git_invocations()))

    def test_rejects_invalid_registry_version_before_cloning_or_building(self):
        for version in ("00.2.0", "0.2.0-alpha"):
            with self.subTest(version=version):
                self._write_state(upstream_version=version)

                result = self._run_script()

                self.assertNotEqual(result.returncode, 0)
                self.assertIn("product version registry", result.stderr)
                self.assertFalse(any("clone" in args for args in self._git_invocations()))
                self.assertEqual(self._remote_tip(), self.downstream_sha)

    def test_rejects_a_manual_downstream_tip(self):
        self._write_state(recorded_message="Manual package edit")

        result = self._run_script()

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self._remote_tip(), self.downstream_sha)
        self.assertFalse(any("push" in args for args in self._git_invocations()))

    def test_failed_gpg_signing_does_not_push(self):
        self._write_state()

        result = self._run_script(SIGNING_FAIL="1")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self._remote_tip(), self.downstream_sha)

    def test_rejects_an_upstream_ref_race_before_push(self):
        self._write_state(racing_upstream=RACING_UPSTREAM_COMMIT)

        result = self._run_script()

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self._remote_tip(), self.downstream_sha)
        self.assertFalse(any("push" in args for args in self._git_invocations()))

    def test_rejects_a_downstream_ref_race_before_push(self):
        self._write_state(race_downstream=True)
        # The command fake advances the local bare remote during the final ref read.
        result = self._run_script()

        self.assertNotEqual(result.returncode, 0)
        expected_tip = self._remote_tip()
        self.assertNotEqual(expected_tip, self.downstream_sha)
        self.assertFalse(any("push" in args for args in self._git_invocations()))


if __name__ == "__main__":
    unittest.main()
