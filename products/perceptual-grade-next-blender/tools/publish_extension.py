"""Build and install an upstream Perceptual Grade Blender extension ZIP."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tomllib
from urllib.parse import urlsplit
import zipfile

from product_install.install_workspace import install_archive


UPSTREAM_URL = "https://github.com/rei277hz/chromaticity.git"
UPSTREAM_BRANCH = "main"
DOWNSTREAM_REPOSITORY = "rei277hz/perceptual-grade"
PRODUCT = "products/perceptual-grade-next-blender"
BUILD_TARGET = f"//{PRODUCT}:extension[zip]"


def _source_version(path, expected_version):
    with path.open("rb") as source:
        manifest = tomllib.load(source)
    if manifest.get("id") != "perceptual_grade":
        raise ValueError(f"Unexpected Blender extension in {path}")
    version = manifest.get("version")
    if not isinstance(version, str) or not version:
        raise ValueError(f"Missing Blender extension version in {path}")
    if expected_version is not None and version != expected_version:
        raise ValueError(
            f"Upstream manifest version is {version!r}, expected {expected_version!r}"
        )
    return version


def _is_downstream(remote):
    if remote.startswith("git@github.com:"):
        repository = remote.split(":", 1)[1]
    else:
        parsed = urlsplit(remote)
        if (parsed.scheme not in {"https", "ssh"} or parsed.hostname != "github.com"
                or parsed.query or parsed.fragment):
            return False
        repository = parsed.path.removeprefix("/")
    return repository.casefold().removesuffix(".git") == DOWNSTREAM_REPOSITORY


def _git_output(directory, *arguments):
    return subprocess.run(
        ["git", "-C", str(directory), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.rstrip("\n")


def _destination(path):
    destination = Path(path).expanduser().absolute()
    if any(parent.is_symlink() for parent in (destination, *destination.parents)):
        raise ValueError("Destination must not pass through a symlink")
    if not destination.is_dir():
        raise ValueError("Destination must be an existing Git worktree directory")
    destination = destination.resolve()
    top_level = _git_output(destination, "rev-parse", "--show-toplevel")
    if Path(top_level).resolve() != destination:
        raise ValueError("Destination must be the root of its Git worktree")
    remote = _git_output(destination, "config", "--local", "--get", "remote.origin.url")
    if not _is_downstream(remote):
        raise ValueError(f"Destination origin must be {DOWNSTREAM_REPOSITORY}")
    return destination


def publish_latest(version, destination, *, source_commit=None):
    if source_commit is None and version is None:
        raise ValueError("--version is required when --source-commit is not provided")
    if source_commit is not None:
        if (not isinstance(source_commit, str)
                or re.fullmatch(r"[0-9a-fA-F]{40}", source_commit) is None):
            raise ValueError("Source commit must be a full 40-character Git SHA")
        source_commit = source_commit.lower()

    destination = _destination(destination)
    buck2 = shutil.which("buck2")
    if buck2 is None:
        raise RuntimeError("buck2 must be available on PATH")

    with tempfile.TemporaryDirectory(prefix="perceptual-grade-publish-") as temporary:
        temporary = Path(temporary)
        checkout = temporary / "chromaticity"
        archive = temporary / "perceptual_grade.zip"
        subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
        subprocess.run(
            [
                "git", "fetch", "--quiet", "--no-tags", "--depth", "1", UPSTREAM_URL,
                source_commit or f"refs/heads/{UPSTREAM_BRANCH}",
            ],
            check=True,
            cwd=checkout,
        )
        subprocess.run(
            ["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"],
            check=True,
            cwd=checkout,
        )
        commit = _git_output(checkout, "rev-parse", "HEAD")
        if source_commit is not None and commit != source_commit:
            raise ValueError(
                f"Checked out source commit is {commit}, expected {source_commit}"
            )
        version = _source_version(checkout / PRODUCT / "blender_manifest.toml", version)
        print(f"Building Perceptual Grade {version} from upstream commit {commit}", flush=True)
        # The temporary root has its own Buck daemon. Use the standard isolation
        # directory so action paths can match the remote cache.
        buck = [buck2, "--isolation-dir", "v2"]
        try:
            subprocess.run(
                [*buck, "build", "--remote-only", BUILD_TARGET, "--out", str(archive)],
                check=True,
                cwd=checkout,
            )
        finally:
            subprocess.run([*buck, "kill"], cwd=checkout, capture_output=True)
        with archive.open("rb") as bundle:
            digest = hashlib.file_digest(bundle, "sha256").hexdigest()
        file_count = install_archive(archive, _destination(destination), expected_version=version)

    print(f"Published Perceptual Grade {version}")
    print(f"Source commit: {commit}")
    print(f"ZIP SHA-256: {digest}")
    print(f"Files installed: {file_count}")
    print(f"Destination: {destination}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="Expected extension version (required without --source-commit)")
    parser.add_argument(
        "--source-commit",
        help="Build from this full upstream Git SHA and use its manifest version by default",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path.home() / "workspace" / "perceptual-grade",
        help="Downstream Git worktree to replace (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    try:
        publish_latest(args.version, args.destination, source_commit=args.source_commit)
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() if error.stderr else str(error)
        parser.exit(1, f"Extension publication failed: {detail}\n")
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Extension publication failed: {error}\n")


if __name__ == "__main__":
    main()
