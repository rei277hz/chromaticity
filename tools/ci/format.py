#!/usr/bin/env python3
"""Check or fix Perceptual Grade formatting and lint its Python proofs and Starlark."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = Path("products/perceptual-grade-blender")
PROOFS = PRODUCT / "proofs"
VERSION_REGISTRY = Path("products/versions.toml")
TAPLO_CONFIG = Path(__file__).resolve().with_name("taplo.toml")
EXCLUDED_DIRECTORIES = {
    ".git", ".cargo", ".state", ".venv", "__pycache__", "buck-out",
    "dist", "node_modules", "prelude", "target", "vendor",
}


def inventory():
    files = repository_files()
    groups = {"build": [], "starlark": [], "toml": [], "proofs": []}
    for name in sorted(files):
        path = Path(name)
        if ((not path.is_relative_to(PRODUCT) and path != VERSION_REGISTRY)
                or EXCLUDED_DIRECTORIES.intersection(path.parts)
                or not (ROOT / path).is_file() or (ROOT / path).is_symlink()):
            continue
        if path.name == "BUCK":
            groups["build"].append(name)
        elif path.suffix in {".bzl", ".bxl"} or path.name in {"PACKAGE", "BUCK_TREE"}:
            groups["starlark"].append(name)
        elif path.suffix == ".toml" or path.name.endswith(".toml.in"):
            groups["toml"].append(name)
        elif path.is_relative_to(PROOFS) and path.name.endswith("_proof.py"):
            groups["proofs"].append(name)
    if not any(groups.values()):
        raise ValueError(f"No formatting files found in {PRODUCT}; refusing an empty formatting check")
    return groups


def repository_files():
    if shutil.which("git"):
        git_root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=ROOT,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        if git_root.returncode == 0:
            result = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=ROOT,
                check=True,
                stdout=subprocess.PIPE,
            )
            return set(result.stdout.decode().split("\0")) - {""}

    sapling = os.environ.get("CHROMATICITY_SAPLING_BIN") or shutil.which("sl")
    if sapling:
        sapling_root = subprocess.run(
            [sapling, "root"],
            cwd=ROOT,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        if sapling_root.returncode == 0:
            tracked = subprocess.run(
                [sapling, "files", "--print0"],
                cwd=ROOT,
                check=True,
                stdout=subprocess.PIPE,
            )
            unknown = subprocess.run(
                [sapling, "status", "--unknown", "--no-status", "--print0"],
                cwd=ROOT,
                check=True,
                stdout=subprocess.PIPE,
            )
            names = tracked.stdout + unknown.stdout
            return set(names.decode().split("\0")) - {""}

    raise ValueError(f"{ROOT} is neither a Git nor a Sapling working copy")


def tool(name):
    executable = shutil.which(name)
    if executable is None:
        raise ValueError(f"Missing {name}; run this command through Buck2 with the CI tools on PATH")
    return executable


def run(command):
    # Taplo's default INFO tracing dumps every filename. Keep diagnostics concise.
    env = dict(os.environ)
    env.setdefault("RUST_LOG", "warn")
    return subprocess.run(command, cwd=ROOT, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fix", action="store_true", help="apply formatting before linting")
    parser.add_argument("--buildifier", required=True, help=argparse.SUPPRESS)
    parser.add_argument("--taplo", required=True, help=argparse.SUPPRESS)
    parser.add_argument("--ruff", required=True, help=argparse.SUPPRESS)
    args = parser.parse_args()
    groups = inventory()
    mode = "fix" if args.fix else "check"
    results = []
    for kind, file_type in [("build", "build"), ("starlark", "bzl")]:
        if groups[kind]:
            results.append(run([
                args.buildifier, f"-mode={mode}", "-lint=off", f"-type={file_type}", *groups[kind],
            ]))
    if groups["toml"]:
        results.append(run([args.taplo, "fmt", "--config", str(TAPLO_CONFIG),
                            *([] if args.fix else ["--check"]), *groups["toml"]]))
    if groups["proofs"]:
        # Explicit paths and isolated settings keep user configuration and
        # unrelated Python sources out of both checks.
        options = ["--isolated", "--no-cache", "--line-length", "100"]
        results.append(run([args.ruff, "format", *options,
                            *([] if args.fix else ["--check"]), *groups["proofs"]]))
        # Proofs distinguish an optional False effect from an absent effect.
        # Replacing "value == False" with "not value" loses that distinction.
        results.append(run([args.ruff, "check", *options, "--ignore", "E712", *groups["proofs"]]))
    lint_paths = [name for name in groups["starlark"] if Path(name).suffix in {".bzl", ".bxl"}]
    if lint_paths:
        results.append(run([tool("buck2"), "starlark", "lint", *lint_paths]))
    print(
        f"Formatting {'fix' if args.fix else 'check'} for {PRODUCT} and product metadata: "
        f"{len(groups['build'])} Buck files, {len(groups['starlark'])} Starlark/package files, "
        f"{len(groups['toml'])} TOML files, {len(groups['proofs'])} Python proofs. "
        f"Starlark lint: {len(lint_paths)} files."
    )
    return 1 if any(results) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
