#!/usr/bin/env python3
"""Regenerate Rust dependency rules with the pinned Reindeer and Rust toolchain."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib


REINDEER_REVISION = "527d6fda1d052681d89c60025cf324ddfad7825b"
REINDEER_REPOSITORY = "https://github.com/facebookincubator/reindeer"
RUST_VERSION = "1.99.1"
THIRD_PARTY = Path(__file__).resolve().parent
ROOT = THIRD_PARTY.parent.parent


def run(command: list[str | Path], *, env: dict[str, str], capture: bool = False) -> str:
    result = subprocess.run(
        [str(arg) for arg in command],
        cwd=ROOT,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout if capture else ""


def toolchain(args: argparse.Namespace, env: dict[str, str]) -> tuple[Path, Path]:
    if args.cargo or args.rustc:
        if not args.cargo or not args.rustc:
            raise ValueError("--cargo and --rustc must be provided together")
        # Keep rustup proxy filenames: resolving their symlinks changes argv[0].
        cargo, rustc = args.cargo.absolute(), args.rustc.absolute()
    else:
        output = run(
            ["buck2", "build", "--remote-only", "//tools/rust-build:distribution", "--show-full-simple-output"],
            env=env,
            capture=True,
        ).strip().splitlines()
        if len(output) != 1:
            raise ValueError("expected one Rust distribution output from Buck2")
        distribution = Path(output[0])
        cargo, rustc = distribution / "bin/cargo", distribution / "bin/rustc"
    for executable, name in [(cargo, "cargo"), (rustc, "rustc")]:
        version = run([executable, "--version"], env=env, capture=True)
        if not version.startswith(f"{name} {RUST_VERSION} "):
            raise ValueError(f"expected {name} {RUST_VERSION}, got {version.strip()}")
    return cargo, rustc


def reindeer(cargo: Path, env: dict[str, str]) -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    installation = cache / "perceptual-grade/reindeer" / REINDEER_REVISION
    binary = installation / "bin/reindeer"
    receipt = installation / ".crates2.json"

    def pinned() -> bool:
        if not binary.is_file() or not receipt.is_file():
            return False
        installs = json.loads(receipt.read_text())["installs"]
        source = f"git+{REINDEER_REPOSITORY}?rev={REINDEER_REVISION}#{REINDEER_REVISION}"
        return any(
            key.startswith("reindeer ") and f"({source})" in key
            for key in installs
        )

    if not pinned():
        run(
            [cargo, "install", "--locked", "--git", REINDEER_REPOSITORY,
             "--rev", REINDEER_REVISION, "--root", installation, "reindeer"],
            env=env,
        )
    if not pinned():
        raise ValueError("Cargo installation receipt does not match the pinned Reindeer revision")
    return binary


def tool_versions() -> str:
    lock_bytes = (THIRD_PARTY / "Cargo.lock").read_bytes()
    packages = tomllib.loads(lock_bytes.decode())["package"]
    crates = {}
    for name in ["mdbook", "wasm-bindgen-cli"]:
        matches = [package for package in packages if package["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one locked {name} package")
        package = matches[0]
        crates[name] = {"version": package["version"], "sha256": package["checksum"]}
    bindgen = [package["version"] for package in packages if package["name"] == "wasm-bindgen"]
    if bindgen != [crates["wasm-bindgen-cli"]["version"]]:
        raise ValueError("wasm-bindgen and wasm-bindgen-cli must have exactly matching versions")
    return json.dumps(
        {
            "schema": 1,
            "reindeer_revision": REINDEER_REVISION,
            "cargo_lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
            "crates": crates,
        },
        indent=2,
        sort_keys=True,
    ) + "\n"


def notice_packages(lock: dict, root: Path, source_paths: list[Path]) -> dict[str, set[tuple[str, str]]]:
    manifest = tomllib.loads((root / "third_party/rust/Cargo.toml").read_text())
    aliases = set(manifest.get("dependencies", {}))
    for target in manifest.get("target", {}).values():
        aliases.update(target.get("dependencies", {}))
    package_names = {}
    for package in lock["package"]:
        package_names.setdefault(package["name"], []).append(package)

    def dependency_identity(value: str) -> tuple[str, str] | None:
        parts = value.split()
        if not parts:
            return None
        if len(parts) == 1:
            candidates = package_names.get(parts[0], [])
            return (parts[0], candidates[0]["version"]) if len(candidates) == 1 else None
        if not re.fullmatch(r"\d+\.\d+\.\d+.*", parts[1]):
            return None
        return parts[0], parts[1]

    groups = {}
    for source_path in source_paths:
        source = source_path.read_text()
        roots = {
            token
            for token in re.findall(r'"([A-Za-z0-9_-]+)"', source)
            if token in aliases
        }
        roots.update(re.findall(r"//third_party/rust:([A-Za-z0-9_-]+)", source))
        selected = set()
        pending = [package for name in roots for package in package_names.get(name, [])]
        while pending:
            package = pending.pop()
            identity = (package["name"], package["version"])
            if identity in selected or not package.get("source", "").startswith("registry+"):
                continue
            selected.add(identity)
            for dependency in package.get("dependencies", []):
                dependency = dependency_identity(dependency)
                if dependency is None:
                    continue
                pending.extend(
                    candidate
                    for candidate in package_names.get(dependency[0], [])
                    if candidate["version"] == dependency[1]
                )
        if selected:
            groups[source_path.parent.name] = selected
    return groups


def rust_notice_rules(lock: dict, root: Path) -> str:
    source_paths = [
        root / "libraries/modcam16-color-core/BUCK",
        root / "libraries/modcam16-decomposition/BUCK",
        root / "libraries/perceptual-grade-lut-fit/profile/BUCK",
        root / "products/perceptual-grade-lut-editor/BUCK",
    ]
    groups = notice_packages(lock, root, source_paths)
    checksums = {
        (package["name"], package["version"]): package.get("checksum")
        for package in lock["package"]
    }
    packages = set().union(*groups.values())
    lines = ["# Generated from third_party/rust/Cargo.lock by regenerate.py.", ""]
    for name, version in sorted(packages):
        checksum = checksums[(name, version)]
        if checksum is None:
            raise ValueError(f"missing Cargo.lock checksum for Rust notice package {name} {version}")
        archive = f"{name}-{version}.crate"
        lines.extend([
            "http_archive(",
            f'    name = "{archive}",',
            f'    sha256 = "{checksum}",',
            f'    strip_prefix = "{name}-{version}",',
            f'    urls = ["https://static.crates.io/crates/{name}/{version}/download"],',
            '    visibility = ["PUBLIC"],',
            ")",
            "",
        ])
    for group, identities in sorted(groups.items()):
        lines.extend([
            "filegroup(",
            f'    name = "{group}",',
            "    srcs = [",
        ])
        lines.extend(f'        ":{name}-{version}.crate",' for name, version in sorted(identities))
        lines.extend([
            "    ],",
            '    visibility = ["PUBLIC"],',
            ")",
            "",
        ])
    return "\n".join(lines)


def write_atomic(path: Path, contents: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(contents)
    temporary.chmod(0o644)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="fail if checked-in generated files differ")
    modes.add_argument("--update", action="store_true", help="allow Cargo.lock to resolve changed manifest requirements")
    modes.add_argument("--notices-only", action="store_true", help="regenerate Rust notice archive rules from Cargo.lock")
    parser.add_argument("--cargo", type=Path, help="explicit pinned Cargo, paired with --rustc (bootstrap only)")
    parser.add_argument("--rustc", type=Path, help="explicit pinned rustc, paired with --cargo (bootstrap only)")
    args = parser.parse_args()

    if args.notices_only:
        root = Path.cwd()
        while not (root / "third_party/rust/Cargo.lock").is_file() and root.parent != root:
            root = root.parent
        if not (root / "third_party/rust/Cargo.lock").is_file():
            raise ValueError("run this command from a chromaticity working copy")
        lock = tomllib.loads((root / "third_party/rust/Cargo.lock").read_text())
        write_atomic(root / "third_party/rust-notices/BUCK", rust_notice_rules(lock, root))
        print("Generated Rust notice archive rules from Cargo.lock.")
        return 0

    if any((THIRD_PARTY / path).exists() for path in ["vendor", ".cargo/config", ".cargo/config.toml"]):
        raise ValueError("remove local Reindeer vendor state before generating nonvendored rules")
    env = dict(os.environ)
    cargo, rustc = toolchain(args, env)
    env["RUSTC"] = str(rustc)
    binary = reindeer(cargo, env)
    # Reindeer uses this location when looking up checksum-verified archive
    # sizes. Make Cargo metadata use it too, including on a fresh checkout.
    # Keep the generator bootstrap above on the user's normal Cargo cache.
    env["CARGO_HOME"] = str(THIRD_PARTY / ".cargo")

    if args.update:
        # Artifact dependencies are enabled only during dependency maintenance.
        update_env = dict(env, RUSTC_BOOTSTRAP="1")
        run(
            [cargo, "-Zbindeps", "metadata", "--manifest-path", THIRD_PARTY / "Cargo.toml",
             "--format-version", "1", "--all-features"],
            env=update_env,
            capture=True,
        )
    generated = run(
        [binary, "--third-party-dir", THIRD_PARTY, "--cargo-path", cargo,
         "--rustc-path", rustc, "--cargo-options=--locked", "buckify", "--stdout"],
        env=env,
        capture=True,
    )
    generated += '''

python_library(
    name = "regeneration",
    srcs = ["regenerate.py"],
    base_module = "rust_dependency_maintenance",
    visibility = ["PUBLIC"],
)
'''
    outputs = {
        THIRD_PARTY / "BUCK": generated,
        THIRD_PARTY / "tools/versions.json": tool_versions(),
        ROOT / "third_party/rust-notices/BUCK": rust_notice_rules(
            tomllib.loads((THIRD_PARTY / "Cargo.lock").read_text())
        ),
    }
    changed = [path for path, content in outputs.items() if not path.is_file() or path.read_text() != content]
    if args.check:
        if changed:
            print("Generated Rust dependency files are stale:", file=sys.stderr)
            for path in changed:
                print(f"  {path.relative_to(ROOT)}", file=sys.stderr)
            return 1
        print("Rust dependency rules and tool metadata match the pinned generator.")
        return 0
    for path in changed:
        write_atomic(path, outputs[path])
    print(f"Generated Rust dependency rules and tool metadata ({len(changed)} files updated).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
