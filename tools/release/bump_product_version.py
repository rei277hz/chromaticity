"""Bump one product's development version after its GitHub release is published."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib


VERSIONS_PATH = Path(__file__).resolve().parents[2] / "products" / "versions.toml"
VERSION_PATTERN = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
TAG_PATTERN = re.compile(
    r"v(?P<version>(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)
PRODUCT_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


def _product_metadata(contents, product):
    try:
        registry = tomllib.loads(contents)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"Invalid product version registry: {error}") from error

    product_info = registry.get(product)
    if not isinstance(product_info, dict):
        raise ValueError(f"Product {product!r} is not listed in the version registry")
    version = product_info.get("version")
    if not isinstance(version, str) or VERSION_PATTERN.fullmatch(version) is None:
        raise ValueError(f"Product {product!r} has an invalid plain semantic version")
    repository = product_info.get("release_repository")
    if (not isinstance(repository, str)
            or re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) is None):
        raise ValueError(f"Product {product!r} has an invalid release_repository")
    return version, repository


def _tag_version(tag):
    match = TAG_PATTERN.fullmatch(tag)
    if match is None:
        raise ValueError("Release tag must be vMAJOR.MINOR.PATCH with an optional prerelease or build suffix")
    return match.group("version")


def _published_release(tag, repository, run):
    result = run(
        ["gh", "api", f"repos/{repository}/releases/tags/{tag}"],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        release = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("GitHub returned invalid release metadata") from error
    if not isinstance(release, dict):
        raise ValueError("GitHub returned invalid release metadata")
    if release.get("tag_name") != tag:
        raise ValueError(f"GitHub returned a different release tag for {tag!r}")
    if release.get("draft") is True or not release.get("published_at"):
        raise ValueError(f"GitHub Release {tag!r} is not published")


def _replace_product_version(contents, product, version):
    lines = contents.splitlines(keepends=True)
    section = None
    section_indexes = []
    version_indexes = []
    for index, line in enumerate(lines):
        section_match = re.fullmatch(r"\[([A-Za-z0-9_-]+)\]\s*\n?", line)
        if section_match:
            section = section_match.group(1)
            if section == product:
                section_indexes.append(index)
            continue
        if section == product and re.fullmatch(
            r'[ \t]*version[ \t]*=[ \t]*"[^"\r\n]+"[ \t]*(?:\#[^\r\n]*)?(?:\r?\n)?', line
        ):
            version_indexes.append(index)

    if len(section_indexes) != 1 or len(version_indexes) != 1:
        raise ValueError(f"Product {product!r} must have exactly one version entry")

    index = version_indexes[0]
    match = re.fullmatch(
        r'(?P<prefix>[ \t]*version[ \t]*=[ \t]*")[^"\r\n]+'
        r'(?P<suffix>"[ \t]*(?:\#[^\r\n]*)?(?:\r?\n)?)',
        lines[index],
    )
    lines[index] = match.group("prefix") + version + match.group("suffix")
    return "".join(lines)


def bump_product_version(product, tag, *, versions_path=VERSIONS_PATH, run=subprocess.run):
    if PRODUCT_PATTERN.fullmatch(product) is None:
        raise ValueError("Product key must contain only letters, digits, underscores, or hyphens")
    current_version = _tag_version(tag)
    versions_path = Path(versions_path)
    contents = versions_path.read_text(encoding="utf-8")
    registered_version, repository = _product_metadata(contents, product)
    if current_version != registered_version:
        raise ValueError(
            f"Release tag {tag!r} does not match {product!r} version {registered_version!r}"
        )

    _published_release(tag, repository, run)
    major, minor, patch = (int(part) for part in registered_version.split("."))
    next_version = f"{major}.{minor}.{patch + 1}"
    updated = _replace_product_version(contents, product, next_version)

    file_mode = versions_path.stat().st_mode
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=versions_path.parent,
            prefix=versions_path.name + ".", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(updated)
            temporary.flush()
            os.fsync(temporary.fileno())
        temporary_path.chmod(file_mode & 0o7777)
        os.replace(temporary_path, versions_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return registered_version, next_version


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", help="product key in products/versions.toml")
    parser.add_argument("release_tag", help="exact published GitHub Release tag")
    args = parser.parse_args(argv)
    try:
        current, updated = bump_product_version(args.product, args.release_tag)
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() if error.stderr else str(error)
        parser.exit(1, f"Product version bump failed: {detail}\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Product version bump failed: {error}\n")
    print(f"Updated {args.product} from {current} to {updated} in {VERSIONS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
