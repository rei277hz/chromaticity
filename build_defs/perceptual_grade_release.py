"""Reproduce the two reviewed Perceptual Grade release attachments."""

import argparse
from copy import copy
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tomllib
from zipfile import ZipFile


TEMPLATE = "kernel/node_templates.blend"
INDEX = "kernel/node_templates.json"


def check_hash(name, data, expected):
    actual = sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name} SHA-256 mismatch: expected {expected}, got {actual}")


def template_members(archive, template, record):
    """Allow only the Blender serialization and the corresponding digest to vary."""
    check_hash(TEMPLATE, template, record["template_sha256"])
    index = archive.read(INDEX)
    generated = sha256(archive.read(TEMPLATE)).hexdigest()
    if json.loads(index)["blend_sha256"] != generated or index.count(generated.encode()) != 1:
        raise ValueError("Generated node library and index disagree")

    # Preserve the index byte for byte outside the digest. A change to any
    # graph descriptor, shader hash, or schema requires a new downstream sync.
    pinned = index.replace(generated.encode(), record["template_sha256"].encode(), 1)
    check_hash(INDEX, pinned, record["index_sha256"])
    return {TEMPLATE: template, INDEX: pinned}


def release_zip(archive, date, replacements):
    output = BytesIO()
    with ZipFile(output, "w") as result:
        result.comment = archive.comment
        for original in archive.infolist():
            member = copy(original)
            member.date_time = date
            member.extra = b""
            data = replacements.get(member.filename)
            if data is None:
                data = archive.read(original)
            result.writestr(member, data)
    return output.getvalue()


def attachments(record, product, blender, dctl, template):
    version = product["version"]
    if not isinstance(version, str) or not re.fullmatch(
        r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version
    ):
        raise ValueError("Expected a plain semantic version in products/versions.toml")
    tag = record["tag"]
    if not re.fullmatch(rf"v{re.escape(version)}(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?", tag):
        raise ValueError(f"Release tag {tag!r} does not match product version {version}")
    if record["repository"] != product["release_repository"]:
        raise ValueError("Release repository differs from products/versions.toml")
    for field in ("source_commit", "downstream_commit"):
        if not re.fullmatch("[0-9a-f]{40}", record[field]):
            raise ValueError(f"Expected a full commit ID for {field}")

    epoch = record["source_epoch"]
    first_epoch = datetime(1980, 1, 1, tzinfo=timezone.utc).timestamp()
    end_epoch = datetime(2108, 1, 1, tzinfo=timezone.utc).timestamp()
    if type(epoch) is not int or not first_epoch <= epoch < end_epoch:
        raise ValueError("Source epoch must fall within ZIP's DOS date range (1980-2107 UTC)")
    # ZIP DOS timestamps record UTC wall time at two-second precision.
    date = datetime.fromtimestamp(epoch - epoch % 2, timezone.utc).timetuple()[:6]
    with ZipFile(blender) as extension, ZipFile(dctl) as scripts:
        replacements = template_members(extension, template, record)
        return (
            (f"perceptual_grade-{tag}.zip", release_zip(extension, date, replacements), record["blender_sha256"]),
            (f"perceptual_grade_dctl-{tag}.zip", release_zip(scripts, date, {}), record["dctl_sha256"]),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("record", "versions-file", "blender", "dctl", "template"):
        parser.add_argument("--" + flag, required=True, type=Path)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--output-dir", type=Path)
    outputs.add_argument("--candidate-checksums", type=Path)
    args = parser.parse_args(argv)

    record = json.loads(args.record.read_bytes())
    product = tomllib.loads(args.versions_file.read_text(encoding="utf-8"))["perceptual_grade"]
    archives = attachments(record, product, args.blender, args.dctl, args.template.read_bytes())
    if args.candidate_checksums:
        checksums = "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data, _ in archives)
        args.candidate_checksums.write_text(checksums, encoding="ascii")
        return

    # Check both before exporting either attachment.
    for name, data, expected in archives:
        check_hash(name, data, expected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data, _ in archives:
        (args.output_dir / name).write_bytes(data)


if __name__ == "__main__":
    main()
