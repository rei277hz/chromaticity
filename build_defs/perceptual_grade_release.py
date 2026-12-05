"""Apply the source commit timestamp to the release ZIP members."""

import argparse
from copy import copy
from datetime import datetime, timezone
from pathlib import Path
import re
import tomllib
from zipfile import ZipFile


def redate_archive(source_path, output_path, member_date):
    with ZipFile(source_path) as source, ZipFile(output_path, "w") as output:
        output.comment = source.comment
        for original in source.infolist():
            member = copy(original)
            member.date_time = member_date
            # Use only DOS dates. ZipFile adds structural extras if needed.
            member.extra = b""
            output.writestr(member, source.read(original))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-epoch", required=True, type=int)
    parser.add_argument("--versions-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--archive", action="append", nargs=2, metavar=("SOURCE", "NAME"), required=True,
    )
    args = parser.parse_args()

    versions = tomllib.loads(args.versions_file.read_text(encoding="utf-8"))
    product = versions.get("perceptual_grade")
    version = product.get("version") if isinstance(product, dict) else None
    if not isinstance(version, str) or re.fullmatch(
        r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)",
        version,
    ) is None:
        parser.error("products/versions.toml must define a plain Perceptual Grade semantic version")
    tag = f"v{version}-alpha"

    first_epoch = datetime(1980, 1, 1, tzinfo=timezone.utc).timestamp()
    end_epoch = datetime(2108, 1, 1, tzinfo=timezone.utc).timestamp()
    if not first_epoch <= args.source_epoch < end_epoch:
        parser.error("Source epoch must fall within ZIP's DOS date range (1980-2107 UTC)")

    # ZIP DOS dates represent UTC wall-time here, at two-second precision.
    epoch = args.source_epoch - args.source_epoch % 2
    member_date = datetime.fromtimestamp(epoch, timezone.utc).timetuple()[:6]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source_path, product_name in args.archive:
        name = f"{product_name}-{tag}.zip"
        redate_archive(source_path, args.output_dir / name, member_date)


if __name__ == "__main__":
    main()
