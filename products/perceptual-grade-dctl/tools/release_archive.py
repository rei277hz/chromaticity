"""Archive the standard DCTLs and their licenses for distribution."""

import argparse
from pathlib import Path
import stat
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--file", action="append", nargs=2, metavar=("MEMBER", "SOURCE"), required=True,
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output_dir / "perceptual_grade_dctl.zip", "w") as archive:
        for name, source in sorted(args.file):
            member = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(member, Path(source).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    main()
