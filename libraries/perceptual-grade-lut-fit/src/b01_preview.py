"""Display B01 training placement and per-grade ratios without reading either validation split."""
import argparse
from pathlib import Path

from . import alt_order_run as run, b01_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--grades", nargs=9, required=True)
    args = parser.parse_args()
    preview = b01_report.placement_markdown(run.read(args.selection), args.grades)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "placement.md").write_text(preview, encoding="utf-8")


if __name__ == "__main__":
    main()
