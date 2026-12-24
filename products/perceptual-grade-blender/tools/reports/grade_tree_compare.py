"""Render collected Grade measurements and compare them with a reference run."""

import argparse
import json
from pathlib import Path

from .grade_tree_benchmark_report import write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.measurements.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    write_report(args.output_dir, raw, baseline)


if __name__ == "__main__":
    main()
