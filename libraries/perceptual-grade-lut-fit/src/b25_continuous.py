"""Check every continuous start before making a layout available to rounding."""
import argparse
from pathlib import Path

from . import alt_order_run as run, b25_layout as layout, b25_model as model, b25_place


def collect(paths):
    result = b25_place.collect(paths)
    hits = {}
    for trial in result["seeds"]:
        names = layout.boundaries(model.Design.read(trial["design"]))
        if names:
            hits[trial["seed"]] = names
    if hits:
        raise ValueError(f"Expand the search domain and repeat all placement starts before rounding: {hits}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run.save(args.output_dir, collect(args.trial))


if __name__ == "__main__":
    main()
