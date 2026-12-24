"""Score one independently fitted candidate, including fixed-setting validation for finalists."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, f9_replay, xyz


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "trials", "selection", "output-dir", "validation", "validation-grades", "validation-profile"):
        p.add_argument("--" + name, type=Path, required=not name.startswith("validation"))
    p.add_argument("--phase", required=True, choices=("short", "final"))
    p.add_argument("--input", nargs=3, action="append", required=True)
    p.add_argument("--index", required=True, type=int)
    args = p.parse_args()
    run.pin(args.index, 16)
    choices = run.read(args.selection)["next"]
    result = None
    if args.index < len(choices):
        entry = choices[args.index]
        final = args.phase == "final"
        targets, costs = f9_replay.replay(args, [entry], [args.trials], args.phase, validate=final)
        result = dict(entry=entry, targets=targets, costs=costs[entry["code"]], phase=args.phase,
                      chart=xyz.load_chart(args.chart).digest,
                      validation=xyz.load_chart(args.validation).digest if final else None)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
