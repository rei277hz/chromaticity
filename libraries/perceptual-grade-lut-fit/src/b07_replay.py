"""Replay B07 frozen fits on both charts and measure the two-start control budgets."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b02_replay, b05_replay, b06_replay, b07_audit, b07_model as model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "output-dir", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    args = parser.parse_args()
    run.pin(args.index, args.lanes)
    row = b02_replay.replay(args, entry=model.entry, budget=model.BUDGET,
                            scores=b07_audit.scores, series=b05_replay.curves,
                            diagnostics=partial(b06_replay.check, model=model), profile=b05_replay.profile_check)
    run.save(args.output_dir, row)


if __name__ == "__main__":
    main()
