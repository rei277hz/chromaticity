"""Fit each rounded B11 layout from the same four cold draws as B10-008."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import b03_feasibility, b09_model, b10_fit, b10_replay, b11_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "calibration", "output-dir",
                "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=key in ("chart", "selection", "output-dir"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    for key in ("index", "lanes"):
        parser.add_argument("--" + key, type=int, required=True)
    args = parser.parse_args()
    args.starts, args.moderate = 4, True
    budget = b09_model.budget(args.starts)
    if args.validation:
        b10_replay.replay(args, b11_model)
    elif args.trials:
        b03_feasibility.screen_trials(args, b11_model, args.lanes, budget=budget)
    else:
        b10_fit.refit(args, budget, study=b11_model)


if __name__ == "__main__":
    main()
