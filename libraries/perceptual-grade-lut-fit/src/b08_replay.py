"""Replay B08 fits and measure all four regional halves at each grade's actual crossover."""
import argparse
from dataclasses import replace
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b02_replay, b05_replay, b06_replay, b08_audit, b08_model as model
from .b05_replay import curves


def profile_check(design, data):
    levels = tuple(data["effective_levels"])
    # Only the polynomial and curvature references need the displaced knots.
    result = b05_replay.profile_check(replace(design, saturation=levels), data)
    result["effective_levels"] = list(levels)
    return result


def replay(args):
    return b02_replay.replay(args, entry=model.entry, budget=model.budget(args.starts),
                             scores=b08_audit.scores, series=curves,
                             diagnostics=partial(b06_replay.check, model=model), profile=profile_check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "output-dir", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--starts", type=int, choices=(2, 4), required=True)
    args = parser.parse_args()
    run.pin(args.index, args.lanes)
    run.save(args.output_dir, replay(args))


if __name__ == "__main__":
    main()
