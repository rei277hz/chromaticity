"""Fit one fresh Grade without access to validation data."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b25_fit, b26_model as model


def design(entry):
    return model.Design.read(dict(entry["design"], law=entry["variant"]))


def fit(args):
    selection = run.read(args.selection)
    if not selection["next"]:
        return dict(unused=True)
    entry, = selection["next"]
    d = design(entry)
    workers = run.pin(args.lane, 24)
    rows, pilot, info = b25_fit.training(args.chart, args.grade, args.profile, args.mode, args.reference)
    if args.mode == "xyz" and info not in entry["inputs"]:
        raise ValueError("Placement and Grade training must use identical charts")
    if info["photo_count"] != 100 or info["weights_sha256"] != entry["inputs"][0]["weights_sha256"]:
        raise ValueError("Unexpected photographic weights")
    result = b25_fit.refit(d, model, args.mode, rows, workers, pilot["pilot"]["loss"])
    return dict(inputs=info, mode=args.mode, code=d.key, design=d.fields(), budget=b25_fit.BUDGET, fit=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "profile", "reference", "output-dir", "selection"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--lane", type=int, required=True)
    p.add_argument("--mode", choices=("xyz", "aces"), required=True)
    args = p.parse_args()
    run.save(args.output_dir, fit(args))


if __name__ == "__main__":
    main()
