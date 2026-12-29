"""Replay B09 grades, preserving the raw loss and each fit's separate training penalty."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b02_replay, b05_replay, b06_replay, b08_replay, b09_audit, b09_model as model


def replay(args):
    row = run.read(args.selection)["next"][args.index]
    if not row["code"].startswith("B09-"):
        raise ValueError("Expected a B09 finalist")
    result = b02_replay.replay(args, entry=model.entry, budget=model.budget(args.starts),
                               scores=b09_audit.scores, series=b05_replay.curves,
                               diagnostics=partial(b06_replay.check, model=model),
                               profile=b08_replay.profile_check)
    if any(fit["penalty_weight"] != row["penalty"] for target in result["targets"].values()
           for fit in target["values"].values()):
        raise ValueError("B09 penalty does not match the selected trial")
    result["penalty"] = row["penalty"]
    return result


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
