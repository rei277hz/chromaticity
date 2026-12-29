"""Check B10 selected fits on both charts and audit travel in every panel."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b02_replay, b05_replay, b06_replay, b08_replay, b09_audit, b09_model, b10_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "output-dir", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--moderate", action="store_true")
    for key in ("index", "lanes", "starts"):
        parser.add_argument("--" + key, type=int, required=True)
    replay(parser.parse_args(), b10_model)


def replay(args, study):
    run.pin(args.index, args.lanes)
    entry = run.read(args.selection)["next"][args.index]
    row = b02_replay.replay(args, entry=study.entry, budget=b09_model.budget(args.starts),
                            scores=b09_audit.scores, series=b05_replay.curves,
                            diagnostics=partial(b06_replay.check, model=study), profile=b08_replay.profile_check)
    row.update(label=entry["label"], penalty=entry["penalty"], moderate=args.moderate)
    run.save(args.output_dir, row)


if __name__ == "__main__":
    main()
