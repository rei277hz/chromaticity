"""Refit the fixed A02_1000 reference with the B08 confirmation budget."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, b02_replay, b02_search, b03_feasibility, b03_model, b03_replay
from . import b03_search, b08_model, xyz
from .a02_highlights import A02_1000, CODE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "selection", "trials", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=key in ("chart", "output-dir"))
    parser.add_argument("--input", nargs=3, action="append")
    args = parser.parse_args()
    args.index = 0
    budget = b08_model.budget(4)
    if not args.selection:
        run.save(args.output_dir, dict(chart=xyz.load_chart(args.chart).digest,
                                       next=[dict(code=CODE, design=A02_1000.fields())]))
    elif args.validation:
        run.pin(0, 1)
        row = b02_replay.replay(args, entry=b03_model.entry, budget=budget, scores=b03_replay._sensitivity_scores,
                                series=b03_replay.curves, diagnostics=b03_replay.sensitivity,
                                profile=b03_replay.profile_check)
        run.save(args.output_dir, row)
    elif args.trials:
        b03_feasibility.screen_trials(args, b03_model, 1, budget=budget)
    else:
        b02_search.refit(args, entry=b03_model.entry, lanes=1, budget=budget, make_jobs=b03_search.starts_for)


if __name__ == "__main__":
    main()
