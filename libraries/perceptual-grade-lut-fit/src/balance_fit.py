"""Fit a single order or a selected reduction on one grade, with matched starts."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, balance_model as model, warp_fit, xyz


def selected(batch, selection):
    return model.ORDERS[batch] if selection is None else model.Design.read(selection["next"][batch])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "profile", "output-dir", "selection", "previous"):
        parser.add_argument("--" + name, type=Path, required=name not in ("previous", "selection"))
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--lanes", type=int, default=32)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    workers = run.pin(args.shard, args.lanes)
    design = selected(args.batch, run.read(args.selection) if args.selection else None)
    source = xyz.load_chart(args.chart)
    data = run.inputs(source, args.grade, args.mode, args.profile)[-1]
    starts, limit = (32, 750) if args.refine else (8, 250)
    outcomes = warp_fit.fit(design, data, args.mode, workers, starts, limit, model=model)
    run.save(args.output_dir, dict(grade=args.grade.stem, mode=args.mode, design=design.fields(),
                                   winners=outcomes, chart=source.digest, starts=starts, limit=limit))
    (args.output_dir / "done").write_text("complete\n")


if __name__ == "__main__":
    main()
