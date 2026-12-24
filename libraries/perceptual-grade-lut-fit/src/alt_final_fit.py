"""Refit the original photo-selected finalists with equal mass per eligible training pixel."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_batch, alt_dataset, alt_model as model, alt_order_run, alt_select, chart_fit, chart_weights
from . import control_toning_search as search, control_toning_select as trials, optimizer, xyz


def training(source, graded, mode):
    keep = alt_dataset.rec709_mask(graded) if mode == "aces" else np.ones(len(graded), bool)
    return chart_fit.training_inputs(source, graded, chart_weights._normalize(keep, source), mode)


def fit(args):
    designs = alt_select.designs("refine", alt_order_run.read(args.selection))
    if args.batch >= len(designs) or not alt_select.applies(designs[args.batch], args.mode):
        return None
    design = designs[args.batch]
    workers = alt_order_run.pin(args.shard)
    source = xyz.load_chart(args.chart)
    if source.size != 256:
        raise ValueError("Finalist training requires the 256 chart")
    data = training(source, xyz.read_image(args.grade, source.size), args.mode)
    jobs = search.tasks([design], args.mode, starts=model.REFINE_STARTS)
    (records,), _ = alt_batch.solve([data], jobs, args.mode, model.REFINE, workers)
    scene, target, weights = data
    _, coords = model.render(design.reset, scene, mode=args.mode, design=design)
    reset = optimizer.replay_loss(np.asarray(coords) - target, weights)
    theta, start, loss = trials.training_winner(design, records, data, args.mode, reset, model=model)
    return {
        "grade": args.grade.stem, "mode": args.mode, "chart": source.digest,
        "target": sha256(args.grade.read_bytes()).hexdigest(), "design": design.fields(),
        "start": start, "loss": loss, "theta": theta.tolist(),
        "starts": [{"start": r["start"], "loss": r["jax_loss"], "iterations": r["iterations"],
                    "termination": r["termination"]} for r in records],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "selection", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--shard", type=int, choices=range(32), required=True)
    args = parser.parse_args()
    if args.batch < 0:
        parser.error("--batch must be nonnegative")
    alt_order_run.save(args.output_dir, fit(args))
    (args.output_dir / "done").write_text("complete\n")


if __name__ == "__main__":
    main()
