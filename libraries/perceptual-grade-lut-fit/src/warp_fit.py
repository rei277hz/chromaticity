"""Matched full-training fits of one Warp model and grade under both weightings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, control_convergence as solver, control_toning_search as search
from . import control_toning_select as trials, optimizer, warp_model as model, xyz


def fit(design, data, mode, workers, starts, limit, *, model=model, kernels=None, keep_starts=False,
        make_jobs=search.tasks):
    jobs = make_jobs([design], mode, starts=starts)
    runs = {key: solver.worker(rows, jobs, mode, "scaled", limit, trace=False, model=model, kernels=kernels)[0]
            for key, rows in data.items()}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = {(k, i): executor.submit(fn, i)
                 for i in sorted(range(starts), key=lambda j: j % (starts // 2)) for k, fn in runs.items()}
    result = {}
    for k, (scene, target, weights) in data.items():
        records = [tasks[k, i].result() for i in range(starts)]
        _, coords = model.render(design.reset, scene, mode=mode, design=design)
        reset = optimizer.replay_loss(np.asarray(coords) - target, weights)
        _, best, loss = trials.training_winner(design, records, data[k], mode, reset, model=model)
        result[k] = {
            "loss": loss, "start": best, "unit": design.origin.tolist() if best is None else records[best]["best_unit"],
            "starts": [{"loss": r["jax_loss"], "iterations": r["iterations"], "start": r["start"],
                        "stop": r["termination"]} for r in records],
        }
        if keep_starts:
            result[k]["reset_loss"] = reset
            for start, record in zip(result[k]["starts"], records, strict=True):
                start["best_unit"] = record["best_unit"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "profile", "output-dir", "selection", "previous"):
        parser.add_argument("--" + name, type=Path, required=name not in ("previous", "selection"))
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    workers = run.pin(args.shard)
    design = (model.Design.read(run.read(args.selection)["next"][args.batch]) if args.selection
              else model.Design(model.CONTROLS[args.batch]))
    source = xyz.load_chart(args.chart)
    data = run.inputs(source, args.grade, args.mode, args.profile)[-1]
    starts, limit = (32, 750) if args.refine else (8, 250)
    outcomes = fit(design, data, args.mode, workers, starts, limit)
    run.save(args.output_dir, dict(grade=args.grade.stem, mode=args.mode, design=design.fields(),
                                   winners=outcomes, chart=source.digest, starts=starts, limit=limit))
    (args.output_dir / "done").write_text("complete\n")


if __name__ == "__main__":
    main()
