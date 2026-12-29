"""Place independent continuous landmarks using B09-024 training winners only."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_place, b09_layout, b09_model, b10_model, control_toning, f9_place, f9_search


def penalty(d, values, target):
    # Leave room to move every free bend and the shadow destination. Evaluate
    # the final curvature independently from the roots, outside the optimizer.
    levels = values[:, 14:19]
    travel = np.log2(control_toning.nits(values[:, 0]) / d.source_floor)
    return (4. * b09_layout.costs(d, values, target=target)
            + .018 * np.maximum(0., 3.5 - travel)**2
            + .015 * np.maximum(0., 1. - levels[:, 0] / .045)**2
            + .035 * np.sum(np.maximum(0., 1. - np.diff(levels) / .14)**2, axis=1))


def regularizer(d, target, v):
    ids = [0, 14, 15, 16, 17, 18]
    step = np.eye(len(v))[ids] * 1.e-6
    costs = penalty(d, np.vstack([v, v + step, v - step]), target)
    gradient = np.zeros_like(v)
    gradient[ids] = (costs[1:7] - costs[7:]) / 2.e-6
    return float(costs[0]), gradient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "calibration", "parent", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.index, 2)
    target = 15. if args.index < 2 else 13.
    rows = b01_place.training(args)
    chart = run.read(args.calibration)["chart"]
    parents = [run.read(args.parent / (Path(path).stem + ".json")) for path, _, _ in args.input]
    src = b09_model.Design.read(parents[0]["design"])
    d = b10_model.candidate(src, args.index, (1.5, 1.6)[args.index % 2])
    units, labels = [], []
    for row, (path, mode, _) in zip(parents, args.input, strict=True):
        if (row["chart"] != chart or row["code"] != src.key or row["design"] != src.fields()
                or row["grade"] != Path(path).stem or row["mode"] != mode):
            raise ValueError("Inconsistent B09-024 training reference")
        for w in run.OBJECTIVES:
            z = row["winners"][w]["unit"]
            moved = d.warm(z, mode, src)
            before = b09_model.decode(np.asarray(z), src.mask(mode), src)
            after = b10_model.decode(moved, d.mask(mode), d)
            if not np.allclose(before, after, atol=1.e-10, rtol=1.e-11):
                raise ValueError(f"Transport changed {row['grade']} / {w}")
            units.append(moved)
            labels.append([row["grade"], w])
    placed, info = f9_place.joint(f9_search.start_rows(rows, units), d, 40, workers=workers, program=d,
                                  expanded=True, layout_module=b09_layout, regularizer=partial(regularizer, d, target),
                                  loss_fn=partial(f9_place._loss, backend=b10_model),
                                  curvature_fn=partial(f9_place._curvature, backend=b10_model))
    info.pop("scales")
    run.save(args.output_dir, dict(design=placed.fields(), chart=chart, labels=labels,
                                   initial=[u.tolist() for u in units],
                                   peaks=b09_layout.peaks(placed).tolist(), **info))


if __name__ == "__main__":
    main()
