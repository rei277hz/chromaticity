"""B25. Learn fourteen independent landmarks with the B22 photographic objective."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_order_run as run, b09_layout, b13_fit, b22_fit, b25_fit
from . import b25_layout as layout, b25_model as model, f9_place


STEPS = 100


def training(args):
    rows, inputs = [], []
    for path, mode, pilot in args.input:
        data, record, info = b25_fit.training(args.chart, Path(path), args.profile, mode, Path(pilot))
        rows.append((mode, np.asarray(record["fit"]["unit"]), data, record["pilot"]["loss"]))
        inputs.append(info)
    if len({x["grade"] for x in inputs}) != 9 or sorted(r[0] for r in rows) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected seven ACES and two open XYZ grades")
    return rows, inputs


@jax.jit
def _pullback(z, gradient):
    return jax.vjp(f9_place._destinations, z)[1](gradient)[0]


def penalty(d):
    """Pull the Grade-only travel cost through the ordered Warp coordinates."""
    cost = b13_fit.grade_reserve(d, "xyz", b22_fit.TRAVEL_WEIGHT)
    restore = jax.jit(f9_place._destinations)

    def evaluate(z):
        value, gradient = cost.penalty(np.asarray(restore(z)))
        return value, np.asarray(_pullback(z, gradient))

    return evaluate


def optimize(d, rows, workers, steps, *, fixed=False, scales=None, program=None, travel=None):
    return f9_place.joint(
        rows, d, steps, fixed=fixed, scales=scales, workers=workers, expanded=True,
        program=program or d, layout_module=layout, regularizer=partial(layout.regularizer, d),
        row_penalty=travel or penalty(d),
        loss_fn=partial(f9_place._loss, backend=model.Placement),
        curvature_fn=partial(f9_place._curvature, backend=model.Placement),
    )


def place(args):
    workers = run.pin(args.index, 4)
    rows, inputs = training(args)
    d = layout.seed(model.design(), args.index)
    placed, info = optimize(d, rows, workers, STEPS)
    info.pop("scales")
    cost = layout.regularizer(placed, layout.Domain(placed).base)[0]
    return dict(inputs=inputs, seed=args.index, initial=d.fields(), design=placed.fields(),
                label="Continuous", steps=STEPS, placement=info, objective=info["ratio"] + cost,
                curvature=b09_layout.peaks(placed).tolist())


def collect(paths):
    trials = [run.read(p) for p in paths]
    if sorted(r["seed"] for r in trials) != list(range(4)) or any(
            r["inputs"] != trials[0]["inputs"] or r["steps"] != STEPS for r in trials):
        raise ValueError("Mismatched placement trials")
    best = min(trials, key=lambda r: (r["objective"], r["seed"]))
    hits = layout.boundaries(model.Design.read(best["design"]))
    if hits:
        raise ValueError(f"Expand and repeat placement before rounding: {hits}")
    return dict(inputs=best["inputs"], next=[best], seeds=trials)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "profile", "output-dir"):
        p.add_argument("--" + key, type=Path, required=key == "output-dir")
    p.add_argument("--input", action="append", nargs=3)
    p.add_argument("--index", type=int)
    return p


def main():
    p = parser()
    p.add_argument("--trial", type=Path, action="append")
    args = p.parse_args()
    run.save(args.output_dir, collect(args.trial) if args.trial else place(args))


if __name__ == "__main__":
    main()
