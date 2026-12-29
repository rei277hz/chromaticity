"""Refit each B18 alternative from the two B16 Original Lightness starts."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b12_model, b13_place, b15_fit, b16_model, b18_model as model
from .b16_fit import BUDGET, WEIGHT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--family", choices=(*model.ARMS, "original"), required=True)
    parser.add_argument("--zero", action="store_true", help="Start all candidates at the bypassed Grade")
    args = parser.parse_args()
    arms = ("original", *model.SHAPES) if args.zero else model.ARMS
    workers = run.pin(arms.index(args.family), len(arms))
    original = b16_model.design("original")
    d = original if args.family == "original" else model.design(args.family)
    active = d.mask("aces")
    if (active.sum() != {"off": 60, "full": 62, "original": 63}.get(args.family, 64) or d.mask("xyz").sum() != 60
            or not np.allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10, rtol=1.e-10)):
        raise ValueError("Unexpected B18 control layout or reset")
    training = b13_place.training(args)
    source = training[0][2]
    base = b12_model.Design.read(source["design"])
    data = {(name, weight): (rows, fit["winners"][weight]["normalizer"])
            for name, weight, fit, rows in training if fit["mode"] == "aces"}
    if len(data) != 14:
        raise ValueError("Expected seven ACES grades at two weightings")
    starts = []
    for _, index, unit in b15_fit.draws(original, base, "aces"):
        z = np.where(active, unit, d.origin)
        z[model.SHAPE] = d.origin[model.SHAPE]
        if args.zero:
            z[model.STRENGTH] = 0.
        starts.append((d, index, z))
    wins = b10_fit.solve(d, "aces", data, workers, BUDGET, WEIGHT, lambda *_: starts,
                         backend_factory=model.Backend, reserve_factory=b15_fit.grade_reserve)
    pairs = [dict(grade=name, weight=w, mode="aces", **fit) for (name, w), fit in wins.items()]
    run.save(args.output_dir, dict(path=d.path, code=d.key, chart=source["chart"], design=d.fields(),
                                   budget=BUDGET, weight=WEIGHT, pairs=pairs))


if __name__ == "__main__":
    main()
