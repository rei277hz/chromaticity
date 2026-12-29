"""Short T17 fits with a bounded shoulder and either B16 Density path."""
import argparse
from itertools import product
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b12_model, b13_place, b15_fit, b16_model, b17_model as model
from .b16_fit import BUDGET, WEIGHT


FAMILIES = ("A", "C", "D")  # B uses A's fits in different coordinates.
PATHS = model.PATHS
ARMS = tuple(product(FAMILIES, PATHS))


def draws(design, base):
    """Preserve the two B16 starting Grades and their outputs at u = 1."""
    previous = b16_model.design(design.path)
    draws = []
    for _, index, unit in b15_fit.draws(previous, base, "aces"):
        before = np.asarray(b16_model.decode(unit, previous.mask("aces"), previous))
        # B16's full shoulder keeps 1/4 of the span at the incoming edge.
        edge = 1. - .75 * before[model.EDGE]
        z = unit.copy()
        z[model.EDGE] = (edge - model.EDGE_MIN) / (model.EDGE_MAX - model.EDGE_MIN)
        z[model.SHAPE] = design.origin[model.SHAPE]
        start = np.asarray(model.decode(z, design.mask("aces"), design))
        expected = before.copy()
        expected[model.EDGE], expected[model.SHAPE] = edge, 0.
        if not (0. <= z[model.EDGE] <= 1. and np.allclose(start, expected, atol=1.e-10, rtol=1.e-10)):
            raise ValueError("B17 start changed a B16 Grade or its edge target")
        draws.append((design, index, z))
    return draws


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--model", choices=FAMILIES, required=True)
    parser.add_argument("--path", choices=PATHS, required=True)
    args = parser.parse_args()
    workers = run.pin(ARMS.index((args.model, args.path)), len(ARMS))
    d = model.design(args.model, args.path)
    active = d.mask("aces")
    if (active.sum() != 63 + (d.model != "A") or d.mask("xyz").sum() != 60
            or list(active[list(model.OUTPUT)]) != [True, True, d.model != "A", False, True]
            or not np.allclose(model.decode(d.origin, active, d), d.reset, atol=1.e-10, rtol=1.e-10)):
        raise ValueError("Unexpected B17 control layout or reset")
    training = b13_place.training(args)
    source = training[0][2]
    base = b12_model.Design.read(source["design"])
    data = {(name, weight): (rows, fit["winners"][weight]["normalizer"])
            for name, weight, fit, rows in training if fit["mode"] == "aces"}
    if len(data) != 14:
        raise ValueError("Expected seven ACES grades at two weightings")
    starts = draws(d, base)
    wins = b10_fit.solve(d, "aces", data, workers, BUDGET, WEIGHT, lambda *_: starts,
                         backend_factory=model.Backend, reserve_factory=b15_fit.grade_reserve)
    pairs = [dict(grade=name, weight=w, mode="aces", **fit) for (name, w), fit in wins.items()]
    run.save(args.output_dir, dict(path=args.path, code=d.key, chart=source["chart"], design=d.fields(),
                                   budget=BUDGET, weight=WEIGHT, pairs=pairs))


if __name__ == "__main__":
    main()
