"""Matched B13 refits with training-only winner selection."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b12_model, b13_model as model, b13_place


BUDGET = (2, 60)
WEIGHT = .008


def design_for(placements, variant, fixed):
    rows = [run.read(placements / (family + ".json")) for family in model.FAMILIES]
    shared = tuple(tuple(row["nits"]) for row in rows)
    if len({r["chart"] for r in rows}) != 1 or [r["variant"] for r in rows] != list(model.FAMILIES):
        raise ValueError("Mismatched Tone placements")
    row = rows[list(model.FAMILIES).index(variant)]
    design = model.Design(**row["design"], variant=variant, shared_nits=shared, fixed_transition=fixed)
    return design, row


def draws(design, base, mode):
    """Transport the same two moderated B12 starts into the common EV box."""
    result = []
    for _, i, unit in b10_fit.draws(base, mode, True)[:BUDGET[0]]:
        z = unit.copy()
        inputs = b12_model.decode(unit, base.mask(mode), base)[9:12]
        z[9:12] = design.input_units(np.log2(np.asarray(inputs) / base.reset[9:12]))
        z[model.OUTPUT] = design.origin[model.OUTPUT]
        if mode == "aces":
            z[model.OUTPUT[0]] = .55 if i == 0 else .25
            z[model.OUTPUT[3]] = 1. if design.fixed_transition or i == 1 else .5
        result.append((design, i, z))
    return result


def grade_reserve(design, mode, scale):
    # Output has no B10 RGB limiter, saturation-position Knee or slope box.
    return b10_fit.Reserve(design, "xyz", scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "placements", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--variant", choices=model.FAMILIES, required=True)
    parser.add_argument("--transition", choices=("free", "fixed"), required=True)
    args = parser.parse_args()
    fixed = args.transition == "fixed"
    workers = run.pin(list(model.FAMILIES).index(args.variant) + 4 * fixed, 8)
    d, row = design_for(args.placements, args.variant, fixed)
    training = b13_place.training(args)
    source = training[0][2]
    base = b12_model.Design.read(source["design"])
    if row["chart"] != source["chart"]:
        raise ValueError("Unexpected placement chart")
    results = []
    for mode in (("aces",) if fixed else ("aces", "xyz")):
        data = {(name, w): (rows, fit["winners"][w]["normalizer"])
                for name, w, fit, rows in training if fit["mode"] == mode}
        cold = draws(d, base, mode)
        if d.mask(mode).sum() != (60 if mode == "xyz" else 65 - fixed):
            raise ValueError("Unexpected fitted control count")
        if not np.allclose(model.decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-10, rtol=1.e-10):
            raise ValueError("Invalid B13 reset")
        wins = b10_fit.solve(d, mode, data, workers, BUDGET, WEIGHT, lambda *_: cold,
                             backend_factory=model.Backend, reserve_factory=grade_reserve)
        results.extend(dict(grade=name, weight=w, mode=mode, **fit) for (name, w), fit in wins.items())
    run.save(args.output_dir, dict(**row, fixed=fixed, shared_nits=d.shared_nits, budget=BUDGET,
                                  weight=WEIGHT, pairs=results))


if __name__ == "__main__":
    main()
