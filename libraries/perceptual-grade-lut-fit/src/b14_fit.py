"""Refit the four-knot toe with either the T12 destinations or their own placement."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b12_model, b13_fit, b13_place, b14_model as model
from .b13_fit import BUDGET, WEIGHT


def design_for(placements, variant, fixed):
    reference, t12 = b13_fit.design_for(placements, "T12", fixed)
    if variant == "matched":
        row = dict(t12, code="B14-matched", variant=variant, placement=None,
                   nits=t12["nits"][1:], tone_j=t12["tone_j"][1:])
    else:
        row = run.read(placements / "T14.json")
    design = model.Design(**row["design"], variant=variant, shared_nits=reference.shared_nits,
                          fixed_transition=fixed)
    expected = np.asarray(design.locations)[list(model.TARGETS)]
    if (row["chart"] != t12["chart"] or row["variant"] != variant
            or not np.array_equal(row["tone_j"], expected)
            or not np.allclose(row["nits"], design.reset[10:12], atol=1.e-10, rtol=1.e-10)):
        raise ValueError("Mismatched B14 placement")
    return design, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "placements", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--variant", choices=model.FAMILIES, required=True)
    parser.add_argument("--transition", choices=("free", "fixed"), required=True)
    args = parser.parse_args()
    fixed = args.transition == "fixed"
    workers = run.pin(list(model.FAMILIES).index(args.variant) + 2 * fixed, 4)
    design, row = design_for(args.placements, args.variant, fixed)
    training = b13_place.training(args)
    source = training[0][2]
    base = b12_model.Design.read(source["design"])
    if row["chart"] != source["chart"]:
        raise ValueError("Unexpected placement chart")
    results = []
    for mode in (("aces",) if fixed else ("aces", "xyz")):
        data = {(name, w): (rows, fit["winners"][w]["normalizer"])
                for name, w, fit, rows in training if fit["mode"] == mode}
        active = design.mask(mode)
        if active[9] or active.sum() != (59 if mode == "xyz" else 64 - fixed):
            raise ValueError("Unexpected fitted control count")
        if not np.allclose(model.decode(design.origin, active, design), design.reset, atol=1.e-10, rtol=1.e-10):
            raise ValueError("Invalid B14 reset")
        cold = b13_fit.draws(design, base, mode)
        wins = b10_fit.solve(design, mode, data, workers, BUDGET, WEIGHT, lambda *_: cold,
                             backend_factory=model.Backend, reserve_factory=b13_fit.grade_reserve)
        results.extend(dict(grade=name, weight=w, mode=mode, **fit) for (name, w), fit in wins.items())
    run.save(args.output_dir, dict(**row, fixed=fixed, shared_nits=design.shared_nits,
                                   budget=BUDGET, weight=WEIGHT, pairs=results))


if __name__ == "__main__":
    main()
