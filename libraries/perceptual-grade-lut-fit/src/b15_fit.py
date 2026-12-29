"""Matched short refits for three Low Midtones designs and a placement control."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b12_model, b13_fit, b13_model, b13_place, b15_model as model, control_toning
from .b13_fit import BUDGET, WEIGHT, grade_reserve


FAMILIES = ("T12", *model.FAMILIES)


def draws(design, base, mode):
    """Use identical legal Tone offsets, preserving the other B13 starting edits."""
    jobs = b13_fit.draws(design, base, mode)
    # Large Input Shadows offsets from the archive can push Low Midtones
    # through Midtones. Move only M and H on start 0, using their original
    # offsets before any conditioning on the first input. Start 1 at reset.
    _, _, point = b10_fit.draws(base, mode, True)[0]
    initial = b12_model.decode(point, base.mask(mode), base)
    moved = np.log2(np.asarray(initial)[10:12] / base.reset[10:12])
    for _, index, z in jobs:
        ev = np.r_[0., moved] if index == 0 else np.zeros(3)
        z[9:12] = design.input_units(ev)
        actual = model.decode(z, design.mask(mode), design)[9:12]
        if not np.allclose(np.log2(actual / design.reset[9:12]), ev, rtol=0., atol=1.e-10):
            raise ValueError("Clipped B15 input start")
    return jobs


def design_for(placements, variant, fixed):
    if variant == "T12":
        return b13_fit.design_for(placements, variant, fixed)
    source = "T15" if variant == "T17-matched" else variant
    row = run.read(placements / (source + ".json"))
    design = model.Design(**row["design"], variant=variant, shadow_j=row["shadow_j"],
                          fixed_transition=fixed)
    target = np.asarray(design.locations)[list(model.TARGETS)]
    shadow_nits = None if design.shadow_j is None else float(control_toning.nits(design.shadow_j))
    if (row["variant"] != source or row["code"] != "B15-" + source
            or not np.array_equal(row["tone_j"], target) or row["shadow_nits"] != shadow_nits
            or not np.allclose(row["nits"], design.reset[9:12], atol=1.e-10, rtol=1.e-10)):
        raise ValueError("Mismatched B15 placement")
    if variant != source:
        row = dict(row, variant=variant, code=design.key, placement=None)
    return design, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "placements", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--variant", choices=FAMILIES, required=True)
    parser.add_argument("--transition", choices=("free", "fixed"), required=True)
    args = parser.parse_args()
    fixed = args.transition == "fixed"
    workers = run.pin(FAMILIES.index(args.variant) + len(FAMILIES) * fixed, 2 * len(FAMILIES))
    backend = b13_model if args.variant == "T12" else model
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
        if not active[9] or active.sum() != (60 if mode == "xyz" else 65 - fixed):
            raise ValueError("Unexpected fitted control count")
        if not np.allclose(model.decode(design.origin, active, design), design.reset, atol=1.e-10, rtol=1.e-10):
            raise ValueError("Invalid B15 reset")
        cold = draws(design, base, mode)
        wins = b10_fit.solve(design, mode, data, workers, BUDGET, WEIGHT, lambda *_: cold,
                             backend_factory=backend.Backend, reserve_factory=grade_reserve)
        results.extend(dict(grade=name, weight=w, mode=mode, **fit) for (name, w), fit in wins.items())
    run.save(args.output_dir, dict(**row, fixed=fixed, shared_nits=design.shared_nits,
                                   budget=BUDGET, weight=WEIGHT, pairs=results))


if __name__ == "__main__":
    main()
