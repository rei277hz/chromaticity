"""Matched cold fits for the B22 reference and all B25 layouts."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b13_fit, b22_fit, b22_model, chart_fit, linear


BUDGET = (4, 200)


def starts(d, mode):
    """Keep the same physical edits relative to each layout's neutral reset."""
    offsets = ((0., 0., 0.), (.25, .55, 0.), (-.35, .25, -.15), (.5, .8, .25))
    for index, (exposure, strength, density) in enumerate(offsets):
        unit = d.origin.copy()
        unit[0] += exposure / (linear.UPPER[0] - linear.LOWER[0])
        if mode == "aces":
            unit[b22_model.STRENGTH] = strength
            unit[b22_model.DENSITY] += density / b22_model._DENSITY_RANGE
        yield d, index, unit


def training(chart, grade, profile, mode, ref):
    source, target, mass, info = b22_fit.inputs(chart, grade, profile, mode, "photo", 256)
    base = b22_model.design()
    pilot = run.read(ref)
    b22_fit.winner(base, mode, pilot, b22_fit.provenance(base, info))
    if pilot["pilot_steps"] != b22_fit.PILOT_STEPS or pilot["fit"]["penalty_weight"] != b22_fit.TRAVEL_WEIGHT:
        raise ValueError("Incorrect pilot budget or travel cost")
    return chart_fit.training_inputs(source, target, mass, mode), pilot, info


def refit(d, model, mode, rows, workers, normalizer):
    jobs = list(starts(d, mode))
    if not np.isfinite(normalizer) or normalizer <= 0.:
        raise ValueError("Invalid Grade penalty normalization")
    if not np.allclose(model.decode(d.origin, d.mask(mode), d), d.reset, atol=1.e-10, rtol=1.e-10):
        raise ValueError("Landmark layout does not admit a neutral reset")
    return b10_fit.solve(d, mode, {mode: (rows, normalizer)}, workers, BUDGET, b22_fit.TRAVEL_WEIGHT,
                         lambda *_: jobs, backend_factory=model.Backend, reserve_factory=b13_fit.grade_reserve)[mode]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "profile", "reference", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    workers = run.pin(args.lane, args.lanes)
    rows, pilot, info = training(args.chart, args.grade, args.profile, args.mode, args.reference)
    if args.selection:
        from . import b25_model as model
        selection = run.read(args.selection)
        if info not in selection["inputs"]:
            raise ValueError("Changed training inputs")
        if args.index >= len(selection["next"]):
            run.save(args.output_dir, dict(unused=True))
            return
        entry = selection["next"][args.index]
        d = model.Design.read(entry["design"])
        label = entry["label"]
    else:
        model = b22_model
        d = model.design()
        label = "B22 Original"
    fit = refit(d, model, args.mode, rows, workers, pilot["pilot"]["loss"])
    run.save(args.output_dir, dict(inputs=info, mode=args.mode, code=d.key, label=label, design=d.fields(),
                                   budget=BUDGET, fit=fit))


if __name__ == "__main__":
    main()
