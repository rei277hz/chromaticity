"""Matched B25 fits with the A02 Follow control."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_order_run as run, b10_fit, b22_fit, b25_fit, b25_place, chart_fit, f9_place
from . import b25_follow_model as model, b25_model as regional


class Reserve(b10_fit.Reserve):
    """Keep common travel terms and apply the ordinary radius to Follow."""
    def __init__(self, design, scale):
        super().__init__(design, "xyz", scale)
        i = model.FOLLOW
        self.low[i] = min(.12, design.origin[i])
        self.high[i] = min(.12, 1. - design.origin[i])

    def response_cost(self, z):
        indices = list(self.design.regional_indices)
        neutral = np.array(z, copy=True)
        neutral[indices] = .5
        value, gradient = super().response_cost(neutral)
        gradient[indices] = 0.
        return value, gradient


def reserve(d, mode, scale):
    return Reserve(d, scale)


def placement_penalty(d):
    cost = reserve(d, "xyz", b22_fit.TRAVEL_WEIGHT)
    restore = jax.jit(f9_place._destinations)

    def evaluate(z):
        value, gradient = cost.penalty(np.asarray(restore(z)))
        return value, np.asarray(b25_place._pullback(z, gradient))

    return evaluate


def design_at(selection, fixed):
    if not selection["next"]:
        if fixed or not selection.get("blocked"):
            raise ValueError("Missing Follow placement")
        return None
    entry, = selection["next"]
    if fixed:
        return model.design_from(regional.Design.read(entry["design"]))
    return model.Design.read(entry["design"])


def fit(args):
    selection = run.read(args.selection)
    d = design_at(selection, args.fixed)
    if d is None:
        return dict(unused=True)
    workers = run.pin(args.lane, args.lanes)
    rows, pilot, info = b25_fit.training(args.chart, args.grade, args.profile, args.mode, args.reference)
    if info not in selection["inputs"]:
        raise ValueError("Changed training inputs")
    normalizer = pilot["pilot"]["loss"]
    if not np.isfinite(normalizer) or normalizer <= 0.:
        raise ValueError("Invalid Grade penalty normalization")
    if not np.allclose(model.decode(d.origin, d.mask(args.mode), d), d.reset, atol=1.e-10, rtol=1.e-10):
        raise ValueError("Follow layout does not admit a neutral reset")
    result = b10_fit.solve(
        d, args.mode, {args.mode: (rows, normalizer)}, workers, b25_fit.BUDGET, b22_fit.TRAVEL_WEIGHT,
        lambda *_: list(b25_fit.starts(d, args.mode)), backend_factory=model.Backend, reserve_factory=reserve,
    )[args.mode]
    return dict(inputs=info, mode=args.mode, code=d.key, design=d.fields(), budget=b25_fit.BUDGET, fit=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "grade", "profile", "reference", "selection", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mode", choices=chart_fit.MODES, required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    run.save(args.output_dir, fit(args))


if __name__ == "__main__":
    main()
