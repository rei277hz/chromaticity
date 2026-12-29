"""Fit a single raw modCAM16 contrast pivot across all nine PG 0.1 grades."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, b25_place, chart_fit, f9_place, pg01_model as model


# Evaluate the old physical pivot on the new stop-based model. A later
# freeze of the winning production pivot must not change these starts.
REFERENCE = .2291014425085945
SEEDS = (.08, .16, .32, .64)
STEPS = 100
BOUNDS = (.02, 1.28)


def pilot(args):
    workers = run.pin(args.lane, 9)
    d = model.pivot_study_design(pivot=REFERENCE)
    source, target, mass, info = b22_fit.inputs(args.chart, args.grade, args.profile, args.mode, "photo", 256)
    rows = chart_fit.training_inputs(source, target, mass, args.mode)
    record = b22_fit.solve(d, args.mode, rows, workers, b22_fit.FIT_STEPS)
    record.update(provenance=b22_fit.provenance(d, info), training_pixels=len(rows[0]))
    return record


def training(args):
    design = model.pivot_study_design(pivot=REFERENCE)
    rows, inputs = [], []
    for path, mode, result in args.input:
        source, target, mass, info = b22_fit.inputs(args.chart, Path(path), args.profile, mode, "photo", 256)
        record = run.read(Path(result))
        b22_fit.winner(design, mode, record, b22_fit.provenance(design, info))
        rows.append((mode, np.asarray(record["fit"]["unit"]), chart_fit.training_inputs(source, target, mass, mode),
                     record["pilot"]["loss"]))
        inputs.append(info)
    if len({i["grade"] for i in inputs}) != 9 or sorted(i["mode"] for i in inputs) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected two open and seven display grades")
    return rows, inputs


class Placement:
    """The final landmark slot transports the raw pivot to a dynamic JAX argument."""
    decode = staticmethod(model.decode)

    @staticmethod
    def predict(theta, scene, *, mode, design, knots, shapes):
        return model.predict_at_pivot(theta, scene, mode=mode, design=design, pivot=knots[4][1])


class Domain:
    def __init__(self, design, **options):
        self.base = np.array([*design.locations[:10], design.saturation_pivot])
        self.low, self.high = np.log2(BOUNDS)

    def valid(self, values):
        return np.all(np.isfinite(values)) and self.low < np.log2(values[-1]) < self.high

    def unit(self):
        return np.array([(np.log2(self.base[-1]) - self.low) / (self.high - self.low)])

    def unpack(self, unit):
        values = self.base.copy()
        values[-1] = np.exp2(self.low + unit[0] * (self.high - self.low))
        jac = np.zeros((len(values), 1))
        jac[-1, 0] = values[-1] * np.log(2.) * (self.high - self.low)
        return values, jac


class Layout:
    Domain = Domain

    @staticmethod
    def updated(design, values):
        return model.pivot_study_design(pivot=float(values[-1]))

    @staticmethod
    def boundaries(design, **options):
        unit, = Domain(design).unit()
        return ["lower"] if unit <= 1.e-6 else ["upper"] if unit >= 1. - 1.e-6 else []


def place(args):
    workers = run.pin(args.lane, len(SEEDS))
    rows, inputs = training(args)
    seed = SEEDS[args.lane]
    d = model.pivot_study_design(pivot=seed)
    placed, info = f9_place.joint(
        rows, d, STEPS, workers=workers, program=d, layout_module=Layout, row_penalty=b25_place.penalty(d),
        loss_fn=partial(f9_place._loss, backend=Placement), curvature_fn=partial(f9_place._curvature, backend=Placement),
    )
    info.pop("scales")
    return dict(inputs=inputs, seed=seed, pivot=placed.saturation_pivot, bounds=BOUNDS, steps=STEPS, **info)


def collect(records):
    if (sorted(r["seed"] for r in records) != list(SEEDS)
            or any(r["inputs"] != records[0]["inputs"] or tuple(r["bounds"]) != BOUNDS or r["steps"] != STEPS
                   or not np.isfinite(r["ratio"]) for r in records)):
        raise ValueError("Inconsistent pivot searches")
    contacts = [(r["seed"], r["boundaries"]) for r in records if r["boundaries"]]
    if contacts:
        raise ValueError(f"Expand BOUNDS on the indicated side and repeat all four searches: {contacts}")
    best = min(records, key=lambda r: (r["ratio"], r["seed"]))
    return dict(pivot=best["pivot"], seed=best["seed"], inputs=best["inputs"], trials=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trial", action="append", type=Path)
    parser.add_argument("--input", action="append", nargs=3)
    parser.add_argument("--mode", choices=chart_fit.MODES)
    parser.add_argument("--lane", type=int)
    for key in ("chart", "profile", "grade"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if args.trial:
        result = collect([run.read(p) for p in args.trial])
    elif args.input:
        result = place(args)
    else:
        result = pilot(args)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
