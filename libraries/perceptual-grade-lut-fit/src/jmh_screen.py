"""Weighted training screen and warm control transfer for the two JMh grids."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_black, alt_order_run as run, control_curvature, control_hue_select as hue, f9_place
from . import jmh_grid, jmh_place, jmh_train, ok_model, ok_place


SAMPLES, STEPS = 1024, 30


def transfer(z, source, destination):
    """Source coordinates encode absolute nits. Black uses a fraction of its endpoint."""
    unit = np.array(z)
    unit[alt_black.LEVEL] *= source[7] / destination[7]
    if unit[alt_black.LEVEL] > 1. + 1.e-10:
        raise ValueError("Cannot preserve Black lift inside the new control domain")
    unit[alt_black.LEVEL] = min(unit[alt_black.LEVEL], 1.)
    return unit


class Screen:
    def __init__(self, source, units, rows, penalties, expansion, workers):
        self.program = ok_model.design("jmh")
        self.source = source
        self.expansion = expansion
        self.penalties = penalties
        self.workers = min(workers, len(rows))
        self.scales = None
        self.rows, self.points = [], []
        for unit, (mode, _, (scene, target, mass), ref) in zip(units, rows, strict=True):
            # Materialize the host-side Tone input bounds before tracing the first loss.
            if np.shape(unit) != self.program.origin.shape:
                raise ValueError("Invalid JMh control vector for warm transfer")
            idx, weights = control_curvature.sample(mass, SAMPLES)
            data = scene[idx], target[idx], weights
            self.rows.append((mode, unit, data, ref))
            self.points.append((mode, hue.encode_destinations(unit, hue.study.CENTERS), f9_place._blocks(data), ref))

    def scores(self, values):
        values = np.asarray(values)

        def grade(row):
            mode, unit, blocks, ref = row
            return [float(f9_place._loss(transfer(unit, self.source, v), v, blocks, mode, self.program,
                                         False, coordinates=ok_place.coordinates)) / ref for v in values]

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return np.mean(list(pool.map(grade, self.points)), axis=0)

    def adjust(self, v):
        rows = [(mode, transfer(z, self.source, v), data, ref) for mode, z, data, ref in self.rows]
        _, info = jmh_place.joint(rows, ok_model.design("jmh", v), STEPS, self.workers, self.penalties,
                                  jmh_place.Layout(self.expansion, True), fixed=True, scales=self.scales)
        self.scales = info["scales"]
        return info["ratio"]


def search(args):
    fixed = run.read(args.fixed)
    if fixed["format"] != jmh_train.FORMAT or fixed["id"] != "fixed":
        raise ValueError("Missing fixed-peak placement")
    inputs = fixed["inputs"]
    refine = run.read(args.refine) if args.refine else None
    expansion = fixed["expansion"]
    base = dict(format=jmh_train.FORMAT, inputs=inputs, expansion=expansion, samples=SAMPLES, steps=STEPS)
    if refine:
        if refine["format"] != jmh_train.FORMAT or refine["inputs"] != inputs:
            raise ValueError("Unmatched first round")
        if refine["selected"] is not None:
            return dict(base, next=[], skipped=True)
    if args.study:
        studies = [run.read(p) for p in args.study]
        if (sorted(s["level"] for s in studies) != ([2, 2] if refine else [0, 1])
                or any(s[k] != v for s in studies for k, v in base.items())):
            raise ValueError("Mismatched grid studies")
        picks = jmh_grid.choose(studies)
        if not picks:
            raise ValueError("No eligible grid layouts")
        first = 7 if refine else 1
        return dict(base, next=[dict(r, id=f"round-{i}") for i, r in enumerate(picks, first)], trials=studies)
    workers = run.pin(args.index, 2)
    rows, actual, penalties = jmh_place.training(args)
    if actual != inputs:
        raise ValueError("Changed chart inputs")
    source, units = fixed["best"]["layout"], fixed["best"]["units"]
    if refine:
        names = refine["ranking"][:2]
        name = names[args.index % len(names)]
        center, = [m for m in refine["models"] if m["id"] == name]
        source = center["layout"]
        units = [f["optimizer"]["fit"]["unit"] for f in center["fits"]]
    screen = Screen(source, units, rows, penalties, expansion, workers)
    minimum = max(z[alt_black.LEVEL] for z in units) * source[7]
    return dict(base, **jmh_grid.search(source, 2 if refine else args.index, screen, expansion,
                                        minimum_black=minimum))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    jmh_place.options(p)
    p.add_argument("--index", choices=(0, 1), type=int)
    p.add_argument("--fixed", type=Path, required=True)
    p.add_argument("--study", type=Path, action="append")
    p.add_argument("--refine", type=Path)
    args = p.parse_args()
    run.save(args.output_dir, search(args))


if __name__ == "__main__":
    main()
