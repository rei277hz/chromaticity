"""Fit B09 on training rows. Keep pixel error separate from the optional travel cost."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_place, b03_feasibility, b09_model, b09_search, b09_starts
from . import control_appearance as app, control_convergence, control_curvature, control_density
from . import control_toning_search as search, f9_model, optimizer


class Travel:
    """One squared hinge per active slider inside the outer tenth of the box."""
    per_grade_curvature = staticmethod(control_curvature.curvature)

    def __init__(self, design, mode, scale):
        self.design = design
        self.scale = scale
        self.mask = design.mask(mode)
        # A reset on or close to an endpoint must not create pressure to move.
        self.low = np.minimum(.1, design.origin)
        self.high = np.maximum(.9, design.origin)

    def penalty(self, z):
        z = np.asarray(z)
        delta = np.where(self.mask, z - np.clip(z, self.low, self.high), 0.)
        if z[app.STRENGTH] <= 1.e-6:
            delta[[app.KNEE, app.SLOPE]] = 0.
        if z[f9_model._LIMIT] <= 1.e-6:
            delta[control_density.OUTPUT.start:f9_model._LIMIT] = 0.
        if b09_model.hard_clip(self.design, z):
            delta[f9_model._LIMIT] = 0.
        if np.all(z[f9_model._ANCHORS[:, 0]] == .5):
            delta[f9_model._PROTECTION] = 0.
        return float(self.scale * 100. * (delta @ delta)), self.scale * 200. * delta

    def compiled(self, z, rows, **kwargs):
        loss, grad = search.compiled(z, rows, **kwargs)
        cost, extra = self.penalty(z)
        return float(loss) + cost, np.asarray(grad) + extra


def summarize(records, reset, design, travel, weight, denominator):
    starts = []
    for r in records:
        cost = travel.penalty(r["best_unit"])[0]
        starts.append(dict(loss=r["jax_loss"] - cost, objective=r["jax_loss"], penalty_cost=cost,
                           best_unit=r["best_unit"], initial_unit=r["initial_unit"], start=r["start"],
                           iterations=r["iterations"], stop=r["termination"]))
    best = min([dict(start=None, objective=reset, loss=reset, best_unit=design.origin.tolist()), *starts],
               key=lambda r: r["objective"])
    return dict(loss=best["loss"], start=best["start"], unit=best["best_unit"], starts=starts,
                penalty_weight=weight, normalizer=denominator, reset_loss=reset)


def fit(design, mode, data, workers, budget, weight):
    starts, limit = budget
    jobs = b09_starts.starts_for([design], mode, starts=starts)
    model = b09_model.backend(design)
    functions, costs = {}, {}
    for key, (rows, denominator) in data.items():
        travel = Travel(design, mode, weight * denominator)
        costs[key] = travel
        functions[key], _ = control_convergence.worker(rows, jobs, mode, "scaled", limit, trace=False,
                                                        model=model, kernels=travel if weight else None)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = {(k, i): executor.submit(fn, i)
                 for i in sorted(range(starts), key=lambda j: j % (starts // 2)) for k, fn in functions.items()}
    wins = {}
    for key, ((scene, target, weights), denominator) in data.items():
        records = [tasks[key, i].result() for i in range(starts)]
        _, coords = model.render(design.reset, scene, mode=mode, design=design)
        reset = optimizer.replay_loss(np.asarray(coords) - target, weights)
        wins[key] = summarize(records, reset, design, costs[key], weight, denominator)
    return wins


def refit(args, budget):
    workers = run.pin(args.index, args.lanes)
    selection = run.read(args.selection)
    code, design, _ = b09_model.entry(selection, args.index)
    weight = selection["next"][args.index]["penalty"]
    if (selection["chart"] != run.read(args.calibration)["chart"] or weight not in (0., *b09_search.WEIGHTS)
            or not isinstance(design, b09_model.Design)):
        raise ValueError("Unexpected B09 training inputs")
    pairs = [(Path(p).stem, w) for p, _, _ in args.input for w in run.OBJECTIVES]
    training = list(zip(pairs, b01_place.training(args), strict=True))
    for mode, count in (("xyz", 2), ("aces", 7)):
        data = {key: (rows, loss) for key, (kind, _, rows, loss) in training if kind == mode}
        if len(data) != 2 * count:
            raise ValueError("Missing or duplicate training grades")
        wins = fit(design, mode, data, workers, budget, weight)
        for grade in sorted({name for name, _ in data}):
            record = dict(grade=grade, mode=mode, design=design.fields(), code=code, chart=selection["chart"],
                          starts=budget[0], limit=budget[1], winners={w: wins[grade, w] for w in run.OBJECTIVES})
            run.save(args.output_dir, record, grade + ".json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "selection", "trials", "calibration"):
        parser.add_argument("--" + key, type=Path, required=key != "trials")
    parser.add_argument("--input", nargs=3, action="append", required=True)
    for key in ("index", "lanes", "starts"):
        parser.add_argument("--" + key, type=int, required=True)
    args = parser.parse_args()
    budget = b09_model.budget(args.starts)
    if args.trials:
        b03_feasibility.screen_trials(args, b09_model, args.lanes, budget=budget)
    else:
        refit(args, budget)


if __name__ == "__main__":
    main()
