"""Fit the same physical model with and without a continuous cost for scarce travel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_place, b03_feasibility, b09_fit, b09_model, b09_starts, b10_model as model
from . import control_appearance as app, control_convergence, f9_model, optimizer


# Placement index and travel weight. Raw siblings measure the cost of preserving room.
PORTFOLIO = ((0, 0.), (0, .004), (1, 0.), (1, .004), (1, .012),
             (2, .004), (3, .004), (3, .004), (3, .008))
MODERATED = (*b09_starts.FACTORS[:3], .125)


def grade_reserve(design, mode, scale):
    """Only the open Grade contributes a travel penalty for forward-only Output."""
    return Reserve(design, "xyz", scale)


class Reserve(b09_fit.Travel):
    """A smooth rising marginal cost. Every physical endpoint remains feasible."""
    def __init__(self, design, mode, scale):
        super().__init__(design, mode, scale)
        low = np.full_like(design.origin, .12)
        high = low.copy()
        # Controls that already crossed old limits need usable response as
        # well as slider distance. The final audit tests both independently.
        for cols, radius in ((list(design.regional_indices), .23), (app.PIVOT, .21),
                             (app.SLOPE, .32), (f9_model._ANCHORS[:, 0], .22),
                             (f9_model._PROTECTION, .29)):
            low[cols] = high[cols] = radius
        high[app.KNEE] = .26
        high[b09_model._THRESHOLDS] = .23
        self.low = np.minimum(low, design.origin)
        self.high = np.minimum(high, 1. - design.origin)
        self.reserve = getattr(design, "response_reserve", design.seed >= 5)

    def penalty(self, z):
        z = np.asarray(z, dtype=float)
        low = z < self.low
        radius = np.where(low, self.low, self.high)
        distance = np.where(low, z, 1. - z)
        used = self.mask & (distance < radius)
        t = np.where(used, distance / np.where(used, radius, 1.), 1.)
        ratio = (1. - t) / (.15 + t)
        gradient = -2.3 * ratio / ((.15 + t)**2 * np.where(used, radius, 1.))
        value, grad = ratio @ ratio, np.where(low, gradient, -gradient)
        if self.reserve:
            extra, delta = self.response_cost(z)
            value += extra
            grad += delta
        return float(self.scale * value), self.scale * grad

    def response_cost(self, z):
        """Use the pilot sweeps to reserve extra travel on low-response sides."""
        grad = np.zeros_like(z)
        shadow, highlight = self.design.regional_indices
        # The measured 5% response point can be far inside the slider.
        # Add a squared hinge before it. There are no hard solver limits.
        ids = [f9_model._PROTECTION, shadow, highlight, app.SLOPE, 9]
        directions = np.array([1., -1., 1., -1., 1.])
        radius = np.array([.31, .16, .095, .27, .145])
        distance = np.where(directions > 0., z[ids], 1. - z[ids])
        deficit = np.where(self.mask[ids], np.maximum(0., 1. - distance / radius), 0.)
        partial = 125. * deficit
        grad[ids] = -2. * directions * partial / radius
        cost = partial @ deficit

        # A collision blocks both neighbors even when neither unit is
        # close to its endpoints. Differentiate both ends of each arc.
        hue = f9_model._ANCHORS[:, 2]
        gap = (1. / 6. + np.roll(z[hue], -1) - z[hue]) % 1. - self.design.hue_gap / 360.
        crowded = np.maximum(0., 1. - gap / .025)
        cost += 12. * (crowded @ crowded)
        grad[hue] += (24. / .025) * (crowded - np.roll(crowded, 1))

        # Expanding the high threshold becomes a dead edit when every pixel
        # is already below it. Ease the prior out at the output bypass.
        if self.mask[f9_model._LIMIT]:
            limit = z[f9_model._LIMIT]
            activation = limit**2 / (limit**2 + .01**2)
            i = b09_model._THRESHOLDS.start + 1
            t = max(0., z[i] - .66) / .1
            cost += activation * t**2
            grad[i] += 20. * t * activation
            grad[f9_model._LIMIT] += 2. * limit * .01**2 * t**2 / (limit**2 + .01**2)**2
        return cost, grad

    def initialize(self, unit):
        # Only initialize in the interior. Retain exact bypasses and keep
        # the solver free to return to either end of the full domain.
        interior = np.clip(unit, self.low * .55, 1. - self.high * .55)
        interior[f9_model._ANCHORS[:, 2]] = unit[f9_model._ANCHORS[:, 2]]
        return np.where(self.mask, interior, self.design.origin)


def selection(placements):
    entries = []
    for index, (slot, weight) in enumerate(PORTFOLIO):
        row = run.read(placements / f"{slot}.json")
        d = replace(model.Design.read(row["design"]), seed=index)
        entries.append(dict(design=d.fields(), penalty=weight, code=d.key, chart=row["chart"],
                            label=f"Regional ±{d.authority[0]:g}, λ {weight:g}", placement=slot))
    chart, = {e["chart"] for e in entries}
    return dict(chart=chart, next=entries)


def solve(d, mode, data, workers, budget, weight, starts_for, *, backend_factory=model.backend,
          reserve_factory=Reserve):
    starts, limit = budget
    backend = backend_factory(d)
    functions, costs = {}, {}
    for key, (rows, denominator) in data.items():
        cost = reserve_factory(d, mode, weight * denominator)
        costs[key] = cost
        jobs = starts_for(key, cost)
        functions[key], _ = control_convergence.worker(rows, jobs, mode, "scaled", limit, trace=False,
                                                        model=backend, kernels=cost if weight else None)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = {(k, i): executor.submit(fn, i)
                 for i in sorted(range(starts), key=lambda j: j % (starts // 2)) for k, fn in functions.items()}
    results = {}
    for key, ((scene, target, weights), denominator) in data.items():
        records = [tasks[key, i].result() for i in range(starts)]
        _, coords = backend.render(d.reset, scene, mode=mode, design=d)
        reset = optimizer.replay_loss(np.asarray(coords) - target, weights)
        results[key] = b09_fit.summarize(records, reset, d, costs[key], weight, denominator)
    return results


def draws(d, mode, moderate):
    factors = MODERATED if moderate else b09_starts.FACTORS
    cold = b09_starts.starts_for([d], mode, starts=4, factors=factors)
    if moderate:
        # Replace one redundant local draw with a second distance
        # along the first wider direction, without using a fitted seed.
        _, _, point = b09_starts.starts_for([d], mode, starts=4, factors=(1., 1., .20, .125))[2]
        cold[0] = (d, 0, point)
    return cold


def refit(args, budget, *, study=model, cold_start=False):
    workers = run.pin(args.index, args.lanes)
    selected = run.read(args.selection)
    entry = selected["next"][args.index]
    code, d, _ = study.entry(selected, args.index)
    if selected["chart"] != run.read(args.calibration)["chart"]:
        raise ValueError("Mismatched training chart")
    labels = [(Path(p).stem, w) for p, _, _ in args.input for w in run.OBJECTIVES]
    use_draws = budget[0] == 4 or cold_start
    if not use_draws:
        placed = run.read(args.placements / f"{entry['placement']}.json")
        if (labels != list(map(tuple, placed["labels"])) or placed["chart"] != selected["chart"]
                or replace(model.Design.read(placed["design"]), seed=d.seed) != d):
            raise ValueError("Unmatched B10 placement")
    training = list(zip(labels, b01_place.training(args), strict=True))
    for mode, count in (("xyz", 2), ("aces", 7)):
        data = {k: (rows, loss) for k, (kind, _, rows, loss) in training if kind == mode}
        if len(data) != 2 * count:
            raise ValueError("Missing or duplicate B10 grades")
        if use_draws:
            cold = draws(d, mode, args.moderate)[:budget[0]]

        def jobs(key, cost):
            if use_draws:
                return cold
            j = labels.index(key)
            return [(d, i, cost.initialize(np.asarray(placed[field][j])))
                    for i, field in enumerate(("initial", "units"))]

        wins = solve(d, mode, data, workers, budget, entry["penalty"], jobs)
        for grade in sorted({k[0] for k in data}):
            run.save(args.output_dir, dict(grade=grade, mode=mode, design=d.fields(), code=code,
                                           chart=selected["chart"], starts=budget[0], limit=budget[1],
                                           winners={w: wins[grade, w] for w in run.OBJECTIVES}), grade + ".json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "selection", "trials", "calibration", "placements"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--moderate", action="store_true")
    for key in ("index", "lanes", "starts"):
        parser.add_argument("--" + key, type=int)
    args = parser.parse_args()
    if not args.selection:
        run.save(args.output_dir, selection(args.placements))
    elif args.trials:
        b03_feasibility.screen_trials(args, model, args.lanes, budget=b09_model.budget(args.starts))
    else:
        refit(args, b09_model.budget(args.starts))


if __name__ == "__main__":
    main()
