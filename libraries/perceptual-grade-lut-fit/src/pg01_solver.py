"""Fit Linear in scene-linear AP1. Use physical coordinates only for recovery and export."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import jax.numpy as jnp
import numpy as np

from . import b10_fit, control_convergence, linear, pg01_matrix as matrix, pg01_model as model


SOLVER = "ap1-matrix-v1"
IDENTITY = np.eye(3)


def _replace(point, first):
    return np.concatenate((np.ravel(first), np.asarray(point)[9:]))


def _xyz(point):
    return linear.AP1_TO_XYZ_D65 @ (IDENTITY + point[:9].reshape(3, 3)) @ linear.XYZ_D65_TO_AP1


def physical(unit, active, design, domain=matrix.PRODUCT, *, evaluator=model):
    """Format 6 retains the nonlinear units, with independent Linear controls."""
    first = matrix.from_unit(jnp.asarray(unit[:9]), domain)
    rest = evaluator.decode(jnp.asarray(unit).at[:9].set(design.origin[:9]), active, design)
    return rest.at[:9].set(first)


@dataclass(frozen=True)
class Backend:
    PARENT: model.Design
    domain: Optional[matrix.Domain] = None
    evaluator: object = model

    def decode(self, point, active, design):
        # Matrix slots never enter the historical coupled-heading decoder.
        tail = self.evaluator.decode(jnp.asarray(point).at[:9].set(design.origin[:9]), active, design)
        offsets = point[:9]
        if self.domain is not None:
            transform = matrix.jax_matrix(matrix.from_unit(point[:9], self.domain))
            ap1 = linear.XYZ_D65_TO_AP1 @ transform @ linear.AP1_TO_XYZ_D65
            offsets = (ap1 - IDENTITY).reshape(-1)
        return tail.at[:9].set(offsets)

    def predict(self, theta, scene, *, mode, design):
        transformed = scene @ (jnp.eye(3) + theta[:9].reshape(3, 3)).T
        return self.evaluator.predict(theta.at[:9].set(design.reset[:9]), transformed, mode=mode, design=design)


def reserve(design, scale):
    cost = b10_fit.grade_reserve(design, "xyz", scale)
    cost.mask = cost.mask.copy()
    cost.mask[:9] = False
    return cost


def _record(point, objective, cost, start, lane):
    return dict(point=point.tolist(), objective=float(objective), start=start, lane=lane,
                loss=float(objective - cost.penalty(point)[0]))


def _stats(record):
    return {k: record[k] for k in ("iterations", "evaluations", "termination", "certificate_rejections",
                                    "feasibility_rejections", "nonfinite_trials", "curvature_evaluations")
            if k in record}


def _in_product(point, info):
    if not info["reachable"]:
        raise ValueError("Cannot export an unreachable Linear matrix")
    return _replace(point, matrix.to_unit(info["values"]))


def _winner(candidates):
    return min(candidates, key=lambda row: row["objective"])


def snapshot(record, domain=None):
    """Freeze a matrix and nonlinear coordinates independently of the search domain."""
    point = np.asarray(record["point"])
    transform = _xyz(point) if domain is None else matrix.matrix_from_values(
        matrix.from_unit(point[:9], domain, xp=np))
    return dict(matrix=transform.tolist(), nonlinear=point[9:].tolist(),
                decomposition=matrix.decompose(transform),
                **{k: record[k] for k in ("loss", "objective", "start", "lane")})


def unit_for(row, domain=matrix.PRODUCT, *, warm=False):
    """An out-of-range projection may seed a new fit. It is never an exported solution."""
    values = row["decomposition"]["values"]
    if warm:
        if values is None:
            values = linear.DEFAULTS
        values = matrix.project(values, domain)
        if not matrix.safe(matrix.matrix_from_values(values)):
            values = linear.DEFAULTS
    elif values is None or not matrix.contains(values, domain) or row["decomposition"]["reasons"]:
        raise ValueError("No safe Linear decomposition in this domain")
    return np.r_[matrix.to_unit(values, domain), row["nonlinear"]]


class Search:
    def __init__(self, design, mode, rows, workers, evaluator=model):
        self.design, self.mode, self.rows, self.workers = design, mode, rows, workers
        self.evaluator = evaluator

    def run(self, initial, steps, scale, *, domain=None, lane="free"):
        d = self.design
        cost = reserve(d, scale)
        results = [[] for _ in initial]

        def observe(i):
            def evaluate(point, objective):
                # The pilot's final travel weight is unknown until both starts finish.
                # Preserve reset and all feasible pilot samples for that comparison.
                if lane == "pilot" or not results[i] or objective < results[i][-1]["objective"]:
                    info = matrix.decompose(_xyz(point))
                    if info["reachable"]:
                        results[i].append(_record(_in_product(point, info), objective, cost, i, lane))
            return evaluate

        def feasible(point):
            return matrix.safe(matrix.matrix_from_values(matrix.from_unit(point[:9], domain, xp=np)))

        jobs = [(d, i, np.asarray(point)) for i, point in enumerate(initial)]
        run, _ = control_convergence.worker(
            self.rows, jobs, self.mode, "scaled", steps, trace=False, model=Backend(d, domain, self.evaluator),
            kernels=cost if scale else None, unbounded=9 if domain is None else 0,
            observer_factory=observe if domain is None else None,
            feasible=feasible if domain is not None else None)
        with ThreadPoolExecutor(max_workers=min(self.workers, len(jobs))) as executor:
            records = list(executor.map(run, range(len(jobs))))
        best = [_record(np.asarray(r["best_unit"]), r["jax_loss"], cost, i, lane) for i, r in enumerate(records)]
        return best, [r for start in results for r in start], [_stats(r) for r in records]


def solve(design, mode, rows, workers, steps, starts, pilot_steps, weight, *, evaluator=model):
    """Start from neutral Linear axes with the requested exposure."""
    initial = [_replace(point, (2.**float(evaluator.decode(point, design.mask(mode), design)[0]) - 1.) * IDENTITY)
               for point in starts]
    return solve_offsets(design, mode, rows, workers, steps, initial, pilot_steps, weight, evaluator=evaluator)


def solve_offsets(design, mode, rows, workers, steps, initial, pilot_steps, weight, *, evaluator=model, always_refit=False):
    """Allow transferred AP1 matrices. The pilot calibrates only non-Linear travel."""
    search = Search(design, mode, rows, workers, evaluator)
    pilots, reachable, pilot_stats = search.run(initial, pilot_steps, 0., lane="pilot")
    normalizer = _winner(pilots)["loss"]
    if not np.isfinite(normalizer) or normalizer <= 0.:
        raise ValueError("Expected a positive finite training pilot loss")
    scale = weight * normalizer
    cost = reserve(design, scale)
    candidates = [_record(np.asarray(r["point"]), r["loss"] + cost.penalty(r["point"])[0],
                          cost, r["start"], r["lane"]) for r in reachable]
    fitted, valid, stats = search.run([r["point"] for r in pilots], steps, scale)
    candidates.extend(valid)
    free = snapshot(_winner(fitted))
    fallback = None
    if always_refit or not free["decomposition"]["reachable"]:
        incumbent = _winner(candidates)
        seeds = [np.asarray(incumbent["point"]), unit_for(free, warm=True)]
        refit, _, work = search.run(seeds, steps, scale, domain=matrix.PRODUCT, lane="refit")
        candidates.extend(refit)
        fallback = dict(work=work, reasons=free["decomposition"]["reasons"],
                        violations=free["decomposition"]["violations"])
    selected = _winner(candidates)
    result = snapshot(selected, matrix.PRODUCT)
    if not result["decomposition"]["reachable"]:
        raise ValueError("Selected Linear settings failed the reconstruction check")
    unit = selected["point"]
    return dict(pilot_steps=pilot_steps, pilot=dict(loss=normalizer, work=pilot_stats),
                fit_steps=steps, fit=dict(unit=unit, loss=selected["loss"], start=selected["start"],
                                          objective=selected["objective"], penalty_weight=weight,
                                          normalizer=normalizer, lane=selected["lane"], work=stats),
                linear=dict(free=free, selected=result, fallback=fallback))

