"""Jointly fit shared landmarks with one independent 60/63-slider Grade per look."""
import argparse
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from scipy.stats import qmc

from . import alt_order_run as run, b22_fit, f9_place, jmh_place, ok_model, ok_place, ok_train
from . import pg01_solver, pg012_chart as model


NAMES = (*ok_place.NAMES, "Black start")
ARTIFICIAL = jmh_place.ARTIFICIAL | {"Black start minimum"}


class Domain:
    """Add the initial falloff below its moving endpoint. Pin peaks outside the Jacobian."""
    def __init__(self, d, expansion, fixed):
        self.base = np.asarray(d.positions)
        self.inner = ok_place.Domain(d, expansion=expansion)
        self.minimum = .1 / 2.**expansion
        self.indices = np.array([i for i in range(15) if not fixed or i not in model.PEAKS])
        self.peak = float(ok_model.neutral(1000., d.space))

    def valid(self, v):
        return (np.shape(v) == (15,) and self.inner.valid(v[:14]) and self.minimum <= v[14] <= v[7]
                and (len(self.indices) == 15 or np.allclose(np.array(v)[list(model.PEAKS)], self.peak,
                                                          atol=1.e-10, rtol=0.)))

    def unit(self):
        start = (self.base[14] - self.minimum) / (self.base[7] - self.minimum)
        return np.r_[self.inner.unit(), start][self.indices]

    def unpack(self, x):
        units = np.zeros(15)
        units[self.indices] = x
        values, jac = self.inner.unpack(units[:14])
        if len(self.indices) == 12:
            values[list(model.PEAKS)] = self.peak
        t = units[14]
        width = values[7] - self.minimum
        matrix = np.pad(jac, ((0, 1), (0, 1)))
        matrix[14, :14] = t * jac[7]
        matrix[14, 14] = width
        return np.r_[values, self.minimum + t * width], matrix[:, self.indices]


@dataclass(frozen=True)
class Layout:
    expansion: int
    fixed: bool

    def Domain(self, d, **options):
        return Domain(d, self.expansion, self.fixed)

    def updated(self, d, values):
        return model.design(d.variant, values)

    def boundaries(self, d, **options):
        domain = self.Domain(d)
        return [NAMES[i] + (" minimum" if u < .5 else " maximum")
                for i, u in zip(domain.indices, domain.unit(), strict=True) if min(u, 1. - u) <= ok_place.GUARD]


def coordinates(z, v, samples, mode, design, backend):
    theta = pg01_solver.physical(f9_place._destinations(z), design.mask(mode), design, evaluator=model)
    result = model.grade(theta, samples[:, :3], design=design, display=mode == "aces", positions=v)
    return ok_train.normalized(ok_train.features(ok_train.viewed(result, mode)), samples[0, 3:])


def training(args):
    d = model.design(args.space)
    rows, inputs, penalties = [], [], []
    for path, mode in args.input:
        path = Path(path)
        (scene, target, mass), mse, info = ok_train.training(args.chart, path, args.profile, mode)
        record = run.read(args.initial / (path.stem + ".json"))
        if (record["inputs"] != info or tuple(record["positions"]) != d.positions or record["space"] != d.variant
                or record["steps"] != 250 or tuple(record["ungraded_mse"]) != tuple(mse)):
            raise ValueError("Incompatible training seed")
        fit = record["optimizer"]
        factor = 9. / (4. if mode == "xyz" else 14.)
        samples = np.column_stack((scene, np.broadcast_to(mse, scene.shape)))
        rows.append((mode, fit["fit"]["unit"], (samples, target, mass), 1. / factor))
        inputs.append(info)
        penalties.append(ok_place.travel(d, factor * b22_fit.TRAVEL_WEIGHT * fit["pilot"]["loss"]))
    if (len({i["grade"] for i in inputs}) != 9 or sorted(r[0] for r in rows) != ["aces"] * 7 + ["xyz"] * 2
            or any(i["photo_count"] != 100 or i["corpus_sha256"] != inputs[0]["corpus_sha256"] for i in inputs)):
        raise ValueError("Expected nine grades and one 100-scene profile")
    return rows, inputs, penalties


def joint(rows, start, steps, workers, penalties, layout, **options):
    return f9_place.joint(
        rows, start, steps, workers=workers, program=model.design(start.variant), layout_module=layout,
        widths=(6, 9), penalties=penalties, loss_fn=partial(f9_place._loss, coordinates=coordinates),
        curvature_fn=partial(f9_place._curvature, coordinates=coordinates), **options)


def smooth(v):
    penalty, grad = jmh_place.smooth(v[:14])
    return penalty, np.r_[grad, 0.]


def place(d, fixed, index, expansion, data, workers):
    rows, inputs, penalties = data
    layout = Layout(expansion, fixed)
    domain = layout.Domain(d)
    start = d
    if index:
        sample = qmc.Sobol(15, scramble=True, seed=944).random_base2(2)[index][domain.indices]
        fraction = .125 if index < 3 else .4
        start = layout.updated(d, domain.unpack((1. - fraction) * domain.unit() + fraction * sample)[0])
    placed, info = joint(rows, start, 300, workers, penalties, layout, regularizer=smooth)
    cost, _ = smooth(np.array(placed.positions))
    return dict(space=d.variant, fixed=fixed, inputs=inputs, expansion=expansion, seed=index,
                initial=start.positions, positions=placed.positions, objective=info["ratio"] + cost,
                artificial=sorted(ARTIFICIAL.intersection(info["boundaries"])), **info)


def choose(d, fixed, seeds, retry):
    history = []
    for expansion in range(5):
        if (sorted(t["seed"] for t in seeds) != list(range(4)) or any(
                t["expansion"] != expansion or t["space"] != d.variant or t["fixed"] != fixed
                or t["inputs"] != seeds[0]["inputs"] or not np.isfinite(t["objective"]) for t in seeds)):
            raise ValueError("Inconsistent placement records")
        if not any(t["artificial"] for t in seeds):
            winner = min(seeds, key=lambda t: (t["objective"], t["seed"]))
            return dict(space=d.variant, fixed=fixed, expansion=expansion, inputs=winner["inputs"],
                        next=[winner], seeds=seeds, history=history)
        history.append(seeds)
        if expansion < 4:
            seeds = retry(expansion + 1)
    raise ValueError("Unresolved artificial boundaries after expansion")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    jmh_place.options(p)
    p.add_argument("--space", required=True, choices=model.VARIANTS)
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--trial", type=Path, action="append")
    p.add_argument("--lane", type=int, required=True)
    args = p.parse_args()
    workers = run.pin(args.lane + (args.seed or 0), 16)
    d = model.design(args.space)
    if args.trial:
        def retry(expansion):
            data = training(args)
            return [place(d, args.fixed, i, expansion, data, workers) for i in range(4)]

        result = choose(d, args.fixed, list(map(run.read, args.trial)), retry)
    else:
        result = place(d, args.fixed, args.seed, 0, training(args), workers)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
