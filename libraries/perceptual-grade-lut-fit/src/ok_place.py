"""Continuous common landmarks, with separate grade settings and no validation inputs."""
import argparse
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from . import alt_order_run as run, b22_fit, f9_place, ok_model, ok_train
from . import pg01_solver, pg01_spec as spec


NAMES = ("Tone Low Midtones", "Tone Midtones", "Tone Highlights", "Toning Shadows",
         "Toning Low Midtones", "Toning Midtones", "Toning Highlights", "Black endpoint",
         "Raw saturation pivot", "Regional low", "Regional lower bend", "Regional mid",
         "Regional upper bend", "Regional peak")
GUARD = 1.e-6


class Domain:
    """Triangular map. Independent peaks, four ordered regional fractions and a raw pivot."""
    def __init__(self, design, *, expansion=0, **kwargs):
        self.base = np.asarray(design.layout)
        gap = spec.MIN_TONE_GAP
        limits = np.array(ok_model.neutral(jnp.array(list(spec.SOURCE_LIMITS.values())), design.space))
        limits[1, 1] = min(limits[1, 1], 100. - gap)
        limits[2, 0] = max(limits[2, 0], 100. + gap)
        scale = 2.**expansion
        high = float(ok_model.neutral(10000. * scale, design.space))
        self.bounds = [*limits, (gap, 100. - 3.*gap), (2.*gap, 100. - 2.*gap),
                       (3.*gap, 100. - gap), (100. + gap, high), (1. / scale, 160. * scale),
                       (.02 / scale, 1.28 * scale), (0., .7), (.05, .75), (.10, .8), (.2, .9),
                       (110., high)]
        self.order = (0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 9, 10, 12, 13)
        self.lower = {1: (0, gap), 4: (3, gap), 5: (4, gap), 10: (9, .05), 12: (11, .10)}
        self.upper = {9: (11, .10), 10: (11, .05)}

    def interval(self, i, v):
        lo, hi = self.bounds[i]
        left = right = None
        if i in self.lower:
            k, gap = self.lower[i]
            if v[k] + gap >= lo:
                lo, left = v[k] + gap, k
        if i in self.upper:
            right, gap = self.upper[i]
            hi = v[right] - gap
        return lo, hi, left, right

    def unit(self):
        units = np.zeros(14)
        for i in self.order:
            lo, hi, _, _ = self.interval(i, self.base)
            if hi > lo + 1.e-14:
                if i == 8:
                    units[i] = np.log(self.base[i] / lo) / np.log(hi / lo)
                else:
                    units[i] = (self.base[i] - lo) / (hi - lo)
        return np.clip(units, 0., 1.)

    def valid(self, v):
        if np.shape(v) != (14,) or not np.isfinite(v).all():
            return False
        for i in self.order:
            lo, hi, _, _ = self.interval(i, v)
            if not lo - 1.e-9 <= v[i] <= hi + 1.e-9:
                return False
        return True

    def unpack(self, units):
        values = np.zeros(14)
        jac = np.zeros((14, 14))
        for i in self.order:
            lo, hi, left, right = self.interval(i, values)
            t = units[i]
            if i == 8:
                values[i] = lo * (hi / lo)**t
                jac[i, i] = values[i] * np.log(hi / lo)
                continue
            values[i] = lo + (hi - lo) * t
            jac[i, i] = hi - lo
            if left is not None:
                jac[i] += (1. - t) * jac[left]
            if right is not None:
                jac[i] += t * jac[right]
        return values, jac


@dataclass(frozen=True)
class Layout:
    expansion: int

    def Domain(self, design, **options):
        return Domain(design, expansion=self.expansion)

    def updated(self, design, values):
        return ok_model.design(design.space, values)

    def boundaries(self, design, **options):
        domain = self.Domain(design)
        if not domain.valid(domain.base):
            raise ValueError("Invalid landmark placement")
        return [NAMES[i] + (" minimum" if u < .5 else " maximum")
                for i, u in enumerate(domain.unit()) if min(u, 1. - u) <= GUARD]


def seed(d, index, expansion):
    if index == 0:
        return d
    domain = Domain(d, expansion=expansion)
    sample = qmc.Sobol(14, scramble=True, seed=944).random_base2(2)[index]
    fraction = .125 if index < 3 else .4
    return ok_model.design(d.space, domain.unpack((1. - fraction) * domain.unit() + fraction * sample)[0])


def coordinates(z, layout, samples, mode, design, backend):
    # Placement starts from the exported AP1 fit, with Linear confined to
    # recoverable controls. Grid positions enter as traced values, never static.
    unit = f9_place._destinations(z)
    theta = pg01_solver.physical(unit, design.mask(mode), design, evaluator=ok_model)
    xyz = ok_train.predict(theta, samples[:, :3], mode, design, layout)
    return ok_train.normalized(ok_train.features(xyz), samples[0, 3:])


@jax.jit
def _pullback(z, gradient):
    return jax.vjp(f9_place._destinations, z)[1](gradient)[0]


def travel(d, weight):
    cost = pg01_solver.reserve(d, weight)
    restore = jax.jit(f9_place._destinations)

    def evaluate(z):
        value, grad = cost.penalty(np.asarray(restore(z)))
        return value, np.asarray(_pullback(z, grad))

    return evaluate


def place(args):
    workers = run.pin(args.seed, 4)
    d = ok_model.design(args.space)
    rows, inputs, penalties = [], [], []
    for path, mode, result in args.input:
        (scene, target, mass), mse, info = ok_train.training(args.chart, Path(path), args.profile, mode)
        fit = run.read(Path(result))
        if (fit["provenance"] != ok_train.stamp(d, info, mse, False, args.study)
                or [r["fit_steps"] for r in fit["results"]] != fit["provenance"]["budgets"]):
            raise ValueError("Incompatible placement input")
        winner = fit["results"][-1]
        ok_train.check_settings(d, mode, winner)
        # joint() averages nine row objectives. Normalize to 1/2 per group.
        factor = 9. / (4. if mode == "xyz" else 14.)
        inputs.append(info)
        samples = np.column_stack((scene, np.broadcast_to(mse, scene.shape)))
        rows.append((mode, winner["fit"]["unit"], (samples, target, mass), 1. / factor))
        penalties.append(travel(d, factor * b22_fit.TRAVEL_WEIGHT * winner["pilot"]["loss"]))
    if len({i["grade"] for i in inputs}) != 9 or sorted(r[0] for r in rows) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected exactly two open and seven display training grades")

    trials = []
    steps = ok_train.budgets(args.study, d.space)[-1]
    for expansion in range(5):
        start = seed(d, args.seed, expansion)
        placed, info = f9_place.joint(
            rows, start, steps, workers=workers, program=d, layout_module=Layout(expansion),
            widths=(6, 9), penalties=penalties, loss_fn=partial(f9_place._loss, coordinates=coordinates),
            curvature_fn=partial(f9_place._curvature, coordinates=coordinates))
        artificial = [s for s in info["boundaries"] if s in (
            "Toning Highlights maximum", "Black endpoint minimum", "Black endpoint maximum",
            "Raw saturation pivot minimum", "Raw saturation pivot maximum", "Regional peak maximum")]
        trials.append(dict(expansion=expansion, layout=placed.layout, initial=start.layout,
                           artificial=artificial, **info))
        if not artificial:
            break
    return dict(format=args.study, space=d.space, inputs=inputs, seed=args.seed, trials=trials)


def collect(space, trials, study=ok_train.FORMAT):
    ok_train.budgets(study, space)
    if (sorted(t["seed"] for t in trials) != list(range(4)) or any(
            t["inputs"] != trials[0]["inputs"] or t["space"] != space or t["format"] != study
            for t in trials)):
        raise ValueError("Inconsistent placement trials")
    best = min(trials, key=lambda t: (t["trials"][-1]["ratio"], t["seed"]))
    winner = best["trials"][-1]
    if winner["artificial"]:
        raise ValueError(f"Expand landmark search further for {space}: {winner['artificial']}")
    return dict(format=study, space=space, inputs=best["inputs"], seed=best["seed"],
                best=winner, seeds=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    ok_train.study_options(p)
    p.add_argument("--input", nargs=3, action="append")
    p.add_argument("--trial", type=Path, action="append")
    p.add_argument("--seed", choices=range(4), type=int)
    for key in ("chart", "profile", "output-dir"):
        p.add_argument("--" + key, type=Path, required=key == "output-dir")
    args = p.parse_args()
    run.save(args.output_dir, collect(args.space, list(map(run.read, args.trial)), args.study)
             if args.trial else place(args))


if __name__ == "__main__":
    main()
