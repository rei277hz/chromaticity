"""Training-only placement with either fourteen free coordinates or three exact peaks."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, f9_place, jmh_train, ok_model, ok_place, ok_train

STEPS = 300
SEEDS = 4
FIXED = np.array([i for i in range(14) if i not in jmh_train.PEAKS])
ARTIFICIAL = frozenset(("Toning Highlights maximum", "Black endpoint minimum", "Black endpoint maximum",
                        "Raw saturation pivot minimum", "Raw saturation pivot maximum", "Regional peak maximum"))


def pin_peaks(layout):
    values = np.array(layout, dtype=float)
    values[list(jmh_train.PEAKS)] = float(ok_model.neutral(1000., "jmh"))
    return values


class Fixed:
    """Project independent peaks out of the host Jacobian, retaining all 14 traced knots."""
    def __init__(self, inner):
        self.inner = inner
        self.base = pin_peaks(inner.base)

    def unit(self):
        return self.inner.unit()[FIXED]

    def valid(self, values):
        return self.inner.valid(values) and np.array_equal(values, pin_peaks(values))

    def unpack(self, x):
        units = self.inner.unit()
        units[FIXED] = x
        values, jac = self.inner.unpack(units)
        values[list(jmh_train.PEAKS)] = self.base[list(jmh_train.PEAKS)]
        return values, jac[:, FIXED]


class Layout:
    def __init__(self, expansion, fixed):
        self.layout = ok_place.Layout(expansion)
        self.fixed = fixed

    def Domain(self, d, **options):
        inner = self.layout.Domain(d)
        return Fixed(inner) if self.fixed else inner

    def updated(self, d, v):
        return self.layout.updated(d, v)

    def boundaries(self, d, **options):
        return self.layout.boundaries(d)


def smooth(values):
    """Favor an extra fine tick of room above the ramp floors, without moving the floors."""
    widths = np.diff(np.r_[values[9:13], 1.])
    short = np.minimum(widths - [.075, .075, .125, .125], 0.)
    grad = np.zeros(14)
    grad[9:13] = np.r_[0., short[:3]] - short
    return float(.5 * (short @ short)), grad


def training(args):
    d = ok_model.design("jmh")
    rows, inputs, penalties = [], [], []
    for path, mode in args.input:
        path = Path(path)
        (scene, target, mass), mse, info = ok_train.training(args.chart, path, args.profile, mode)
        data = run.read(args.initial / (path.stem + ".json"))
        if data["provenance"] != ok_train.stamp(d, info, mse, False, ok_train.REFITS):
            raise ValueError("Unmatched placement seed")
        fit, = data["results"]
        ok_train.check_settings(d, mode, fit)
        inputs.append(info)
        factor = 9. / (4. if mode == "xyz" else 14.)
        samples = np.column_stack((scene, np.broadcast_to(mse, scene.shape)))
        rows.append((mode, fit["fit"]["unit"], (samples, target, mass), 1. / factor))
        penalties.append(ok_place.travel(d, factor * b22_fit.TRAVEL_WEIGHT * fit["pilot"]["loss"]))
    if (len({i["grade"] for i in inputs}) != 9 or sorted(r[0] for r in rows) != ["aces"] * 7 + ["xyz"] * 2
            or any(i["photo_count"] != 100 or i["corpus_sha256"] != inputs[0]["corpus_sha256"] for i in inputs)):
        raise ValueError("Expected the matched nine grades and 100-scene profile")
    return rows, inputs, penalties


def joint(rows, start, steps, workers, penalties, layout, **options):
    return f9_place.joint(
        rows, start, steps, workers=workers, program=ok_model.design("jmh"), layout_module=layout,
        widths=(6, 9), penalties=penalties, loss_fn=partial(f9_place._loss, coordinates=ok_place.coordinates),
        curvature_fn=partial(f9_place._curvature, coordinates=ok_place.coordinates), **options)


def place(key, index, expansion, data, workers):
    rows, inputs, penalties = data
    d = ok_model.design("jmh")
    start = ok_place.seed(d, index, expansion)
    if key == "fixed":
        start = ok_model.design("jmh", pin_peaks(start.layout))
    layout = Layout(expansion, key == "fixed")
    placed, info = joint(rows, start, STEPS, workers, penalties, layout, regularizer=smooth)
    cost, _ = smooth(np.asarray(placed.layout))
    hits = sorted(ARTIFICIAL.intersection(info["boundaries"]))
    return dict(format=jmh_train.FORMAT, id=key, inputs=inputs, expansion=expansion, seed=index,
                layout=placed.layout, initial=start.layout, artificial=hits, spacing_cost=cost,
                objective=info["ratio"] + cost, **info)


def select(key, seeds, retry):
    history = []
    for expansion in range(5):
        if (sorted(t["seed"] for t in seeds) != list(range(SEEDS)) or any(
                t["expansion"] != expansion or t["format"] != jmh_train.FORMAT or t["id"] != key
                or t["inputs"] != seeds[0]["inputs"] or not np.isfinite(t["objective"])
                for t in seeds)):
            raise ValueError("Inconsistent placement records")
        if not any(t["artificial"] for t in seeds):
            winner = min(seeds, key=lambda t: (t["objective"], t["seed"]))
            return dict(format=jmh_train.FORMAT, id=key, expansion=expansion, seed=winner["seed"],
                        best=winner, seeds=seeds, history=history, inputs=winner["inputs"])
        history.append(seeds)
        if expansion < 4:
            seeds = retry(expansion + 1)
    raise ValueError("Unresolved JMh search boundary after four expansions")


def options(p):
    for key in ("output-dir", "chart", "profile", "initial"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--input", nargs=2, action="append", required=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--id", choices=("free", "fixed"), required=True)
    p.add_argument("--seed", type=int, choices=range(SEEDS))
    p.add_argument("--trial", type=Path, action="append")
    args = p.parse_args()
    workers = run.pin(args.seed or 0, SEEDS)
    if args.trial:
        def retry(expansion):
            data = training(args)
            return [place(args.id, i, expansion, data, workers) for i in range(SEEDS)]

        result = select(args.id, list(map(run.read, args.trial)), retry)
    else:
        result = place(args.id, args.seed, 0, training(args), workers)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
