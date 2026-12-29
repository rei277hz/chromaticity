"""B08 matched training screens and full-data refinements."""
import argparse
from dataclasses import replace
from functools import partial
from itertools import product
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_place, b07_model, b08_layout as layout, b08_model as model
from . import control_landmarks, f9_place, f9_search, tone


PARENT = "B07-S3-smooth-b4-03"
COUNT = 72
FINALISTS = 12


def reference(archive, chart):
    if (archive["chart"] != chart or archive["best"] != PARENT
            or tuple(archive["budget"]) != model.budget(2)):
        raise ValueError("B08 requires the frozen continuous S3 winner")
    d = b07_model.Design.read(archive["models"][PARENT]["effective_design"])
    if d.key != PARENT:
        raise ValueError("B07 winner changed")
    return model.Design(**d.fields())


def initial(prior):
    # The same three starts test both conditional coordinate orders.
    for i, heights in enumerate((prior.saturation, (.12, .4, .6, .81, .94), (.18, .43, .57, .735, .9))):
        for reverse in (False, True):
            yield replace(prior, seed=i, reverse=reverse, saturation=heights)
    for ending, crossover in product(("peak", "plateau"), (False, True)):
        end = 1. if ending == "peak" else .93

        def start(odds, *, centered=False, full=True, room=2.5, beta=4.):
            c = .59
            heights = (.13, .44, c, c + (.5 if centered else .64) * (end - c), end)
            loc = list(prior.locations)
            loc[0] = control_landmarks.neutral(tone.LOWER[0] * 2.**room)
            return replace(prior, locations=tuple(loc), saturation=heights, ending=ending, centered=centered,
                           full_span=full, odds=odds, crossover=crossover, room=room, beta=beta, seed=0,
                           geometry_values=(prior.geometry_values[0], 1. if full else .82))

        for odds in product((False, True), repeat=2):
            yield start(odds)
            yield start(odds, centered=True)
            yield start(odds, full=False)
            if odds[0] == odds[1]:
                yield start(odds, room=3.5)
        for beta in ((0., 2., 6.) if not crossover else (2., 6.)):
            yield start((False, False), beta=beta)


def solver(design, workers):
    return partial(f9_place.joint, program=design, workers=workers, expanded=True, layout_module=layout,
                   curvature_fn=partial(f9_place._curvature, backend=model),
                   loss_fn=partial(f9_place._loss, backend=model),
                   regularizer=None if design.ending == "legacy" else partial(layout.regularizer, design))


def proxy(design, units):
    z = np.asarray(units)
    region = z[:, list(design.regional_indices)]
    v = np.broadcast_to(design.saturation, (len(z), 5)).copy()
    if design.crossover:
        a, b, c, d, e = design.saturation
        delta = (2. * z[:, -1] - 1.) * float(model.crossover_span(design.saturation))
        v[:, 1] += delta * (b - a) / (c - a)
        v[:, 2] += delta
        v[:, 3] += delta * (e - d) / (e - c)
    distance = np.minimum(region, 1. - region)
    if design.crossover:
        distance[np.max(np.abs(region[:, :2] - .5), axis=1) <= 1.e-12, -1] = .5
    return dict(exact=int(np.sum(distance <= 1.e-6)), near=int(np.sum(distance <= .05)),
                curvature=float(layout.peaks(v).max()), headroom=float(layout.headroom(design.locations[0])),
                penalty=float(layout.costs(design, layout.Domain(design, expanded=True).base)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "calibration", "archive", "finalists"):
        parser.add_argument("--" + key, type=Path, required=key in ("chart", "output-dir", "calibration"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.index, args.lanes)
    rows = b01_place.training(args)
    chart = run.read(args.calibration)["chart"]
    if args.finalists:
        finalists = run.read(args.finalists)
        start = finalists["selected"][args.index]
        d = model.Design.read(start["design"])
        if finalists["chart"] != chart or d.key != start["code"]:
            raise ValueError("Mismatched B08 seed")
        placed, info = solver(d, workers)(f9_search.start_rows(rows, start["units"]), d, 40)
        z = info.pop("units")
        info.pop("scales")
        record = dict(code=d.key, design=placed.fields(), proxy=proxy(placed, z), **info)
    else:
        archive = run.read(args.archive)
        prior = reference(archive, chart)
        d = list(initial(prior))[args.index]
        units = [d.transport(archive["targets"][Path(p).stem]["orders"][PARENT][w]["unit"], mode)
                 for p, mode, _ in args.input for w in run.OBJECTIVES]
        fit = solver(d, workers)
        placed, info = fit(f9_search.start_rows(f9_place.sample_rows(rows), units), d, 30)
        z = info.pop("units")
        info.pop("scales")
        _, full = fit(f9_search.start_rows(rows, z), placed, 0, fixed=True)
        record = dict(code=d.key, initial=d.fields(), design=placed.fields(), units=z, sample=info,
                      proxy=proxy(placed, z), ratio=full["ratio"], ratios=full["ratios"],
                      boundaries=info["boundaries"])
    run.save(args.output_dir, dict(chart=chart, **record))


if __name__ == "__main__":
    main()
