"""Matched B07 placements, using no holdout or validation pixels."""
import argparse
from dataclasses import replace
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, alt_tone, b01_place, b06_model, b07_audit, b07_model as model
from . import f9_place, f9_search


def initial(prior):
    """Two controls for comparison and 38 redesigns, with distinct geometry starts."""
    yield prior
    yield replace(prior, shadow_id="off")
    for beta in (2., 4.):
        yield replace(prior, shadow_id="adaptive", beta=beta)
    starts = dict(
        local=((1., .14), (.75, .32), (1., .6), (1., .22)),
        detail=((.27, 1.), (.5, 1.), (.33, .85), (.55, .8)),
        split=((.5, .3), (.5, .55), (.33, .4), (.65, .55)),
        double=((.38, .5, .45), (.55, .55, .5), (.44, .55, .5), (.33, .45, .5)),
        brightness=((.28, .95), (.5, 1.), (.33, 1.), (.55, .85)),
    )
    for law, seeds in starts.items():
        for smooth in ([False] if law == "brightness" else [False, True]):
            for i, (beta, values) in enumerate(zip((0., 0., 2., 4.), seeds, strict=True)):
                yield replace(prior, shadow_id=law, geometry_values=values, smooth=smooth, beta=beta, seed=i)


def reference(archive, chart):
    if (archive["chart"] != chart or tuple(archive["budget"]) != model.BUDGET or
            archive["best"] != b06_model.Design().key):
        raise ValueError("B07 needs the matched B06 winner")
    base = b06_model.Design.read(archive["models"][archive["best"]]["effective_design"])
    return model.Design(locations=base.locations, saturation=base.saturation)


def solve(design, workers):
    return partial(f9_place.joint, program=design, workers=workers, expanded=True, layout_module=model,
                   curvature_fn=partial(f9_place._curvature, backend=model),
                   loss_fn=partial(f9_place._loss, backend=model))


def warm(design, mode, unit):
    z = np.array(unit, dtype=float)
    z[alt_tone.SHADOW] = z[-1] = .5
    return np.where(design.mask(mode), z, design.origin)


def screen(rows, design, units, workers):
    sampled = f9_place.sample_rows(rows, 1024)
    z = [warm(design, r[0], u) for r, u in zip(rows, units, strict=True)]
    fit = solve(design, workers)
    placed, info = fit(f9_search.start_rows(sampled, z), design, 30)
    fitted = info.pop("units")
    info.pop("scales")
    _, full = fit(f9_search.start_rows(rows, fitted), placed, 0, fixed=True)
    return dict(code=placed.key, design=placed.fields(), initial=design.fields(), units=fitted,
                sample=info, ratio=full["ratio"], ratios=full["ratios"], boundaries=info["boundaries"],
                limits=b07_audit.screen(placed, rows, fitted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "calibration", "archive", "proposals", "finalists"):
        parser.add_argument("--" + key, type=Path, required=key in ("output-dir", "chart", "calibration"))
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
        if finalists["chart"] != chart or start["code"] != d.key:
            raise ValueError("Incorrect B07 placement seed")
        placed, info = solve(d, workers)(f9_search.start_rows(rows, start["units"]), d, 40)
        units = info.pop("units")
        info.pop("scales")
        result = dict(code=d.key, design=placed.fields(), limits=b07_audit.screen(placed, rows, units), **info)
    else:
        archive = run.read(args.archive)
        prior = reference(archive, chart)
        if args.proposals:
            proposals = run.read(args.proposals)
            if proposals["chart"] != chart:
                raise ValueError("Changed B07 training chart")
            d = model.Design.read(proposals["designs"][args.index])
        else:
            d = list(initial(prior))[args.index]
        units = [archive["targets"][Path(p).stem]["orders"][archive["best"]][w]["unit"]
                 for p, _, _ in args.input for w in run.OBJECTIVES]
        result = screen(rows, d, units, workers)
    run.save(args.output_dir, dict(chart=chart, **result))


if __name__ == "__main__":
    main()
