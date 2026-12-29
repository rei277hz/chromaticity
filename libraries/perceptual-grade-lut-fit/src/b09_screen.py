"""B09 training-only ablations, combinations and full-row placement."""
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

from . import alt_order_run as run, b01_place, b08_screen, b09_layout as layout
from . import b09_model as model, f9_place, f9_search


FLOORS = (.01, .0025, .00125, .000625)
RANGES = ("linear-exposure", "highlights", "saturation", "slope", "warp-exposure",
          "density", "midpoint-hue", "midpoint-density", "protection", "limit")
REMOVALS = ("midpoint-hue", "midpoint-density", "fixed-knee", "fixed-density", "shared-threshold", "fixed-limit")
FIXED = 5
SINGLES = 46
COMBINED = 24
FINALISTS = 12


def singles(prior):
    base = model.Design(locations=prior.locations, geometry_values=prior.geometry_values,
                        saturation=(*prior.saturation[:3], .9, 1.), source_floor=.00125)
    rows = []

    def add(group, label, **options):
        d = replace(base, seed=len(rows), **options)
        rows.append(dict(group=group, label=label, design=d.fields(), code=d.key))

    for floor in FLOORS:
        add("floor", f"Original geometry · {floor:g} nit", source_floor=floor, ending="legacy",
            saturation=prior.saturation, fade=.05)
    add("minimal", "S3 · 10% fade · unchanged landmarks elsewhere")
    add("geometry", "Independent 10% fade")
    add("geometry", "Independent 12.5% fade", saturation=(*prior.saturation[:3], .875, 1.), fade=.125)
    add("geometry", "Centered highlight bend", saturation=(*prior.saturation[:3], .5 + prior.saturation[2] / 2., 1.),
        centered=True)
    for floor in (.0025, .000625):
        add("geometry", f"10% fade · {floor:g} nit", source_floor=floor)
    for beta in (0., 2., 6.):
        add("shadow", f"Compensation β{beta:g}", beta=beta)
    add("shadow", "Adjustable shadow width", full_span=False, geometry_values=(prior.geometry_values[0], .8))
    for k in product((0., .5, .75), repeat=2):
        if any(k):
            add("regional", f"Regional skew {k[0]:g} / {k[1]:g}", kappa=k)
    for a in ((.9, 1.2), (1.2, .9), (1.2, 1.2)):
        add("regional", f"Odds authority {a[0]:g} / {a[1]:g}", kappa=(.5, .5), authority=a)
    for key in RANGES:
        add("range", "Wider " + key, expanded_ranges=(key,))
    for key in REMOVALS:
        add("simpler", "Simplify " + key, simplified=(key,))
    for key in ("gain-low", "gain-high"):
        add("appearance", key, global_id=key)
    for key in ("rational", "root"):
        add("appearance", key + " compression", compression_id=key)
    add("simpler", "Remove both Warp midpoints", simplified=REMOVALS[:2])
    if len(rows) != SINGLES:
        raise ValueError("Incomplete B09 single-factor design set")
    return rows


def proxy(d, units, modes):
    z = np.asarray(units)
    active = np.array([d.mask(mode) for mode in modes])
    distance = np.minimum(z, 1. - z)
    active &= np.abs(z - d.origin) > 1.e-6
    return dict(exact=int(np.sum(active & (distance <= 1.e-6))),
                near=int(np.sum(active & (distance <= .05))),
                count=int(d.mask("aces").sum()), curvature=float(layout.peaks(d).max()),
                headroom=layout.headroom(d), width=d.saturation[-1] - d.saturation[-2])


def solve(rows, units, design, workers, steps, fixed):
    fit = partial(f9_place.joint, program=design, workers=workers, expanded=True, layout_module=layout,
                  curvature_fn=partial(f9_place._curvature, backend=model),
                  loss_fn=partial(f9_place._loss, backend=model),
                  regularizer=partial(layout.regularizer, design))
    data = f9_place.sample_rows(rows) if steps == 30 else rows
    placed, info = fit(f9_search.start_rows(data, units), design, steps, fixed=fixed)
    info.pop("scales")
    if steps == 30:
        _, full = fit(f9_search.start_rows(rows, info["units"]), placed, 0, fixed=True)
        info["sample_ratio"] = info["ratio"]
        info.update(ratio=full["ratio"], ratios=full["ratios"])
    return placed, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "calibration", "archive", "proposals", "finalists"):
        parser.add_argument("--" + key, type=Path, required=key in ("chart", "output-dir", "calibration"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.index, args.lanes)
    rows = b01_place.training(args)
    chart = run.read(args.calibration)["chart"]
    if args.finalists:
        chosen = run.read(args.finalists)
        if chosen["chart"] != chart:
            raise ValueError("Mismatched placement source")
        row = chosen["selected"][args.index]
        units = row["units"]
    else:
        archive = run.read(args.archive)
        prior = b08_screen.reference(archive, chart)
        if args.proposals:
            proposals = run.read(args.proposals)
            if proposals["chart"] != chart:
                raise ValueError("Mismatched combination source")
            row = proposals["next"][args.index]
        else:
            row = singles(prior)[args.index]
        design = model.Design.read(row["design"])
        units = [design.from_s3(archive["targets"][Path(p).stem]["orders"][b08_screen.PARENT][w]["unit"], mode, prior)
                 for p, mode, _ in args.input for w in run.OBJECTIVES]
    d = model.Design.read(row["design"])
    fixed = d.seed < FIXED
    placed, info = solve(rows, units, d, workers, 40 if args.finalists else 30, fixed)
    p = proxy(placed, info["units"], [r[0] for r in rows])
    run.save(args.output_dir, dict(chart=chart, group=row["group"], label=row["label"], initial=d.fields(),
                                   fixed=fixed, code=d.key, design=placed.fields(), proxy=p, **info))


if __name__ == "__main__":
    main()
