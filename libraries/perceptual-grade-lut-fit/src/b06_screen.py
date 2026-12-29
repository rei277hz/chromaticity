"""Matched, continuous training placements for the B06 control study."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_place, b05_layout, b05_model, b06_audit, b06_model as model
from . import f9_place, f9_search

BASE = ("base",) * 3
SINGLES = [BASE] + [BASE[:i] + (k,) + BASE[i + 1:]
                    for i, options in enumerate((model.TONES, model.REGIONAL_LIMITS, model.APPEARANCES))
                    for k in options if k != "base"]
GROUPS = [[s for s in SINGLES if s == BASE or s[1].startswith("h")]] + [
    [s] for s in SINGLES if s != BASE and not s[1].startswith("h")]


class Domain(b05_layout.Domain):
    def __init__(self, design, **kwargs):
        super().__init__(design, **kwargs)
        if design.appearance_id == "pivot":
            # Its shared value is just the per-grade slider's reset position.
            self.inner.active = tuple(i for i in self.inner.active if i != 10)
            self.inner.index = {i: k for k, i in enumerate(self.inner.active)}


def boundaries(design, **kwargs):
    return b05_layout.boundaries(design, **kwargs)


updated = b05_layout.updated


def initial(prior, spec):
    t, r, a = spec
    heights = list(prior.saturation)
    if r.startswith("h"):
        floor = int(r[1:]) / 100.
        heights[-2] = min(heights[-2], heights[-1] - floor)
    return model.Design(tone_id=t, regional_id=r, appearance_id=a, locations=prior.locations,
                        saturation=tuple(heights))


def solver(program, workers):
    import sys
    return partial(f9_place.joint, program=program, workers=workers, expanded=True,
                   layout_module=sys.modules[__name__],
                   curvature_fn=partial(f9_place._curvature, backend=model),
                   loss_fn=partial(f9_place._loss, backend=model))


def pressure(design, rows, units):
    records = []
    for mode in ("xyz", "aces"):
        batch = np.array([z for z, row in zip(units, rows, strict=True) if row[0] == mode])
        thetas = np.asarray(b06_audit._decode(design, mode, batch))
        records.extend(dict(controls=b06_audit._controls(design, mode, z, theta))
                       for z, theta in zip(batch, thetas, strict=True))
    return b06_audit._group(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "output-dir", "calibration", "archive", "cross", "finalists"):
        parser.add_argument("--" + key, type=Path, required=key in ("output-dir", "chart", "calibration"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.index, model.LANES if args.finalists else 20 if args.cross else len(GROUPS))
    rows = b01_place.training(args)
    chart = run.read(args.calibration)["chart"]
    if args.finalists:
        finalists = run.read(args.finalists)
        start = finalists["selected"][args.index]
        design = model.Design.read(start["design"])
        if finalists["chart"] != chart or start["code"] != design.key:
            raise ValueError("Invalid B06 refinement seed")
        placed, info = solver(design, workers)(f9_search.start_rows(rows, start["units"]), design, 40)
        info.pop("scales")
        info.pop("units")
        run.save(args.output_dir, dict(chart=chart, code=placed.key, design=placed.fields(), **info))
        return
    archive = run.read(args.archive)
    code = archive["best"]
    prior = b05_model.Design.read(archive["models"][code]["effective_design"])
    if archive["chart"] != chart or prior.geometry or prior.response != 2 or prior.spacing != 5:
        raise ValueError("Incorrect B05 reference")
    units = [archive["targets"][Path(path).stem]["orders"][code][w]["unit"]
             for path, _, _ in args.input for w in run.OBJECTIVES]
    specs = GROUPS[args.index] if not args.cross else [run.read(args.cross)["pending"][args.index]]
    sampled = f9_place.sample_rows(rows, 1024)
    solve = solver(initial(prior, specs[0]), workers)
    results = []
    for spec in specs:
        design = initial(prior, spec)
        warm = [design.transport(z, row[0]) for row, z in zip(rows, units, strict=True)]
        placed, info = solve(f9_search.start_rows(sampled, warm), design, 30)
        controls = info.pop("units")
        info.pop("scales")
        _, score = solve(f9_search.start_rows(rows, controls), placed, 0, fixed=True)
        results.append(dict(code=placed.key, design=placed.fields(), seed=code, spec=spec,
                            units=controls, sample=info, ratio=score["ratio"], ratios=score["ratios"],
                            limits=pressure(placed, rows, controls), boundaries=info["boundaries"]))
    run.save(args.output_dir, dict(chart=chart, results=results))


if __name__ == "__main__":
    main()
