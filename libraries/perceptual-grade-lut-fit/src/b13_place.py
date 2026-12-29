"""Training-only three-destination placement for the B13 Blender preview."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b12_model, b13_model as model, control_toning, f9_layout, f9_place, xyz
from .f9_layout import updated


class Domain(f9_layout.Domain):
    def __init__(self, design, **kwargs):
        super().__init__(design, **kwargs)
        self.active = model.TARGETS
        self.index = {i: k for k, i in enumerate(self.active)}


def boundaries(design, **kwargs):
    return Domain(design, **kwargs).hits()


def training(args):
    source = xyz.load_chart(args.chart)
    rows = []
    for path, mode, profile in args.input:
        name = Path(path).stem
        fit = run.read(args.archive / (name + ".json"))
        if ((fit["code"], fit["chart"], fit["grade"], fit["mode"]) != ("B12-001", source.digest, name, mode)
                or (rows and fit["design"] != rows[0][2]["design"])):
            raise ValueError("Mismatched B12 training data")
        data = run.inputs(source, Path(path), mode, Path(profile))[-1]
        for weight in run.OBJECTIVES:
            rows.append((name, weight, fit, data[weight]))
    if len(set((name, w) for name, w, *_ in rows)) != 18:
        raise ValueError("Expected 18 distinct training objectives")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--variant", choices=model.FAMILIES, required=True)
    args = parser.parse_args()
    workers = run.pin(list(model.FAMILIES).index(args.variant), 4)
    training_rows = training(args)
    source = training_rows[0][2]
    base = b12_model.Design.read(source["design"])
    design = model.Design(variant=args.variant, **base.fields())
    rows = []
    for _, weight, fit, data in training_rows:
        winner = fit["winners"][weight]
        unit = np.asarray(winner["unit"])
        mode = fit["mode"]
        unit[model.OUTPUT] = design.origin[model.OUTPUT]
        if mode == "aces":
            unit[model.OUTPUT[0]] = .5
        rows.append((mode, unit, data, winner["normalizer"]))
    placed, info = f9_place.joint(
        rows, design, 40, workers=workers, program=design, expanded=True,
        layout_module=sys.modules[__name__], loss_fn=partial(f9_place._loss, backend=model),
        curvature_fn=partial(f9_place._curvature, backend=model))
    info.pop("scales")
    info.pop("units")
    target = np.asarray(placed.locations)[list(model.TARGETS)]
    run.save(args.output_dir, dict(code=design.key, variant=design.variant, design=placed.fields(),
                                   chart=source["chart"], tone_j=target.tolist(),
                                   nits=control_toning.nits(target).tolist(), placement=info))


if __name__ == "__main__":
    main()
