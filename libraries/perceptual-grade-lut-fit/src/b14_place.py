"""Fit only the two remaining Tone destinations on the B13 training data."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b12_model, b13_place, b14_model as model, control_toning, f9_place
from .f9_layout import Domain as Layout, updated


class Domain(Layout):
    def __init__(self, design, **kwargs):
        super().__init__(design, **kwargs)
        self.active = model.TARGETS
        self.index = {i: k for k, i in enumerate(self.active)}
        # The legacy layout vector still has a Shadows slot, but no edge
        # from that slot may constrain the Midtones destination.
        self.edges = tuple(edge for edge in self.edges if edge[0] != 0)


def boundaries(design, **kwargs):
    return Domain(design, **kwargs).hits()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    args = parser.parse_args()
    workers = run.pin(0, 4)
    training = b13_place.training(args)
    source = training[0][2]
    base = b12_model.Design.read(source["design"])
    design = model.Design(**base.fields())
    rows = []
    for _, weight, fit, data in training:
        winner, mode = fit["winners"][weight], fit["mode"]
        unit = np.asarray(winner["unit"])
        # Carry over the physical Midtones and Highlights. The old unit
        # coordinate for Midtones was conditional on Input Shadows.
        inputs = np.asarray(b12_model.decode(unit, base.mask(mode), base))[9:12]
        unit[9:12] = design.input_units(np.log2(inputs / design.reset[9:12]))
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
