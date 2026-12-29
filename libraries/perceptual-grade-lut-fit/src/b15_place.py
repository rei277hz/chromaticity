"""Fit independent Low Midtones, Midtones, Highlights and optional fixed Shadows."""
import argparse
from dataclasses import replace
from functools import partial
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_knots, alt_order_run as run, b12_model, b13_place, b15_model as model
from . import control_landmarks, control_toning, f9_layout, f9_place, tone


WHITE = tone.INPUT_WHITE_NITS
SEED = WHITE * np.exp2([-4., -1.6, .65])
LOW_RANGE = (WHITE / 64., tone.UPPER[0])
SHADOW_RANGE = (tone.LOWER[0], WHITE / 128.)


class Domain(f9_layout.Domain):
    def __init__(self, design, **kwargs):
        super().__init__(design, **kwargs)
        self.active = model.TARGETS
        self.lo[0], self.hi[0] = control_landmarks.neutral(LOW_RANGE)
        if design.shadow_j is not None:
            # The placement backend uses the first F9 shape slot for
            # this independent coordinate. No Toning shape is changed.
            self.active += (11,)
            self.base[11] = design.shadow_j
            self.lo[11], self.hi[11] = control_landmarks.neutral(SHADOW_RANGE)
        self.index = {i: k for k, i in enumerate(self.active)}


def updated(design, values):
    return replace(design, locations=tuple(values[:11]),
                   shadow_j=float(values[11]) if design.shadow_j is not None else None)


def boundaries(design, **kwargs):
    names = {"tone_shadows": "tone_low_midtones", "toning_exponent": "tone_fixed_shadows"}
    return [names.get(key, key) for key in Domain(design, **kwargs).hits()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "archive", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--variant", choices=("T15", "T16", "T17"), required=True)
    args = parser.parse_args()
    workers = run.pin(model.FAMILIES.index(args.variant), 4)
    training = b13_place.training(args)
    source = training[0][2]
    base = b12_model.Design.read(source["design"])
    start = base.fields()
    target = control_landmarks.neutral(SEED)
    for i, level in zip(model.TARGETS, target, strict=True):
        start["locations"][i] = float(level)
    shadow = float(control_landmarks.neutral(WHITE / 256.)) if args.variant == "T16" else None
    design = model.Design(variant=args.variant, shadow_j=shadow, **start)
    rows = []
    for _, weight, fit, data in training:
        winner, mode = fit["winners"][weight], fit["mode"]
        unit = np.asarray(winner["unit"])
        # Read off the old training curve at the three new destinations.
        # Its tiny Shadows source would be a poor Low Midtones starting point.
        theta = b12_model.decode(unit, base.mask(mode), base)
        curve = base.tone_curve.prepare(theta, alt_order_knots.knots(base.locations)[0], base)
        inputs = control_toning.nits(base.tone_curve.remap(target, curve, inverse=True))
        unit[9:12] = design.input_units(np.log2(inputs / SEED))
        unit[model.OUTPUT] = design.origin[model.OUTPUT]
        if mode == "aces":
            unit[model.OUTPUT[0]] = .5
        rows.append((mode, unit, data, winner["normalizer"]))
    placed, info = f9_place.joint(
        rows, design, 40, workers=workers, program=design, expanded=True,
        layout_module=sys.modules[__name__], loss_fn=partial(f9_place._loss, backend=model.Placement),
        curvature_fn=partial(f9_place._curvature, backend=model.Placement))
    info.pop("scales")
    info.pop("units")
    target = np.asarray(placed.locations)[list(model.TARGETS)]
    shadow_nits = None if shadow is None else float(control_toning.nits(placed.shadow_j))
    run.save(args.output_dir, dict(code=placed.key, variant=placed.variant, design=placed.fields(),
                                   chart=source["chart"], tone_j=target.tolist(), shadow_j=placed.shadow_j,
                                   nits=control_toning.nits(target).tolist(), shadow_nits=shadow_nits,
                                   placement=info))


if __name__ == "__main__":
    main()
