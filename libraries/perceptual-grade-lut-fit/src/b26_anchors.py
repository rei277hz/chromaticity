"""Fit the fixed B26 highlight and Toning comparisons using training pixels alone."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b13_fit, b22_fit, b25_fit, b26_anchor_model as engine
from . import b26_frozen, b26_model, b26_place, b26_view, control_landmarks
from .b26_round_fit import BUDGET


SCREEN = (2, 100)
WHITE = 203.
SOURCE = "B26-003"
LOWS = (-4.5, -4.25, -4.)
PEAKS = (WHITE * 2.**.5, WHITE * 2., WHITE * 2.**1.5, WHITE * 4., 1000., 1000., 1000., 1000.)
FIXED = (0, 1, 2, 15, 16, 17, 21, 22, 23)


def layouts(reference):
    if reference["selected"] != SOURCE or reference["view"] != engine.VIEW:
        raise ValueError("Expected the accepted OpenDRT B26-003 placement")
    row = reference["models"][SOURCE]
    original = b26_model.Design.read(row["design"])
    frozen = b26_frozen.design()
    if (replace(original, locations=frozen.locations, regional_peak=frozen.regional_peak) != frozen
            or not np.allclose([*original.locations, original.regional_peak],
                               [*frozen.locations, frozen.regional_peak], rtol=0., atol=1.e-11)
            or row["inputs"] != reference["inputs"] or tuple(row["budget"]) != BUDGET):
        raise ValueError("Frozen B26-003 no longer matches the original fits")
    entries = []
    for group, peak in enumerate(PEAKS):
        dual = group >= 6
        high = 1000. if group in (5, 7) else WHITE * 2.**2.5
        for low in LOWS:
            knots = list(original.locations)
            knots[3] = float(control_landmarks.neutral(WHITE * 2.**low))
            knots[7] = float(control_landmarks.neutral(PEAKS[0] if dual else peak))
            knots[8] = float(control_landmarks.neutral(high))
            d = replace(original, locations=tuple(knots))
            if dual:
                d = engine.dual_design(d)
            if b26_place.Domain(d).hits():
                raise ValueError("An anchor touches a placement boundary")
            label = (f'Tone {"287.09 + " if dual else ""}{peak:.2f} nits, '
                     f'Toning {high:.2f} nits, Low {low:g} EV')
            entries.append(dict(index=len(entries), label=label, legal=True, design=d.fields(),
                                tone_nits=peak, toning_nits=high, low_ev=low, dual=dual))
    if entries[1]["design"] != row["design"]:
        raise ValueError("Changed the matched B26-003 control case")
    return dict(next=entries, view=engine.VIEW, inputs=row["inputs"], base=1, expanded=[])


def design(entry):
    cls = engine.Design if entry["dual"] else b26_model.Design
    d = cls.read(entry["design"])
    if not entry["legal"] or d.law != "precision" or b26_place.Domain(d).hits():
        raise ValueError("Invalid B26 anchor layout")
    return d


def starts(d, mode, budget):
    return list(b25_fit.starts(d, mode))[:budget[0]]


def fit(args):
    bank = run.read(args.layouts)
    if args.index >= len(bank["next"]):
        return dict(unused=True)
    entry = bank["next"][args.index]
    d = design(entry)
    budget = BUDGET if args.long else SCREEN
    workers = run.pin(args.lane, args.lanes)
    modes, data = set(), {}
    for path, mode, pilot in args.input:
        path = Path(path)
        rows, reference, info = b26_view.training(args.chart, path, args.profile, mode, Path(pilot))
        scale = reference["pilot"]["loss"]
        if (info not in bank["inputs"] or info["photo_count"] != 100 or not 0. < scale < np.inf
                or (mode == "xyz" and reference.get("view") is not None)):
            raise ValueError("Changed chart, profile or pilot")
        modes.add(mode)
        data[path.stem] = (rows, scale)
    mode, = modes
    if (len(data) != len(args.input) or bank["view"] != engine.VIEW
            or d.mask(mode).sum() != 60 + int(entry["dual"]) + 3 * (mode == "aces")
            or not np.allclose(engine.decode(d.origin, d.mask(mode), d), d.reset, rtol=0., atol=1.e-10)):
        raise ValueError("Invalid matched Grade or non-neutral reset")
    result = b10_fit.solve(d, mode, data, workers, budget, b22_fit.TRAVEL_WEIGHT,
                           lambda *_: starts(d, mode, budget), backend_factory=engine.Backend,
                           reserve_factory=b13_fit.grade_reserve)
    return dict(index=entry["index"], view=engine.VIEW, design=d.fields(), budget=budget, mode=mode,
                fits=result, inputs=[r for r in bank["inputs"] if r["grade"] in data])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", type=Path)
    source.add_argument("--layouts", type=Path)
    for key in ("chart", "profile", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    for key in ("index", "lane", "lanes"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--input", action="append", nargs=3)
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    run.save(args.output_dir, layouts(run.read(args.reference)) if args.reference else fit(args))


if __name__ == "__main__":
    main()
