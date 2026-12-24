"""Learn shared landmarks, replay each grade and measure actual specialized arithmetic."""
import argparse
from dataclasses import replace
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax.numpy as jnp

from . import alt_order_place, alt_order_report, alt_order_run as run
from . import balance_checks, balance_fit, balance_model as model, warp_checks, warp_cost, warp_model
from . import warp_replay, xyz


def cost(design, backend=model, **kwargs):
    # Trace the actual specialized path. Inactive settings, especially empty
    # stages, do not all disappear by simply setting a slider to its reset.
    result = {}
    for path in ("display", "open", "inverse"):
        fn = partial(backend.grade, design=design, display=path == "display", inverse=path == "inverse", **kwargs)
        result[path] = warp_cost.measure(fn, jnp.asarray(design.reset), jnp.ones((1, 3)))
    return result


def prepare(args, initial, frozen, *, backend=model, fixed=False):
    refined = args.validation is not None
    source = xyz.load_chart(args.chart)
    rows, entries = alt_order_report.prepare(args, source, initial)
    budget = (32, 750) if refined else (8, 250)
    for trial, *_ in entries.values():
        if trial["chart"] != source.digest or (trial["starts"], trial["limit"]) != budget:
            raise ValueError("Chart or budget mismatch during balanced replay")
    if refined or fixed:
        design = initial
        info = frozen or {"fixed": True, "locations": list(initial.locations), "ratios": [1.] * len(rows)}
        units = [r[1] for r in rows]
    else:
        info = alt_order_place.place(initial.order, rows, design=initial, backend=backend, pivot=True)
        units = info.pop("units")
        design = replace(initial, locations=tuple(info["locations"]))
    if tuple(info["locations"]) != design.locations:
        raise ValueError("Mismatched landmark placement")
    return source, design, info, units, entries, budget


def score(args, initial, frozen=None, *, historical=False):
    source, design, info, units, entries, budget = prepare(
        args, initial, frozen, fixed=historical or initial.key == model.BASELINE.key)
    backend, checks = (warp_model, warp_checks) if historical else (model, balance_checks)
    result = alt_order_report.replay(
        args, source, design, info, units, entries, backend=backend, screens=checks.screen,
        physical=backend.physical, curves=checks.curves if args.validation is not None else None,
        region_stats=warp_replay.region_stats)
    result.update(code=design.key, costs=cost(design, backend), starts=budget[0], max_iterations=budget[1])
    return result


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    for key in ("chart", "trials", "output-dir", "selection", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=key in ("chart", "trials", "output-dir"))
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--historical", action="store_true")
    return parser.parse_args()


def main():
    args = arguments(__doc__)
    run.pin(args.batch, 13 if args.validation else 32)
    if args.historical:
        run.save(args.output_dir, score(args, warp_model.Design("split"), historical=True))
        return
    selection = run.read(args.selection) if args.selection else None
    d = balance_fit.selected(args.batch, selection)
    frozen = selection["placement"][d.key] if args.validation else None
    run.save(args.output_dir, score(args, d, frozen))


if __name__ == "__main__":
    main()
