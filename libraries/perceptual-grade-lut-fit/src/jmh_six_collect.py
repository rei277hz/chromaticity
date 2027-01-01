"""Keep validation and reserve frames out of the saturation refits."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

from . import alt_order_run as run, jmh_shadow_select as selection, jmh_six_model as model, jmh_trial


def collect(original, parts, budget, screen):
    short = budget == "short"
    keys = list(model.TAILS) if short else screen["next"]
    if set(keys) != set(model.TAILS) or len(keys) != len(model.TAILS):
        raise ValueError("Expected both predeclared saturation continuations")
    fits = selection.collect(parts, keys, jmh_trial.SHORT if short else jmh_trial.FULL, design=model.design)
    ref = original["reference"][budget]
    models = {}
    for key, rows in fits.items():
        fit = selection.summary(rows, ref["fits"])
        pressure = fit["grade_hits"] + fit["blocked"]
        reasons = []
        if fit["mean"] > 5. or fit["worst"] > 15.:
            reasons.append("holdout regression")
        if pressure > ref["pressure"]:
            reasons.append("Grade endpoints or blocked controls")
        d = model.design(key)
        models[key] = dict(id=key, name=d.name, layout=d.layout, fits=rows,
                           fit=dict(fit, pressure=pressure, reasons=reasons, eligible=not reasons))
    # With just two distinct hypotheses, confirm both at the full budget.
    # Full fits are fresh, independent of the short ranking and validation.
    return dict(budget=budget, models=models, next=sorted(keys, key=lambda k: models[k]["fit"]["mean"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "original", "parts"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--screen", type=Path)
    args = p.parse_args()
    shortlist = run.read(args.screen) if args.screen else None
    run.save(args.output_dir, collect(run.read(args.original), args.parts, "full" if shortlist else "short", shortlist))
