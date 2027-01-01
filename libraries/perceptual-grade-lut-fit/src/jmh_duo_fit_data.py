"""Keep fit IDs independent of diagnostic output and compare matched grade losses."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

from . import alt_order_run as run, jmh_black_toe_model as model, jmh_duo_refit as refit
from . import jmh_shadow_select as select, jmh_trial

FORMAT = "jmh-shadow-duo-v1"


def falloff(screen):
    """Confirm one shortened falloff if both leading fits keep the 45 J floor."""
    if any(model.design(key).endpoint < 45 for key in screen["next"]):
        return []
    rows = screen["models"]
    eligible = [key for key in model.IDS if model.design(key).endpoint < 45 and rows[key]["fit"]["eligible"]]
    return sorted(eligible, key=lambda key: (rows[key]["penalty"], rows[key]["fit"]["mean"], key))[:1]


def combine(paths):
    base, alternate = [run.read(path) for path in paths]
    shared = "format", "budget", "inputs", "mse"
    duplicates = base["models"].keys() & alternate["models"].keys()
    if (any(base[k] != alternate[k] for k in shared) or base["budget"] != "full"
            or duplicates != {"current"} or base["models"]["current"] != alternate["models"]["current"]):
        raise ValueError("Cannot compare fits from different shadow studies")
    return dict(base, models=base["models"] | alternate["models"])


def collect(args):
    reference = run.read(args.reference)
    keys = run.read(args.selection)
    step = jmh_trial.SHORT if args.budget == "short" else jmh_trial.FULL
    if args.budget != reference["budget"] or any(row["steps"] != step for row in reference["models"]["current"]["fits"]):
        raise ValueError("Changed reference budget")
    baseline = reference["models"]["current"]["fits"]
    other = select.collect(args.fits, keys, step, design=model.design) if keys else {}
    rows = dict(current=baseline, **other)
    result = {}
    for key, values in rows.items():
        d = model.design(key)
        stat = select.summary(values, baseline)
        stat["pressure"] = stat["grade_hits"] + stat["blocked"]
        reasons = []
        if stat["mean"] > 5.:
            reasons.append("Mean holdout regression above 5%")
        if stat["worst"] > 15.:
            reasons.append("Worst holdout regression above 15%")
        if key != "current" and stat["pressure"] > result["current"]["fit"]["pressure"]:
            reasons.append("More Grade endpoints or blocked controls")
        result[key] = dict(id=key, name=d.name, layout=d.layout, fits=values,
                           fit=dict(stat, reasons=reasons, eligible=not reasons))
    return dict(format=FORMAT, budget=args.budget, models=result, inputs=reference["inputs"], mse=reference["mse"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", choices=("short", "full"), required=True)
    parser.add_argument("--falloff", action="store_true")
    parser.add_argument("--toe", action="store_true")
    parser.add_argument("--combine", nargs=2, type=Path)
    for key in ("output-dir", "chart", "profile", "fits", "reference", "selection", "screen"):
        parser.add_argument("--" + key, type=Path, required=key == "output-dir")
    args = parser.parse_args()
    if args.combine:
        result = combine(args.combine)
    elif args.fits:
        result = collect(args)
    elif args.falloff:
        result = falloff(run.read(args.screen))
    elif args.toe:
        result = list(model.TOE_IDS) if args.budget == "short" else run.read(args.screen)["next"]
        if (len(set(result)) != len(result) or set(result) - set(model.TOE_IDS)
                or args.budget == "full" and len(result) != 3):
            raise ValueError("Invalid Toe shortlist")
    else:
        result = refit.selected(args.budget, run.read(args.screen) if args.screen else None)
    run.save(args.output_dir, result)
