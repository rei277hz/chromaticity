"""Freeze only the design IDs that affect refits and collect the matched holdout scores."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

from . import alt_order_run as run, jmh_shadow as sh, jmh_shadow_select as select, jmh_trial
from . import jmh_trio_model as models, jmh_trio_refit as fit


FORMAT = "jmh-shadow-trio-refits-v1"


def collect(selection, directory):
    keys = selection["keys"]
    short = selection["budget"] == "short"
    state = dict(format=FORMAT, budget=selection["budget"], models={}, comparisons={})
    if not keys:
        if any(run.read(path) for path in directory.glob("*.json")):
            raise ValueError("Unexpected fits for an empty selection")
        return state
    rows = select.collect(directory, keys, jmh_trial.SHORT if short else jmh_trial.FULL, design=models.design)
    reference = sh.frozen()["inputs"]
    state.update(inputs=[v["training"] for v in reference.values()], mse={k: v["mse"] for k, v in reference.items()})
    for key, fits in rows.items():
        d = models.design(key)
        result = select.summary(fits, rows["current"])
        result["pressure"] = result["grade_hits"] + result["blocked"]
        failures = []
        if result["mean"] > 5.:
            failures.append("Mean holdout regression above 5%")
        if result["worst"] > 15.:
            failures.append("Worst holdout regression above 15%")
        if key != "current" and result["pressure"] > state["comparisons"]["current"]["pressure"]:
            failures.append("More Grade endpoints or blocked controls")
        state["models"][key] = dict(id=key, name=d.name, space=d.space, layout=d.layout, fits=fits)
        state["comparisons"][key] = dict(result, eligible=not failures, reasons=failures)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget", choices=("short", "full"), required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--fits", type=Path)
    args = parser.parse_args()
    decision = run.read(args.selection)
    run.save(args.output_dir, collect(decision, args.fits) if args.fits else fit.selected(args.budget, decision))
