"""Screen isolated shadow edits, then their combinations, on the 256 holdout."""
import argparse
from collections import Counter
from hashlib import sha256
from math import fsum, isfinite
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

import numpy as np

from . import alt_order_run as run, b22_fit, jmh_shadow as sh, jmh_trial as trial


def collect(directory, keys, steps, *, design=sh.design):
    """Require exactly the same nine measurements and budgets for every model."""
    expected = sh.frozen()["inputs"]
    grouped = {key: {} for key in keys}
    for path in sorted(directory.glob("*.json")):
        for data in run.read(path):
            key = data["id"]
            row = data["fit"]
            name = row["grade"]
            reference = expected[name]
            opt = row["optimizer"]
            if (data["format"] != trial.FORMAT or key not in grouped or name in grouped[key]
                    or data["inputs"] != reference["training"] or row["mode"] != data["inputs"]["mode"]
                    or not np.allclose(data["mse"], reference["mse"], atol=0., rtol=1.e-10)
                    or row["steps"] != steps or opt["fit_steps"] != steps
                    or opt["pilot_steps"] != b22_fit.PILOT_STEPS
                    or opt["fit"]["penalty_weight"] != b22_fit.TRAVEL_WEIGHT
                    or any(len(opt[s]["work"]) != (2 if steps == trial.SHORT else 4) for s in ("pilot", "fit"))
                    or set(row["losses"]) != {"train", "holdout", "uniform_holdout"}
                    or set(row["controls"]) != set(design(key).names_for(row["mode"]))
                    or set(row["travel_status"]) != set(row["controls"])):
                raise ValueError(f"Changed or duplicate shadow fit {key} / {name}")
            grouped[key][name] = row
    if not grouped or any(rows.keys() != expected.keys() for rows in grouped.values()):
        raise ValueError("Missing shadow fit")
    return {k: [rows[g] for g in expected] for k, rows in grouped.items()}


def summary(rows, reference):
    def scores(fits):
        table = {r["grade"]: r["losses"]["holdout"]["mix"] for r in fits}
        if len(fits) != 9 or len(table) != 9 or any(not isfinite(v) or v <= 0. for v in table.values()):
            raise ValueError("Expected nine finite, positive holdout losses")
        return table

    candidate, baseline = scores(rows), scores(reference)
    if candidate.keys() != baseline.keys():
        raise ValueError("Mismatched grades")
    changes = {k: 100. * (v / baseline[k] - 1.) for k, v in candidate.items()}
    worst = max(changes, key=changes.get)
    counts = Counter((t["scope"], t["status"]) for r in rows for t in r["travel_status"].values())
    return dict(changes=changes, mean=fsum(changes.values()) / 9, worst=changes[worst], worst_grade=worst,
                grade_hits=counts["grade", "endpoint"], blocked=counts["grade", "blocked"],
                output_hits=counts["output", "endpoint"], near=counts["grade", "near"] + counts["output", "near"])


def shortlist(stats, *, joint):
    """Keep a separate ticket for each hypothesis, even when a short fit is weak."""
    def order(k):
        r = stats[k]
        excess = max(0., r["mean"] - 2.) + max(0., r["worst"] - 10.)
        return excess, r["mean"], r["worst"], r["grade_hits"] + r["blocked"], k

    def best(keys):
        return min(keys, key=order)

    raised = best(sh.RAISED)
    reduced = best(("auto-position", "auto-tangent", "toe"))
    depth = best(sh.DEPTHS)
    shadows = best(sh.SHADOW_EV)
    low = best(sh.LOW_EV)
    merged = best(sh.MERGED)
    both = shadows + "+" + low
    if not joint:
        # Cross each type of Tone change with an independent tint move, a
        # simplified tint and both raised anchors. Include the shipped EVs.
        cross = [t + "+" + s for t in (raised, reduced, depth)
                 for s in (shadows, merged, both)]
        extra = "t8p5+s9p5+l4p25"
        if extra in cross:
            extra = depth + "+disabled"
        return [both, *cross, extra]
    combined = [k for k in stats if "+" in k and sh.components(k)[0] is not None]
    pairs = [k for k in combined if sh.components(k)[1] in sh.SHADOW_EV]
    simple = [k for k in combined if k not in pairs]
    return [raised, reduced, depth, shadows, best([low, both]), merged, best(pairs), best(simple)]


def screen(directory, previous):
    ref = sh.frozen()["inputs"]
    inputs = [v["training"] for v in ref.values()]
    mse = {g: v["mse"] for g, v in ref.items()}
    if previous:
        first = run.read(previous)
        if first["format"] != trial.FORMAT or inputs != first["inputs"] or mse != first["mse"]:
            raise ValueError("Unmatched first screen")
        keys = first["next"]
        stats = {s["id"]: s for s in first["screen"]}
        if keys != shortlist(stats, joint=False) or tuple(stats) != sh.ISOLATED:
            raise ValueError("Changed combinations")
        baseline = first["baseline"]
    else:
        keys, stats = sh.ISOLATED, {}
    groups = collect(directory, keys, trial.SHORT)
    if not previous:
        baseline = [dict(grade=r["grade"], losses=r["losses"]) for r in groups["current"]]
    for key, rows in groups.items():
        stats[key] = dict(id=key, name=sh.design(key).name, **summary(rows, baseline),
                          clipped={r["grade"]: r["transfer"]["clipped"] for r in rows},
                          losses={r["grade"]: r["losses"] for r in rows})
    advance = shortlist(stats, joint=bool(previous))
    for k, row in stats.items():
        row["shortlisted"] = k == "current" or k in advance
    return dict(format=trial.FORMAT, inputs=inputs, mse=mse, baseline=baseline, screen=list(stats.values()),
                next=advance, first_sha256=sha256(previous.read_bytes()).hexdigest() if previous else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fits", required=True, type=Path)
    parser.add_argument("--first", type=Path)
    args = parser.parse_args()
    run.save(args.output_dir, screen(args.fits, args.first))
