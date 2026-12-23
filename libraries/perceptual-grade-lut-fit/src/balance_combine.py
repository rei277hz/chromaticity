"""Fit cumulative simplifications and a separate union of compatible individual successes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax

from . import alt_order_run as run, balance_collect as collect, balance_integrated as integrated
from . import balance_lookup, balance_model as exact, balance_replay, balance_report as report, warp_fit, xyz


STARTS, LIMIT = 8, 250


def _priority(row):
    # Multiple implementations can share a fit. Only a qualifying implementation
    # can advance it, even when the other implementation costs less.
    return not row["eligible"], not row["passed"], report._simple(row)


def _evaluate(design, result, prior):
    variants = collect.variants(result)
    if {r["design"].get("fit_key", r["code"]) for r in variants} != {design.key}:
        raise ValueError("Unexpected cumulative design")
    data = collect.merge(variants, prior)
    rows = []
    for variant in variants:
        row = report.evaluate(data["targets"], variant["code"], data["costs"])
        row["sliders"] = variant["design"]["controls"]["aces"]
        rows.append(row)
    return min(rows, key=_priority)


def combine(parent, prior, score):
    """Keep every measurement, including rejected prefixes and unsuccessful unions."""
    known = {}
    for row in sorted(prior["ranking"], key=_priority):
        known.setdefault(row["fit_key"], row)
    singles = [replace(parent, edits=edits) for edits in exact.REDUCTIONS]
    if parent.edits or parent.key not in known or any(d.key not in known for d in singles):
        raise ValueError("Expected the selected parent and all of its individual reductions")
    singles.sort(key=lambda d: _priority(known[d.key]))
    history = {"parent": parent.key, "singles": [], "steps": [], "union": None}
    results = []

    def observe(edits):
        design = replace(parent, edits=tuple(sorted(edits)))
        reused = design.key in known
        if not reused:
            result = score(design)
            known[design.key] = _evaluate(design, result, prior)
            results.append(result)
        row = known[design.key]
        return {"fit_key": design.key, "code": row["code"], "reused": reused,
                "eligible": row["eligible"], "reason": report._status(row)}

    accepted, union = set(), set()
    for d in singles:
        row = known[d.key]
        history["singles"].append({"code": row["code"], "reason": report._status(row)})
        if not row["eligible"]:
            continue
        # Settle conflicts independently for the union. A rejected intermediate
        # on the greedy path must not rule out a successful larger combination.
        if exact.compatible(union.union(d.edits)):
            union.update(d.edits)
        proposed = accepted.union(d.edits)
        step = {"add": list(d.edits)}
        if proposed == accepted:
            step["reason"] = "already included"
        elif not exact.compatible(proposed):
            step["reason"] = "incompatible with accepted edits"
        else:
            step.update(observe(proposed))
            if step["eligible"]:
                accepted = proposed
        history["steps"].append(step)
    history["accepted"] = sorted(accepted)
    if union:
        history["union"] = dict(observe(union), edits=sorted(union))
    return {"combinations": results, "history": history}


def _workers(inputs, capacity):
    # Give a display solve twice the CPU share of an open solve. A smaller host
    # also caps the number of grades in flight when each gets just one worker.
    sizes = [1] * len(inputs)
    for _ in range(capacity - len(inputs)):
        i = min(range(len(inputs)), key=lambda j: sizes[j] * (1 if inputs[j][1] == "aces" else 2))
        sizes[i] += 1
    return sizes


def measure(args, source, design, capacity):
    backend = integrated if isinstance(design, integrated.Design) else exact
    score = balance_lookup.score if backend is integrated else balance_replay.score

    def fit(item, workers):
        path, mode, profile = item
        grade = Path(path)
        training = run.inputs(source, grade, mode, Path(profile))[-1]
        winners = warp_fit.fit(design, training, mode, workers, STARTS, LIMIT, model=backend)
        return dict(grade=grade.stem, mode=mode, design=design.fields(), winners=winners,
                    chart=source.digest, starts=STARTS, limit=LIMIT)

    with TemporaryDirectory(prefix="balance-combine-") as directory:
        trials = Path(directory)
        # Populate SciPy's shared Sobol direction table before concurrent starts.
        warp_fit.search.tasks([design], "aces", starts=STARTS)
        with ThreadPoolExecutor(max_workers=min(len(args.input), capacity)) as pool:
            for record in pool.map(fit, args.input, _workers(args.input, capacity)):
                run.save(trials, record, record["grade"] + ".json")
        result = score(argparse.Namespace(**vars(args), trials=trials, validation=None), design)
    # Each combination specializes a different set of JAX executables.
    jax.clear_caches()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "prior", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--batch", type=int, choices=range(report.ORDER_PARENTS), required=True)
    args = parser.parse_args()
    capacity = run.pin(args.batch, report.ORDER_PARENTS)
    source = xyz.load_chart(args.chart)
    prior = run.read(args.prior)
    if (prior["phase"] != "singles" or prior["chart"] != source.digest or prior["validation_chart"] is not None
            or (prior["starts"], prior["max_iterations"]) != (STARTS, LIMIT)):
        raise ValueError("Expected matched single reductions on the training chart")
    parent = collect.design(run.read(args.selection)["parents"][args.batch])
    run.save(args.output_dir, combine(parent, prior, lambda d: measure(args, source, d, capacity)))


if __name__ == "__main__":
    main()
