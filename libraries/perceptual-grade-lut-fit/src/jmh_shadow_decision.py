"""Measure fitted controls and freeze a decision before independent replay."""
import argparse
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--slot", default=0, type=int)
    lanes = cpu.partitions(12, 12, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[early.parse_known_args()[0].slot % len(lanes)])

import numpy as np

from . import alt_order_run as run, b22_fit, jmh_decide, jmh_probes, jmh_shadow as sh
from . import jmh_shadow_select as select, jmh_trial as trial, linear, ok_study


def landmarks(d):
    labels = {}
    for i, (name, value) in enumerate(ok_study.landmarks(d.base).items()):
        if i == 0 and d.tone == "toe" or i == 3 and d.tint == "merged":
            continue
        if i == 0 and d.tone == "depth":
            labels["Shadow Depth position"] = f"{d.fraction:.1%} of input Midtones J"
        elif i in (2, 6, 13):
            labels[name] = f'{value["nits"]:g} nits'
        elif i < 7:
            labels[name] = f'{value["ev"]:.5g} EV ({value["nits"]:.6g} nits)'
        else:
            labels[name] = value["native"]
    return labels


def measure(args):
    reference = args.slot == 0
    keys = ["current"] if reference else run.read(args.shortlist)["next"]
    key = keys[0 if reference else args.slot - 1]
    d = sh.design(key)
    rows = select.collect(args.fits, keys, trial.FULL)[key]
    samples = {}
    for path, row in zip(args.grade, rows, strict=True):
        name, mode = row["grade"], row["mode"]
        controls, theta = trial.check(d, mode, row["optimizer"])
        status = jmh_decide.physical_travel(d, controls, theta, sh.DEFAULTS)
        if (path.stem != name or controls != row["controls"] or status != row["travel_status"]
                or row["transfer"] is not None):
            raise ValueError("Changed full fit")
        chart, _, mass, info = b22_fit.inputs(args.chart, path, args.profile, mode, "photo", 256)
        if info != sh.frozen()["inputs"][name]["training"]:
            raise ValueError("Changed photographic sample")
        samples[name] = chart.pixels[chart.holdout] @ linear.XYZ_D65_TO_AP1.T, mass[chart.holdout]
    probes = jmh_probes.measure(d, rows, samples)
    return dict(id=key, space=d.space, layout=d.layout, name=d.name, description=d.description,
                control_count=len(d.names_for("xyz")), landmarks=landmarks(d), fits=rows, probes=probes)


def decide(models):
    current = models[0]
    if current["id"] != "current" or len({m["id"] for m in models}) != len(models):
        raise ValueError("Missing reference or duplicate shadow alternative")
    comparisons = {}
    for model in models:
        key, probes = model["id"], model["probes"]
        row = select.summary(model["fits"], current["fits"])
        values = [probes[f"{family}_{metric}"] for metric in ("unique", "reach") for family in ("tone", "tint")]
        if any(not isfinite(v) or not 0. <= v <= 1. + 1.e-12 for v in values):
            raise ValueError("Invalid usability measurement")
        row.update(unique=sum(values[:2]) / 2., reach=sum(values[2:]) / 2., usability=sum(values) / 4.,
                   pressure=row["grade_hits"] + row["blocked"], controls=model["control_count"])
        reasons = []
        if model is current:
            reasons.append("Reference")
        else:
            base = comparisons["current"]
            if row["mean"] > 2. + 1.e-12:
                reasons.append("Mean > 2%")
            if row["worst"] > 10. + 1.e-12:
                reasons.append("Worst > 10%")
            if row["pressure"] > base["pressure"]:
                reasons.append("More Grade limits")
            if max(row[m] - base[m] for m in ("unique", "reach")) < .01 - 1.e-12:
                reasons.append("Gain below 1 pp")
            if row["usability"] < base["usability"] - 1.e-12:
                reasons.append("Lower usability")
        comparisons[key] = dict(row, eligible=not reasons, reasons=reasons)
    passing = [k for k, r in comparisons.items() if r["eligible"]]
    best = max((comparisons[k]["usability"] for k in passing), default=0.)

    def rank(k):
        r = comparisons[k]
        if not r["eligible"]:
            return 2, len(r["reasons"]), r["mean"], k
        if r["usability"] < best - .01 - 1.e-12:
            return 1, -r["usability"], k
        return 0, r["pressure"], r["output_hits"], r["controls"], r["mean"], k

    order = sorted((k for k in comparisons if k != "current"), key=rank)
    return dict(comparisons=comparisons, ranking=order, selected=order[0] if passing else None)


def freeze(args):
    state = run.read(args.shortlist)
    models = list(map(run.read, args.model))
    stats = {s["id"]: s for s in state["screen"]}
    if (state["format"] != trial.FORMAT or state["next"] != select.shortlist(stats, joint=True)
            or [m["id"] for m in models] != ["current", *state["next"]]
            or any([r["grade"] for r in m["fits"]] != [i["grade"] for i in state["inputs"]] for m in models)):
        raise ValueError("Inconsistent shadow shortlist")
    return dict(state, models=models, shortlist_sha256=sha256(args.shortlist.read_bytes()).hexdigest(),
                **decide(models))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("output-dir", "chart", "profile", "shortlist", "fits"):
        parser.add_argument("--" + field, type=Path, required=field == "output-dir")
    parser.add_argument("--model", action="append", type=Path)
    parser.add_argument("--grade", action="append", type=Path)
    parser.add_argument("--slot", type=int)
    args = parser.parse_args()
    run.save(args.output_dir, freeze(args) if args.model else measure(args))
