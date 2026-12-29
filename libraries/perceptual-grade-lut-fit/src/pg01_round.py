"""Refit raw saturation pivots on 256, freeze rounding, then replay on 512."""
import argparse
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from hashlib import sha256
import math
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b10_fit, b22_fit, chart_fit, pg01_model as model, pg01_spec as spec


# Freeze the historical crossing even after the deployed pivot is rounded.
BASELINE = .2291014425085945
BUDGET = (2, 50)
GRIDS = (.05, .01, .005)
MEAN_LIMIT, WORST_LIMIT = 2., 10.
PROFILE = ("recipe", "photo_count", "weights_sha256", "corpus_sha256", "objective")


def grid(continuous):
    """Map distinct pivots to their coarsest rounding step. Raw saturation has no upper rim."""
    if not math.isfinite(continuous) or continuous <= 0.:
        raise ValueError("Expected a finite positive raw saturation pivot")
    pivot = Decimal(str(continuous))
    result = {}
    for step in GRIDS:
        width = Decimal(str(step))
        for rule in (ROUND_FLOOR, ROUND_CEILING):
            rounded = float(width * (pivot / width).to_integral_value(rounding=rule))
            if rounded > 0.:
                result.setdefault(rounded, step)
    for reference in (BASELINE, continuous):
        result.setdefault(reference, None)
    return result


def endpoints(controls):
    """Count only active, non-default physical slider endpoints. Angular seams can wrap."""
    result = {"grade": {}, "output": {}}
    for scope in result:
        sliders = controls[scope] or {}
        for key, value in sliders.items():
            if key.endswith("_heading") or key.startswith("warp_radial_hue_offset_"):
                continue
            if key == "warp_neutral_protection" and not any(
                    v for name, v in sliders.items() if name.startswith("warp_exposure_stops_")):
                continue
            if scope == "output" and not sliders["compression_strength"]:
                continue
            lo, hi = spec.LIMITS[key]
            if abs(value - spec.DEFAULTS[key]) <= 1.e-6:
                continue
            fraction = (value - lo) / (hi - lo)
            if min(fraction, 1. - fraction) <= 1.e-6:
                result[scope][key] = "min" if fraction < .5 else "max"
    return result


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _candidate(pivot, inputs, rows, workers, scale, source, target, mass):
    mode = inputs["mode"]
    d = model.pivot_study_design(pivot=pivot)
    starts = [(d, i, z) for i, z in enumerate(b22_fit.pilot_starts(d, mode))]
    fit = b10_fit.solve(d, mode, {mode: (rows, scale)}, workers, BUDGET, b22_fit.TRAVEL_WEIGHT,
                        lambda *_: starts, backend_factory=model.Backend, reserve_factory=b10_fit.grade_reserve)[mode]
    stamp = b22_fit.provenance(d, inputs)
    candidate = dict(pivot=pivot, provenance=stamp, fit=fit)
    theta = b22_fit.winner(d, mode, candidate, stamp)
    controls = model.controls(d, theta, mode)
    losses = b22_fit.score(d, mode, theta, source, target, mass)
    if not np.isclose(losses["fit"], fit["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError("Frozen candidate does not reproduce training loss")
    return dict(candidate, controls=controls, losses=losses, endpoints=endpoints(controls))


def fit(args):
    workers = run.pin(args.lane, 9)
    search = run.read(args.search)
    source, target, mass, info = b22_fit.inputs(args.chart, args.grade, args.profile, args.mode, "photo", 256)
    if info not in search["inputs"]:
        raise ValueError("Changed pivot search inputs")
    pilot = run.read(args.pilot)
    base = model.pivot_study_design(pivot=BASELINE)
    b22_fit.winner(base, args.mode, pilot, b22_fit.provenance(base, info))
    scale = pilot["pilot"]["loss"]
    if (not 0. < scale < math.inf or pilot["pilot_steps"] != b22_fit.PILOT_STEPS
            or pilot["fit"]["normalizer"] != scale or pilot["fit"]["penalty_weight"] != b22_fit.TRAVEL_WEIGHT):
        raise ValueError("Changed pivot pilot calibration")
    rows = chart_fit.training_inputs(source, target, mass, args.mode)
    trials = [_candidate(p, info, rows, workers, scale, source, target, mass) for p in grid(search["pivot"])]
    return dict(grade=info["grade"], mode=args.mode, inputs=info, search_sha256=_digest(args.search),
                pilot_sha256=_digest(args.pilot), normalizer=scale, budget=list(BUDGET), candidates=trials)


def _check(record, info, digest, continuous):
    if (record["search_sha256"] != digest or record["inputs"] != info or record["grade"] != info["grade"]
            or record["mode"] != info["mode"] or record["budget"] != list(BUDGET)
            or not 0. < record["normalizer"] < math.inf
            or [c["pivot"] for c in record["candidates"]] != list(grid(continuous))):
        raise ValueError("Changed raw pivot refit inputs, candidate grid or budget")
    for c in record["candidates"]:
        d = model.pivot_study_design(pivot=c["pivot"])
        fitted = c["fit"]
        if (c["provenance"] != b22_fit.provenance(d, info) or c["endpoints"] != endpoints(c["controls"])
                or fitted["normalizer"] != record["normalizer"] or fitted["penalty_weight"] != b22_fit.TRAVEL_WEIGHT
                or len(fitted["starts"]) != BUDGET[0] or not 0. < c["losses"]["holdout"] < math.inf):
            raise ValueError("Mismatched candidate model, pilot or scores")
        for i, (trial, z) in enumerate(zip(fitted["starts"], b22_fit.pilot_starts(d, info["mode"]), strict=True)):
            if (trial["start"] != i or not 0 <= trial["iterations"] <= BUDGET[1]
                    or not np.allclose(trial["initial_unit"], z, atol=1.e-12, rtol=0.)):
                raise ValueError("Candidate did not use the matched fresh starts")


def compare(continuous, records):
    """The same grade contributes one ratio irrespective of its absolute loss."""
    choices = grid(continuous)
    candidates = []
    for pivot, step in choices.items():
        grades = []
        for record in records:
            trials = {c["pivot"]: c for c in record["candidates"]}
            trial = trials[pivot]
            loss = trial["losses"]["holdout"]
            against = lambda p: 100. * (loss / trials[p]["losses"]["holdout"] - 1.)
            grades.append(dict(grade=record["grade"], mode=record["mode"], losses=trial["losses"],
                               endpoints=trial["endpoints"], change=against(continuous),
                               vs_baseline=against(BASELINE)))
        mean = fmean(g["change"] for g in grades)
        worst = max(grades, key=lambda g: g["change"])
        eligible = step is not None and mean <= MEAN_LIMIT + 1.e-12 and worst["change"] <= WORST_LIMIT + 1.e-12
        candidates.append(dict(pivot=pivot, step=step, eligible=eligible, mean=mean, worst=worst["change"],
                               worst_grade=worst["grade"], vs_baseline=fmean(g["vs_baseline"] for g in grades),
                               grade_endpoints=sum(len(g["endpoints"]["grade"]) for g in grades),
                               output_endpoints=sum(len(g["endpoints"]["output"]) for g in grades), grades=grades))

    def preference(c):
        distance = abs(Decimal(str(c["pivot"])) - Decimal(str(continuous)))
        return -c["step"], c["grade_endpoints"], c["mean"], distance, c["pivot"]

    ranked = sorted((c for c in candidates if c["eligible"]), key=preference)
    return dict(pivot=ranked[0]["pivot"] if ranked else None, continuous=continuous, baseline=BASELINE,
                candidates=candidates, mean_limit=MEAN_LIMIT, worst_limit=WORST_LIMIT, budget=list(BUDGET))


def select(args):
    search, digest = run.read(args.search), _digest(args.search)
    inputs = search["inputs"]
    if (len(inputs) != 9 or len({i["grade"] for i in inputs}) != 9 or len(args.result) != 9
            or sorted(i["mode"] for i in inputs) != ["aces"] * 7 + ["xyz"] * 2
            or any(i["objective"] != "photo" or i["photo_count"] != 100
                   or any(i[k] != inputs[0][k] for k in (*PROFILE, "chart_sha256")) for i in inputs)):
        raise ValueError("Expected two XYZ and seven display grades with one photographic profile")
    records = {}
    hashes = {}
    expected = {i["grade"]: i for i in inputs}
    for path in args.result:
        record = run.read(path)
        name = record["grade"]
        if name not in expected or name in records:
            raise ValueError("Unknown or duplicate grade")
        _check(record, expected[name], digest, search["pivot"])
        records[name] = record
        hashes[name] = _digest(path)
    decision = compare(search["pivot"], [records[name] for name in expected])
    return dict(decision, results=hashes, inputs=inputs, search_sha256=digest)


def validate(args):
    selection, record = run.read(args.selection), run.read(args.result)
    name, mode = record["grade"], record["mode"]
    if (selection["results"].get(name) != _digest(args.result) or selection["baseline"] != BASELINE
            or record["inputs"] not in selection["inputs"]):
        raise ValueError("Changed frozen grade after selection")
    _check(record, record["inputs"], selection["search_sha256"], selection["continuous"])
    run.pin(next(i for i, info in enumerate(selection["inputs"]) if info["grade"] == name), 9)
    source, target, mass, info = b22_fit.inputs(args.validation, args.validation_grade, args.profile, mode, "photo", 512)
    prior = record["inputs"]
    if (info["grade"] != name or info["chart_sha256"] == prior["chart_sha256"]
            or any(info[k] != prior[k] for k in PROFILE)):
        raise ValueError("Changed validation grade, chart or photographic profile")
    candidates = []
    trials = {c["pivot"]: c for c in record["candidates"]}
    for p in dict.fromkeys((BASELINE, selection["continuous"], selection["pivot"])):
        if p is None:
            continue
        trial = trials[p]
        d = model.pivot_study_design(pivot=p)
        theta = b22_fit.winner(d, mode, trial, b22_fit.provenance(d, prior))
        if model.controls(d, theta, mode) != trial["controls"]:
            raise ValueError("Changed frozen controls")
        losses = trial["losses"] | b22_fit.score(d, mode, theta, source, target, mass, validation=True)
        candidates.append(dict(pivot=p, controls=trial["controls"], losses=losses, endpoints=trial["endpoints"]))
    return dict(grade=name, mode=mode, inputs=prior, validation=info, pivot=selection["pivot"],
                baseline=BASELINE, continuous=selection["continuous"], candidates=candidates,
                result_sha256=selection["results"][name], selection_sha256=_digest(args.selection))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)

    def command(task, *paths):
        sub = commands.add_parser(task.__name__)
        sub.set_defaults(action=task)
        for key in (*paths, "output-dir"):
            sub.add_argument("--" + key, type=Path, required=True)
        return sub

    train = command(fit, "chart", "profile", "grade", "search", "pilot")
    train.add_argument("--mode", choices=chart_fit.MODES, required=True)
    train.add_argument("--lane", type=int, required=True)
    decision = command(select, "search")
    decision.add_argument("--result", type=Path, required=True, action="append")
    command(validate, "selection", "validation", "validation-grade", "profile", "result")
    args = parser.parse_args()
    run.save(args.output_dir, args.action(args))


if __name__ == "__main__":
    main()
