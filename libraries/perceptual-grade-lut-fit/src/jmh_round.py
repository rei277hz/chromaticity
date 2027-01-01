"""Freeze a JMh rounding choice using the 256 photographic holdout alone."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, jmh_decide, jmh_grid, jmh_train
from . import ok_behavior, ok_model, ok_study, ok_train, pg01_model

NAMES = {"pg": "PG 0.1", "free": "JMh · free", "fixed": "JMh · fixed peaks"}


def fit_row(d, key, data, info, scales):
    row = data["fit"]
    stamp = data["provenance"]
    grade, mode = info["grade"], info["mode"]
    mse = stamp["ungraded_mse"]
    if (len(mse) != 3 or not np.all(np.isfinite(mse) & (np.asarray(mse) > 0.))
            or scales.setdefault(grade, mse) != mse or stamp != jmh_train.stamp(d, info, mse, key)
            or row["grade"] != grade or row["mode"] != mode or row["steps"] != jmh_train.STEPS
            or set(row["losses"]) != {"train", "holdout", "uniform_holdout"}):
        raise ValueError(f"Unmatched training, holdout or model for {key} / {grade}")
    optimizer = row["optimizer"]
    if (optimizer["pilot_steps"] != b22_fit.PILOT_STEPS or optimizer["fit_steps"] != jmh_train.STEPS
            or optimizer["fit"]["penalty_weight"] != b22_fit.TRAVEL_WEIGHT
            or any(len(optimizer[s]["work"]) != len(jmh_train.STARTS) for s in ("pilot", "fit"))
            or not np.isclose(row["losses"]["train"]["mix"], optimizer["fit"]["loss"], rtol=1.e-6, atol=1.e-9)):
        raise ValueError("Mismatched confirmation budget or training score")
    controls, _ = ok_train.check_settings(d, mode, optimizer)
    if row["controls"] != controls:
        raise ValueError("Unreconstructable slider settings")
    status = jmh_decide.travel(d, controls)
    return dict(row, travel_status=status, travel={k: v["room"] for k, v in status.items()},
                hits=[k for k, v in status.items() if v["status"] in ("endpoint", "blocked")])


def collect(key, selection, directory, inputs, scales):
    d = jmh_train.candidate(key, selection)
    if d is None:
        if not all(run.read(directory / (i["grade"] + ".json")) == dict(id=key, unused=True) for i in inputs):
            raise ValueError("Unused confirmation slot has fitted controls")
        return None
    kwargs = dict(fine=[], refined=[], special=[], boundaries=[])
    if key in NAMES:
        name = NAMES[key]
        if selection:
            kwargs["boundaries"] = selection["best"]["boundaries"]
    else:
        item, = [r for r in selection["next"] if r["id"] == key]
        if not jmh_grid.legal(d.layout, selection["expansion"]):
            raise ValueError("Rounded JMh candidate reached a layout constraint")
        kwargs.update(item)
        name = "JMh " + key.split("-")[1] + " · " + item["label"]
    rows = []
    for info in inputs:
        path = directory / (info["grade"] + ".json")
        rows.append(dict(fit_row(d, key, run.read(path), info, scales), fit_sha256=sha256(path.read_bytes()).hexdigest()))
    behavior = ok_behavior.measure(d)
    ok_study.check_behavior(d, behavior)
    regional = jmh_decide.regional(d)
    if not regional["valid"] or behavior["reset_error"] > 2.e-8:
        raise ValueError("Invalid regional ramps or failed reset")
    return dict(kwargs, id=key, space=d.space, layout=d.layout, name=name, fits=rows,
                landmarks=ok_study.landmarks(d), behavior=behavior, regional=regional)


def decision(args):
    shortlist = run.read(args.shortlist)
    inputs = shortlist["inputs"]
    if shortlist["format"] != jmh_train.FORMAT or len(inputs) != 9:
        raise ValueError("Invalid shortlist")
    if args.previous:
        state = run.read(args.previous)
        if state["inputs"] != inputs or state["format"] != jmh_train.FORMAT:
            raise ValueError("Unexpected refinement inputs")
        if state["selected"] is not None:
            if not shortlist.get("skipped") or shortlist["next"]:
                raise ValueError("Cannot refine a passing first round")
            return state
        state["first_decision"] = {k: state[k] for k in ("ranking", "comparisons", "selected")}
        layouts = {m["id"]: m["layout"] for m in state["models"]}
        centers = [layouts[key] for key in state["ranking"][:2]]
        if len(centers) == 1:
            centers *= 2
    else:
        placements = {k: run.read(getattr(args, k)) for k in ("fixed", "free")}
        for k, record in placements.items():
            if record["inputs"] != inputs or record["id"] != k or any(s["artificial"] for s in record["seeds"]):
                raise ValueError("Mismatched or unresolved placement")
            ok_study.check_placement(dict(record, space="jmh"))
        state = dict(format=jmh_train.FORMAT, inputs=inputs, mse={}, placements=placements, models=[],
                     screens=[], metrics=list(ok_train.METRICS), view=pg01_model.VIEW)
        centers = [placements["fixed"]["best"]["layout"]] * 2
    if ([s["source"] for s in shortlist["trials"]] != centers
            or shortlist["expansion"] != state["placements"]["fixed"]["expansion"]):
        raise ValueError("Unexpected JMh grid centers or expansion")
    expected = [r["id"] for r in shortlist["next"]]
    if not expected or jmh_grid.choose(shortlist["trials"]) != [
            {k: v for k, v in r.items() if k != "id"} for r in shortlist["next"]]:
        raise ValueError("Shortlist does not reproduce the training screen")
    actual = []
    for key, directory in args.fits:
        selection = None if key == "pg" else state["placements"].get(key, shortlist)
        model = collect(key, selection, Path(directory), inputs, state["mse"])
        if model is not None:
            actual.append(key)
            state["models"].append(model)
    if actual != ([] if args.previous else list(NAMES)) + expected:
        raise ValueError("Missing or duplicate finalist")
    state["screens"].append(shortlist)
    return dict(state, **jmh_decide.decide(state["models"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "shortlist", "fixed", "free", "previous"):
        p.add_argument("--" + key, type=Path, required=key in ("output-dir", "shortlist"))
    p.add_argument("--fits", action="append", nargs=2, required=True)
    args = p.parse_args()
    run.pin(0, 256)
    run.save(args.output_dir, decision(args))


if __name__ == "__main__":
    main()
