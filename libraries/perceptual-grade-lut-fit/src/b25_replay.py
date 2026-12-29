"""Freeze each Grade on its training objective, then measure its errors and travel."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b22_fit, b22_model, b25_audit, b25_fit, b25_model as model
from . import chart_fit, linear, optimizer


def errors(d, theta, mode, source, target, mass, *, engine=model):
    """Evaluate both weightings on the same physical colors without refitting."""
    uniform = b22_fit.weights(source, target, mode, mass, "uniform")
    keep = uniform > 0.
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    _, coords = engine.render(theta, scene, mode=mode, design=d)
    diff = np.asarray(coords)[keep] - chart_fit.target_coordinates(target[keep], mode)
    if not np.isfinite(diff).all() or np.any(mass[~keep] != 0.):
        raise ValueError("Invalid frozen replay")
    parts = {"validation": keep} if source.size == 512 else dict(zip(("fit", "holdout"), source.halves()))
    results = {}
    for label, mask in parts.items():
        for prefix, weights in (("", mass), ("uniform_", uniform)):
            results[prefix + label] = optimizer.replay_loss(diff[mask[keep]], weights[mask & keep])
    return results


def settings(d, mode, unit, *, engine=model):
    z = np.array(unit)
    if (z.shape != d.origin.shape or not np.all((z >= 0.) & (z <= 1.))
            or not d.certified(d.warp_values(z))):
        raise ValueError("Uncertified B25 settings")
    return engine.decode(z, d.mask(mode), d)


def replay(d, fit, mode, chart, grade, profile, info, *, engine=model, starts=None, controls=None,
           budget=b25_fit.BUDGET):
    source, target, mass, meta = b22_fit.inputs(chart, grade, profile, mode, "photo", 256)
    if (meta != info or fit["penalty_weight"] != b22_fit.TRAVEL_WEIGHT or
            len(fit["starts"]) != budget[0]):
        raise ValueError("Unmatched training inputs or budget")
    # Re-select the winner without consulting any held-out colors. Include
    # the identity fallback, just as in the original B22 training solver.
    best = min([dict(start=None, objective=fit["reset_loss"], best_unit=d.origin.tolist()), *fit["starts"]],
               key=lambda r: r["objective"])
    if best["start"] != fit["start"] or best["best_unit"] != fit["unit"]:
        raise ValueError("Changed training winner")
    theta = settings(d, mode, fit["unit"], engine=engine)
    losses = errors(d, theta, mode, source, target, mass, engine=engine)
    if not np.isclose(losses["fit"], fit["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError("Frozen winner fails training replay")
    trials = []
    initial = b25_fit.starts(d, mode) if starts is None else starts
    for (_, i, unit), trial in zip(initial, fit["starts"], strict=True):
        if (not np.allclose(unit, trial["initial_unit"], atol=1.e-12, rtol=0.) or trial["start"] != i
                or not 0 <= trial["iterations"] <= budget[1]):
            raise ValueError("Unmatched start")
        start_theta = settings(d, mode, trial["best_unit"], engine=engine)
        measured = errors(d, start_theta, mode, source, target, mass, engine=engine)
        if not np.isclose(measured["fit"], trial["loss"], rtol=1.e-6, atol=1.e-9):
            raise ValueError("Start fails training replay")
        trials.append(dict(trial, holdout=measured["holdout"]))
    physical = engine.controls(d, theta, mode) if controls is None else controls(theta, mode)
    return dict(grade=grade.stem, mode=mode, unit=fit["unit"], controls=physical,
                start=fit["start"], trials=trials, normalizer=fit["normalizer"], **losses)


def evaluate(args):
    selected = run.read(args.selection) if args.selection else None
    if selected and args.index >= len(selected["next"]):
        return dict(unused=True)
    entry = selected["next"][args.index] if selected else None
    d = model.Design.read(entry["design"]) if entry else model.design()
    expected = d if entry else b22_model.design()
    rows, inputs = [], []
    for path, mode in args.input:
        grade = Path(path)
        item = run.read(args.fits / (grade.stem + ".json"))
        if (item["design"] != expected.fields() or item["code"] != expected.key or item["mode"] != mode
                or item["budget"] != list(b25_fit.BUDGET)):
            raise ValueError("Mismatched model, mode or budget")
        inputs.append(item["inputs"])
        rows.append(replay(d, item["fit"], mode, args.chart, grade, args.profile, item["inputs"]))
    if len({r["grade"] for r in rows}) != 9 or (selected and inputs != selected["inputs"]):
        raise ValueError("Mismatched grade set")
    from . import xyz
    scene = xyz.load_chart(args.chart).pixels @ linear.XYZ_D65_TO_AP1.T
    audit = b25_audit.audit(d, rows, scene)
    return dict(inputs=inputs, design=d.fields(), label=entry["label"] if entry else "B22 Original",
                grades=rows, audit=audit, budget=b25_fit.BUDGET)


def validate(args, *, engine=model):
    item = run.read(args.replay)
    if item.get("unused"):
        return item
    d = engine.Design.read(item["design"])
    results = {}
    for (path, mode), row, info in zip(args.input, item["grades"], item["inputs"], strict=True):
        grade = Path(path)
        source, target, mass, meta = b22_fit.inputs(args.chart, grade, args.profile, mode, "photo", 512)
        if (grade.stem != row["grade"] or mode != row["mode"] or meta["chart_sha256"] == info["chart_sha256"]
                or meta["weights_sha256"] != info["weights_sha256"]):
            raise ValueError("Changed external replay inputs")
        theta = settings(d, mode, row["unit"], engine=engine)
        results[grade.stem] = dict(inputs=meta, **errors(d, theta, mode, source, target, mass, engine=engine))
    return dict(design=item["design"], grades=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "profile", "output-dir", "fits", "selection", "replay"):
        p.add_argument("--" + key, type=Path, required=key in ("chart", "profile", "output-dir"))
    p.add_argument("--input", action="append", nargs=2, required=True)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    run.pin(args.index, 8)
    run.save(args.output_dir, validate(args) if args.replay else evaluate(args))


if __name__ == "__main__":
    main()
