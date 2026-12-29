"""Refit and replay A02_1000 on the B25 charts and 100-scene profile."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import a02_reference, alt_order_run as run, b10_fit, b22_fit, b22_model, b25_fit
from . import chart_fit, control_appearance, f9_model as model, linear, optimizer
from .a02_highlights import A02_1000 as DESIGN, CODE


LABEL = "A02_1000"


@dataclass(frozen=True)
class _TravelDomain:
    """Use the common smooth endpoint cost without B25-specific response terms."""
    origin = DESIGN.origin
    mask = staticmethod(DESIGN.mask)
    regional_indices = ()
    response_reserve = False
    seed = 0


def reserve(design, mode, scale):
    return b10_fit.Reserve(_TravelDomain(), "xyz", scale)


def starts(mode):
    """Keep the matched exposure poses and adapt the display starts to A02."""
    b22 = b22_model.design()
    for _, index, point in b25_fit.starts(b22, mode):
        z = DESIGN.origin.copy()
        z[0] += point[0] - b22.origin[0]
        if mode == "aces" and index != 0:
            strength = point[b22_model.STRENGTH]
            density = b22_model._DENSITY_RANGE * (point[b22_model.DENSITY] - b22.origin[b22_model.DENSITY])
            # A02 has separate Grade compression and display limiting.
            # Seed both away from bypass for the nonneutral display starts.
            z[control_appearance.STRENGTH] = strength
            z[control_appearance.SLOPE] = .5 + .5 * density
            z[model._LIMIT] = .5 * strength
        yield DESIGN, index, z


def train(args):
    workers = run.pin(args.lane, args.lanes)
    rows, pilot, info = b25_fit.training(args.chart, args.grade, args.profile, args.mode, args.reference)
    scale = pilot["pilot"]["loss"]
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError("Invalid B22 pilot normalization")
    jobs = list(starts(args.mode))
    if not np.allclose(model.decode(DESIGN.origin, DESIGN.mask(args.mode), DESIGN), DESIGN.reset, atol=1.e-10):
        raise ValueError("A02 fit does not admit a neutral reset")
    fit = b10_fit.solve(DESIGN, args.mode, {args.mode: (rows, scale)}, workers, b25_fit.BUDGET,
                        b22_fit.TRAVEL_WEIGHT, lambda *_: jobs, backend_factory=model.backend,
                        reserve_factory=reserve)[args.mode]
    return dict(inputs=info, mode=args.mode, code=CODE, label=LABEL, design=DESIGN.fields(),
                budget=b25_fit.BUDGET, fit=fit)


def settings(unit, mode):
    z = np.asarray(unit)
    if (z.shape != DESIGN.origin.shape or not np.all((0. <= z) & (z <= 1.))
            or not DESIGN.certified(DESIGN.warp_values(z))):
        raise ValueError("Uncertified A02 controls")
    return model.decode(z, DESIGN.mask(mode), DESIGN)


def controls(theta, mode):
    values = a02_reference.slider_values(theta)
    grade, output = {}, {}
    for name, value in values.items():
        if name.startswith("output_"):
            output[name] = value
        else:
            grade[name] = value
    return dict(grade=grade, output=output if mode == "aces" else None)


def errors(theta, mode, source, target, mass):
    """Use the same score domain, support and splits as the B25 replay."""
    uniform = b22_fit.weights(source, target, mode, mass, "uniform")
    keep = uniform > 0.
    scene = source.pixels[keep] @ linear.XYZ_D65_TO_AP1.T
    _, coords = model.render(theta, scene, mode=mode, design=DESIGN)
    diff = np.asarray(coords) - chart_fit.target_coordinates(target[keep], mode)
    if not np.isfinite(diff).all() or np.any(mass[~keep] != 0.):
        raise ValueError("Invalid A02 replay")
    parts = {"validation": keep} if source.size == 512 else dict(zip(("fit", "holdout"), source.halves()))
    return {prefix + name: optimizer.replay_loss(diff[split[keep]], weights[split & keep])
            for name, split in parts.items() for prefix, weights in (("", mass), ("uniform_", uniform))}


def _expect(record):
    if (record["code"] != CODE or record["design"] != DESIGN.fields()
            or record["budget"] != list(b25_fit.BUDGET)):
        raise ValueError("Unexpected A02 model or fit budget")


def replay(args, *, expected=None):
    run.pin(args.lane, args.lanes)
    if expected is None:
        if (len({Path(p).stem for p, _ in args.input}) != 9
                or sorted(mode for _, mode in args.input) != ["aces"] * 7 + ["xyz"] * 2):
            raise ValueError("Expected seven unique ACES and two unique open XYZ grades")
    elif tuple((Path(p).stem, mode) for p, mode in args.input) != expected:
        raise ValueError("Expected the selected A02 grades in their declared order")
    inputs, grades = [], []
    for path, mode in args.input:
        grade = Path(path)
        source, target, mass, info = b22_fit.inputs(args.chart, grade, args.profile, mode, "photo", 256)
        record = run.read(args.fits / (grade.stem + ".json"))
        _expect(record)
        fit = record["fit"]
        if (record["mode"] != mode or info != record["inputs"] or fit["penalty_weight"] != b22_fit.TRAVEL_WEIGHT
                or not np.isfinite(fit["normalizer"]) or fit["normalizer"] <= 0.):
            raise ValueError("Mismatched A02 fitting inputs")
        best = min([dict(start=None, objective=fit["reset_loss"], best_unit=DESIGN.origin.tolist()), *fit["starts"]],
                   key=lambda r: r["objective"])
        if best["start"] != fit["start"] or best["best_unit"] != fit["unit"]:
            raise ValueError("Changed A02 training winner")
        theta = settings(fit["unit"], mode)
        losses = errors(theta, mode, source, target, mass)
        if not np.isclose(losses["fit"], fit["loss"], rtol=1.e-6, atol=1.e-9):
            raise ValueError("A02 training replay mismatch")
        trials = []
        for (_, i, unit), trial in zip(starts(mode), fit["starts"], strict=True):
            if (trial["start"] != i or not np.allclose(unit, trial["initial_unit"], atol=1.e-12, rtol=0.)
                    or trial["iterations"] > b25_fit.BUDGET[1]):
                raise ValueError("Changed A02 start")
            error = errors(settings(trial["best_unit"], mode), mode, source, target, mass)
            if not np.isclose(error["fit"], trial["loss"], rtol=1.e-6, atol=1.e-9):
                raise ValueError("A02 training start replay mismatch")
            trials.append(dict(trial, holdout=error["holdout"]))
        grades.append(dict(grade=grade.stem, mode=mode, unit=fit["unit"], controls=controls(theta, mode),
                           normalizer=fit["normalizer"], start=fit["start"], trials=trials, **losses))
        inputs.append(info)
    return dict(code=CODE, design=DESIGN.fields(), label=LABEL, inputs=inputs, grades=grades, budget=b25_fit.BUDGET)


def validate(args):
    run.pin(args.lane, args.lanes)
    record = run.read(args.replay)
    _expect(record)
    results = {}
    for (path, mode), row, prior in zip(args.input, record["grades"], record["inputs"], strict=True):
        grade = Path(path)
        source, target, mass, info = b22_fit.inputs(args.chart, grade, args.profile, mode, "photo", 512)
        if (grade.stem != row["grade"] or mode != row["mode"] or info["chart_sha256"] == prior["chart_sha256"]
                or any(info[k] != prior[k] for k in ("recipe", "photo_count", "corpus_sha256", "weights_sha256"))):
            raise ValueError("Mismatched A02 validation data")
        results[grade.stem] = dict(inputs=info, **errors(settings(row["unit"], mode), mode, source, target, mass))
    return dict(code=CODE, design=DESIGN.fields(), grades=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--lanes", type=int, default=1)
    for name in ("grade", "reference", "fits", "replay"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--mode", choices=chart_fit.MODES)
    p.add_argument("--input", action="append", nargs=2)
    commands = p.add_subparsers(dest="command", required=True)
    for label, action, required in (("fit", train, ("grade", "reference", "mode")),
                                    ("replay", replay, ("input", "fits")),
                                    ("validate", validate, ("input", "replay"))):
        task = commands.add_parser(label)
        task.add_argument("--output-dir", type=Path, required=True)
        task.set_defaults(attempt=action, required=required)
    args = p.parse_args()
    missing = [name for name in args.required if getattr(args, name) is None]
    if missing:
        p.error("Missing " + ", ".join("--" + name for name in missing))
    run.save(args.output_dir, args.attempt(args))


if __name__ == "__main__":
    main()
