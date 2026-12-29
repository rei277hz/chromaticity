"""Fit the OpenDRT view without changing the model's AP1 Output or its control domain."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_order_run as run, b10_fit, b13_fit, b22_fit, b22_model, b25_a02, b25_fit
from . import b26_fit, b26_model, b26_opendrt, chart_fit, f9_model, linear, metric
from .b26_model import controls


VIEW = "opendrt-1.1.0-standard"


def model_for(design):
    if type(design) is f9_model.Design:
        return f9_model
    if type(design) is b22_model.Design:
        return b22_model
    if type(design) is b26_model.Design:
        return b26_model
    raise ValueError("Unsupported OpenDRT study model")


def decode(z, active, design):
    return model_for(design).decode(z, active, design)


def output(theta, scene, *, design, knots=None, shapes=None):
    """The host and optimizer receive exactly the same post-Output, signed AP1 signal."""
    engine = model_for(design)
    if engine is b22_model:
        return engine.grade(theta, scene, design=design, display=True)
    return engine.grade(theta, scene, design=design, display=True, knots=knots, shapes=shapes)


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    # The historical 'aces' mode specifies the display controls, chart
    # targets and mask. The scoring backend selects the view independently.
    if mode == "xyz":
        return model_for(design).predict(theta, scene, mode=mode, design=design, knots=knots, shapes=shapes)
    if mode != "aces":
        raise ValueError("Unknown chart mode")
    ap1 = output(theta, scene, design=design, knots=knots, shapes=shapes)
    display = b26_opendrt.display_linear(ap1)
    return display @ linear.REC709_TO_XYZ_D65.T, metric.ucs(display)


render = jax.jit(predict, static_argnames=("mode", "design"))
render_ap1 = jax.jit(output, static_argnames=("design",))


@dataclass(frozen=True)
class Backend:
    PARENT: object
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)


def pilot(args, workers):
    """Recalibrate the B22 loss scale and placement seeds under the new display view."""
    d = b22_model.design()
    source, target, mass, info = b22_fit.inputs(args.chart, args.grade, args.profile, "aces", "photo", 256)
    rows = chart_fit.training_inputs(source, target, mass, "aces")

    def solve(units, steps, weight, scale):
        jobs = [(d, i, u) for i, u in enumerate(units)]
        return b10_fit.solve(d, "aces", {"aces": (rows, scale)}, workers, (len(jobs), steps), weight,
                             lambda *_: jobs, backend_factory=Backend, reserve_factory=b13_fit.grade_reserve)["aces"]

    first = solve(b22_fit.pilot_starts(d, "aces"), b22_fit.PILOT_STEPS, 0., 1.)
    if not 0. < first["loss"] < np.inf:
        raise ValueError("Invalid OpenDRT pilot scale")
    initial = [np.asarray(r["best_unit"]) for r in first["starts"]]
    fit = solve(initial, b22_fit.FIT_STEPS, b22_fit.TRAVEL_WEIGHT, first["loss"])
    return dict(view=VIEW, pilot_steps=b22_fit.PILOT_STEPS, fit_steps=b22_fit.FIT_STEPS,
                provenance=b22_fit.provenance(d, info), pilot=first, fit=fit)


def training(chart, grade, profile, mode, ref):
    data, record, info = b25_fit.training(chart, grade, profile, mode, ref)
    if mode == "aces" and (record.get("view") != VIEW or record["fit_steps"] != b22_fit.FIT_STEPS
                           or record["fit"]["normalizer"] != record["pilot"]["loss"]):
        raise ValueError("Expected a calibrated OpenDRT training pilot")
    return data, record, info


def fit(args, workers):
    rows, reference, info = training(args.chart, args.grade, args.profile, "aces", args.reference)
    scale = reference["pilot"]["loss"]
    if args.model == "a02":
        d = b25_a02.DESIGN
        jobs, reserve = list(b25_a02.starts("aces")), b25_a02.reserve
        code = b25_a02.CODE
    else:
        selection = run.read(args.selection)
        if not selection["next"]:
            return dict(unused=True)
        entry, = selection["next"]
        if (selection["blocked"] or entry["variant"] != "precision" or info not in entry["inputs"]
                or selection.get("view") != (VIEW if args.model == "retrained" else None)):
            raise ValueError("Mismatched B26 Precision placement")
        d = b26_fit.design(entry)
        jobs, reserve = list(b25_fit.starts(d, "aces")), b13_fit.grade_reserve
        code = d.key
    if not np.allclose(decode(d.origin, d.mask("aces"), d), d.reset, atol=1.e-10, rtol=1.e-10):
        raise ValueError("Invalid neutral reset")
    result = b10_fit.solve(d, "aces", {"aces": (rows, scale)}, workers, b25_fit.BUDGET,
                           b22_fit.TRAVEL_WEIGHT, lambda *_: jobs,
                           backend_factory=Backend, reserve_factory=reserve)["aces"]
    return dict(view=VIEW, model=args.model, code=code, design=d.fields(), inputs=info, mode="aces",
                budget=b25_fit.BUDGET, fit=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "grade", "profile", "output-dir", "reference", "selection"):
        parser.add_argument("--" + key, type=Path, required=key not in ("reference", "selection"))
    parser.add_argument("--model", choices=("pilot", "a02", "fixed", "retrained"), required=True)
    parser.add_argument("--lane", type=int, required=True)
    args = parser.parse_args()
    workers = run.pin(args.lane, 9 if args.model in ("pilot", "a02") else 24)
    run.save(args.output_dir, pilot(args, workers) if args.model == "pilot" else fit(args, workers))


if __name__ == "__main__":
    main()
