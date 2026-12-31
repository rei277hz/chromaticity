"""Matched PG 0.1.1 refits with just the first Toning landmark moved."""
import argparse
from functools import partial
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "chart", "grade", "validation", "validation-grade", "profile", "seeds"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=("xyz", "aces"), required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--stage", choices=("screen", "confirm", "check"), required=True)
    parser.add_argument("--neighbor", type=Path, action="append", default=[])
    args = parser.parse_args()
    lanes = cpu.partitions(36, 36, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

import jax
import numpy as np

from . import alt_order_run as run, b22_fit, jmh_train, linear, ok_score, ok_train, pg01_matrix, pg01_solver
from . import pg012_fit as fit, pg012_model as model, pg012_reference as ref, pg012_spec as spec


class Trial(model.Design):
    """The sweep is relative to the pre-promotion layout, including its original fit stamps."""
    key = "PG 0.1.1"


def design(index):
    if index not in range(23):
        raise ValueError("Expected half stops from -16.5 through -5.5 EV")
    base = model.design()
    j = spec.neutral(spec.REFERENCE * 2.**(-16.5 + index / 2))
    return Trial(base.space, (*base.layout[:3], j, *base.layout[4:]))


def frozen(seeds, grade, mode):
    row, = [r for r in seeds["models"]["toe-lift-36"]["fits"]
            if (r["grade"], r["mode"]) == (grade, mode)]
    values = dict(row["controls"])
    values["toe_lift_ev"] = -values.pop("input_low_midtones_ev")
    return values


def compensate(values, source, dest):
    """Preserve the shared linear interval in |J|. Downward transfers may clip."""
    result, clipped = dict(values), {}
    s, low = source.layout[3:5]
    factor = (low - dest.layout[3]) / (low - s)
    for axis in "ab":
        key = "toning_shadows_" + axis
        v = values["toning_low_midtones_" + axis]
        requested = values[key] if factor == 1. else v + (values[key] - v) * factor
        result[key] = float(np.clip(requested, *spec.LIMITS[key]))
        if result[key] != requested:
            clipped[key] = requested
    return result, clipped


def encode(values, d, mode):
    """Convert a full physical Grade into solver units, then check the reverse mapping."""
    mask = d.mask(mode)
    if set(values) != {k for k, i in ref._INDEX.items() if mask[i]}:
        raise ValueError("Missing or inactive controls in seed")
    theta = ref.parameters(values)
    unit = d.origin.copy()
    unit[:9] = pg01_matrix.to_unit(theta[:9])
    unit[9:12] = d.input_units(np.log2(theta[9:12] / d.reset[9:12]))
    for name, value in values.items():
        i = ref._INDEX[name]
        if i >= 12:
            lo, hi = spec.LIMITS[name]
            unit[i] = (np.sqrt(np.log(value / lo) / np.log(hi / lo))
                       if name == "warp_neutral_protection" else (value - lo) / (hi - lo))
    unit = np.clip(unit, 0., 1.)
    actual = np.asarray(pg01_solver.physical(unit, mask, d, evaluator=model))
    bad = [k for k in values if not np.isclose(actual[ref._INDEX[k]], theta[ref._INDEX[k]], rtol=1.e-9, atol=1.e-9)]
    if bad:
        raise ValueError(f"Invalid transferred sliders {bad}")
    offset = np.asarray(linear.ap1_matrix(theta, d.linear_axes)) - np.eye(3)
    return pg01_solver._replace(unit, offset)


def starts(args, d, info):
    fresh = jmh_train.starts(d, args.mode)
    count = 1 if args.stage == "screen" else len(fresh)
    points = [pg01_solver._replace(z, (2.**exposure - 1.) * np.eye(3))
              for z, (exposure, _, _) in zip(fresh[:count], jmh_train.STARTS)]
    seeds = [(0, frozen(run.read(args.seeds), info["grade"], args.mode))]
    for path in args.neighbor:
        other = run.read(path)
        if (other["stage"] != "confirm" or abs(other["index"] - args.index) != 1
                or other["provenance"]["inputs"] != info):
            raise ValueError("Mismatched neighboring solution")
        seeds.append((other["index"], other["controls"]))
    if bool(args.neighbor) != (args.stage == "check"):
        raise ValueError("Expected adjacent confirmation transfers only for a check")
    transfers = []
    for index, values in seeds:
        updated, clipped = compensate(values, design(index), d)
        points.append(encode(updated, d, args.mode))
        transfers.append(dict(source=index, clipped=clipped))
    return points, transfers


@partial(jax.jit, static_argnames=("design",))
def before_toning(theta, scene, *, design):
    step = model.prepare_stage(theta, design)
    points = model.enter(scene @ linear.ap1_matrix(theta, design.linear_axes).T)
    for token in design.order:
        if token == "N":
            return points[..., 0]
        points = step(token, points, inverse=False)
    raise ValueError("Missing Toning stage")


def coverage(d, theta, data, validation):
    chart, _, mass, _ = data
    take = slice(None) if validation else chart.halves()[1]
    scene = chart.pixels[take] @ linear.XYZ_D65_TO_AP1.T
    j = np.abs(np.asarray(before_toning(theta, scene, design=d)))
    s, low = d.layout[3:5]
    return {name: float(np.average(mask, weights=mass[take])) for name, mask in
            (("fade", j <= s), ("fall", (j > s) & (j < low)), ("above", j >= low))}


def hits(values):
    """Apply the same conditional input and hue gaps as the study replay."""
    bounds = dict(spec.LIMITS)
    low, mid = "toe_lift_ev", "input_midtones_ev"
    a = spec.neutral(spec.TONE_NITS[0] * 2.**-values[low])
    b = spec.neutral(spec.TONE_NITS[1] * 2.**values[mid])
    for key, limit in ((low, -np.log2(spec.nits(b - spec.MIN_TONE_GAP) / spec.TONE_NITS[0])),
                       (mid, np.log2(spec.nits(a + spec.MIN_TONE_GAP) / spec.TONE_NITS[1]))):
        lo, hi = bounds[key]
        bounds[key] = max(lo, limit), hi
    names = ["warp_radial_hue_offset_" + h for h in spec.HUES]
    angles = np.array([values[k] for k in names])
    gaps = np.mod(60. + np.roll(angles, -1) - angles, 360.) - spec.MIN_HUE_GAP
    for i, key in enumerate(names):
        lo, hi = bounds[key]
        bounds[key] = max(lo, angles[i] - gaps[i - 1]), min(hi, angles[i] + gaps[i])
    return [k for k, v in values.items() if abs(v - spec.DEFAULTS[k]) > 1.e-9 and
            min(v - bounds[k][0], bounds[k][1] - v) <= 1.e-6 * (spec.LIMITS[k][1] - spec.LIMITS[k][0])]


def trial(args):
    d = design(args.index)
    rows, mse, info = ok_train.training(args.chart, args.grade, args.profile, args.mode)
    initial, transfers = starts(args, d, info)
    steps = 60 if args.stage == "screen" else 500
    record = pg01_solver.solve_offsets(d, args.mode, rows, len(os.sched_getaffinity(0)), steps, initial,
                                       b22_fit.PILOT_STEPS, b22_fit.TRAVEL_WEIGHT, evaluator=fit.Objective(mse))
    stamp = fit.provenance(d, info, mse)
    record.update(provenance=stamp, training_pixels=len(rows[0]))
    controls, theta = fit.winner(d, args.mode, record, stamp)
    values = controls["grade"] | (controls["output"] or {})
    # The solution has already been selected by training objective before either replay.
    primary = b22_fit.inputs(args.chart, args.grade, args.profile, args.mode, "photo", 256)
    external = b22_fit.inputs(args.validation, args.validation_grade, args.profile, args.mode, "photo", 512)
    if external[-1]["grade"] != info["grade"] or external[-1]["chart_sha256"] == info["chart_sha256"]:
        raise ValueError("Expected an independent validation chart for the same grade")
    losses, inverse, _ = ok_score.chart_scores(d, theta, args.mode, mse, primary, validation=False, render=fit.render)
    if not np.isclose(losses["train"]["mix"], record["fit"]["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError("Training objective did not replay from the exported sliders")
    scores, back, _ = ok_score.chart_scores(d, theta, args.mode, mse, external, validation=True, render=fit.render)
    return dict(record, stage=args.stage, index=args.index, grade=info["grade"], mode=args.mode,
                seed_sha256=sha256(args.seeds.read_bytes()).hexdigest(), transfers=transfers,
                controls=values, hits=hits(values), losses=losses | scores, validation=external[-1],
                inverse=dict(primary=inverse, validation=back),
                coverage=dict(holdout=coverage(d, theta, primary, False), validation=coverage(d, theta, external, True)))


if __name__ == "__main__":
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    run.save(args.output_dir, trial(args))
