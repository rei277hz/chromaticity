"""Sample each fitted analytic Tone once for the offline study browser."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from . import alt_order_knots, alt_tone, balance_collect, balance_integrated, balance_model
from . import balance_pipeline, balance_table, control_landmarks, control_toning, tone


_EXACT = jax.jit(alt_tone._exact, static_argnums=0)
_MIN_EV = -16.
_STEPS = 512


def _compact(points, joins):
    """Limit interpolation error in both plots, always retaining the joins."""
    keep = np.zeros(len(points), dtype=bool)
    keep[joins] = True
    pending = list(zip(joins[:-1], joins[1:], strict=True))
    while pending:
        left, right = pending.pop()
        if right - left < 2:
            continue
        x, y, ex, ey = points[left + 1:right].T
        ends = points[[left, right]]
        error = np.abs(y - np.interp(x, ends[:, 0], ends[:, 1])) / .01
        # The EV plot starts at the first positive join. Black has no EV.
        if left >= joins[1]:
            ev_error = np.abs(ey - np.interp(ex, ends[:, 2], ends[:, 3])) / .002
            error = np.maximum(error, ev_error)
        i = np.argmax(error)
        if error[i] > 1.:
            split = left + 1 + i
            keep[split] = True
            pending.extend(((left, split), (split, right)))

    rounded = np.round(points, 7)
    rounded[joins] = points[joins]
    result = rounded[keep].tolist()
    result[0][2:] = [None, None]
    return result


def sample(design, theta):
    """Return the Tone stage alone, including the family's own Shadow Contrast."""
    target = alt_order_knots.knots(design.locations)[0]
    integrated = isinstance(design, balance_integrated.Design)
    if integrated:
        source = balance_table._knots(balance_table._source(theta))
    else:
        options = balance_pipeline.tone_options(design)
        _, source, _ = alt_tone.landmarks_j(options, theta)

    # Sample every interval independently, even when consecutive controls are
    # only 0.1 J apart. Concentrate samples at both ends to resolve sharp bends.
    floor = control_landmarks.neutral(tone.INPUT_WHITE_NITS * 2.**_MIN_EV)
    bounds = np.insert(np.asarray(source), 1, floor)
    t = .5 - .5 * np.cos(np.pi * np.arange(_STEPS) / _STEPS)
    x = np.r_[(bounds[:-1, None] + np.diff(bounds)[:, None] * t).ravel(), bounds[-1]]
    joins = np.arange(len(bounds)) * _STEPS
    if integrated:
        y, _ = balance_table._reference(theta, target, x)
    else:
        y = _EXACT(options, theta, source, target, x)
    levels = np.column_stack((x, y))
    levels[0] = 0.
    if not np.all(np.diff(levels, axis=0) > 0.):
        raise ValueError("Tone samples must increase from black to peak")
    ev = np.zeros_like(levels)
    ev[1:] = np.log2(control_toning.nits(levels[1:]) / tone.INPUT_WHITE_NITS)
    ev[joins[1], 0], ev[joins[-2], 0] = _MIN_EV, 0.
    points = _compact(np.column_stack((levels, ev)), joins)
    # Interior integrated landmarks are soft targets. Preserve the measured
    # output alongside the nominal destination at each effective source join.
    knots = np.column_stack((levels[np.delete(joins, 1)], target)).tolist()
    return {"points": points, "knots": knots}


def curves(report):
    result = {}
    for row in report["ranking"]:
        code = row["code"]
        fields = report["designs"][code]
        key = fields.get("fit_key", code)
        if key in result:
            continue  # The two table deployments share the same analytic fit.
        design = balance_collect.design(fields)
        grades = result[key] = {}
        for grade, target in report["targets"].items():
            active = design.mask(target["mode"])
            grades[grade] = {}
            for training in ("photo", "uniform"):
                unit = np.asarray(target["orders"][code][training]["unit"])
                grades[grade][training] = sample(design, balance_model.decode(unit, active, design))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = curves(json.loads(args.report.read_text(encoding="utf-8")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "curves.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
