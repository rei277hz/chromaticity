"""Physical control travel and 256 photographic holdout selection for JMh rounding."""
from collections import Counter
from math import atan2, degrees, fsum, isfinite

import numpy as np

from . import b02_color, ok_model, pg01_linear, pg01_matrix, pg01_spec as spec


_REFERENCE = ("pg", "free", "fixed")
_MEAN, _WORST, _TIE = 2., 10., 1.
_EPS = 1.e-6
_HEADINGS = ("cr_heading", "yb_heading")
_HUES = tuple(spec.warp_name("radial_hue_offset", i) for i in range(6))
_CYCLIC = (*_HEADINGS, *_HUES)
_WIDTHS = np.array([.05, .05, .10, .10])


def _linear_room(d, theta, room):
    if not (pg01_matrix.contains(theta) and pg01_matrix.safe(pg01_matrix.matrix_from_values(theta))):
        raise ValueError("Unsafe or unreachable PG Linear controls")
    # Hold each of x and y fixed in turn and intersect the other slider
    # with every source-white half-plane, including the CAT16 guards.
    planes = np.asarray(pg01_linear.WHITE_PLANES)
    margins = planes @ np.r_[theta[1:3], 1.]
    for i, name in enumerate(("source_x", "source_y")):
        lo, hi = d.limits[name]
        for side, slope in enumerate((planes[:, i], -planes[:, i])):
            mask = slope > 0.
            room[name][side] = np.min(margins[mask] / slope[mask]) / (hi - lo)

    # The current PG headings rotate the Rec.709 Cb/Cr plane at constant
    # Y. Express blue in the basis of red and its actual +90° turn.
    # Either parallel or antiparallel axes collapse the directional map.
    white, red, blue = d.linear_axes.basis.T
    basis = np.column_stack((red - white, d.linear_axes.quarter_turns[0]))
    x, y = np.linalg.solve(basis[[0, 2]], (blue - white)[[0, 2]])
    gap = (theta[7] - theta[8] - degrees(atan2(y, x))) % 180.
    room["cr_heading"] = np.array([gap, 180. - gap]) / 360.
    room["yb_heading"] = room["cr_heading"][::-1]


def _tone_room(d, theta, room):
    # Convert the ordered J gap back to EV before measuring the fraction
    # of the physical slider. The pivot and highlight bounds stay fixed.
    low, mid = ok_model.neutral(theta[9:11], d.space)
    ceiling = float(ok_model.nits(mid - spec.MIN_TONE_GAP, d.space))
    floor = float(ok_model.nits(low + spec.MIN_TONE_GAP, d.space))
    for name, side, ratio in (("input_low_midtones_ev", 1, ceiling / theta[9]),
                              ("input_midtones_ev", 0, theta[10] / floor)):
        lo, hi = d.limits[name]
        room[name][side] = min(room[name][side], np.log2(ratio) / (hi - lo))


def travel(d, controls):
    """Independent lower and upper room as fractions of each full slider range."""
    if set(controls) not in (set(spec.GRADE_NAMES), set(spec.CONTROL_NAMES)):
        raise ValueError("Expected all 61 Grade controls and either all or no Output controls")
    theta = ok_model.parameters(d, controls)  # Physical limits, Tone gap and Warp winding.
    return physical_travel(d, controls, theta, spec.DEFAULTS)


def physical_travel(d, controls, theta, defaults):
    """Measure only the active physical controls of the supplied design."""
    nominal = {}
    for name, value in controls.items():
        lo, hi = d.limits[name]
        nominal[name] = np.array([value - lo, hi - value]) / (hi - lo)
    room = {k: v.copy() for k, v in nominal.items()}
    _linear_room(d, theta[:9], room)
    if "input_low_midtones_ev" in controls:
        _tone_room(d, theta, room)
    turns = np.array([controls[k] for k in _HUES])
    gaps = (60. + np.roll(turns, -1) - turns) % 360. - d.hue_gap
    for i, name in enumerate(_HUES):
        room[name] = np.array([gaps[i - 1], gaps[i]]) / 360.

    inactive = set()
    if not any(controls[spec.warp_name("exposure_stops", i)] for i in range(6)):
        inactive.add("warp_neutral_protection")
    if not controls.get("compression_strength"):
        inactive.update(("compression_knee", "compression_density"))
    status = {}
    for name, sides in room.items():
        if name in inactive:
            kind = "inactive"
        elif name not in _CYCLIC and nominal[name].min() <= _EPS:
            kind = "default" if abs(controls[name] - defaults[name]) <= 1.e-9 else "endpoint"
        elif sides.min() <= _EPS:
            kind = "blocked"
        elif sides.min() <= .05 + 1.e-12:
            kind = "near"
        else:
            kind = "interior"
        status[name] = dict(room=np.maximum(sides, 0.).tolist(), status=kind,
                            scope="output" if name in spec.OUTPUT_NAMES else "grade")
    return status


def regional(d):
    """Geometry of the raw regional stop edits in normalized diagram coordinates."""
    levels = np.r_[d.layout[9:13], 1.]
    widths = np.diff(levels)
    # Each half is a scaled reflection of P(t)=2t³−t⁴. P'(0)=0,
    # P'(1)=2 and P''=12t(1-t) vanishes at both ends. Thus value,
    # slope and curvature agree at each bend and at the flat extensions.
    # The two ±2-stop controls have disjoint ramps meeting at zero.
    span = np.repeat(widths.reshape(2, 2).sum(axis=1), 2)
    curvature = 6. / (span * widths)
    t = np.linspace(0., 1., 257)
    v = levels[:-1, None] + widths[:, None] * t
    direction = np.array([1., -1., 1., -1.])[:, None]
    ramp = np.vstack([np.asarray(b02_color._smooth_ramp(*levels[i:i + 3], v[i:i + 2]))
                      for i in (0, 2)])
    # Confirm the evaluator matches the C² polynomial, including the joins.
    z = np.where(direction > 0., t, 1. - t)
    half = (widths / span)[:, None] * z**3 * (2. - z)
    reference = np.where(direction > 0., half, 1. - half)
    mismatch = float(np.max(abs(ramp - reference)))
    overshoot = float(np.maximum(-ramp, ramp - 1.).max(initial=0.))
    decrease = float((-np.diff(ramp, axis=1)).max(initial=0.))
    wrong = float((-direction * np.diff(ramp, n=2, axis=1)).max(initial=0.))
    if not np.isfinite([mismatch, overshoot, decrease, wrong, *curvature]).all():
        raise ValueError("Nonfinite regional saturation response")
    valid = np.all(widths >= _WIDTHS - 1.e-12) and max(mismatch, overshoot, decrease, wrong) <= 1.e-10
    return dict(widths=widths.tolist(), peak_curvature=float(curvature.max()), valid=bool(valid),
                max_overshoot=overshoot, max_decrease=decrease, max_wrong_bend=wrong, c2_error=mismatch)


def _scores(model):
    fits = model["fits"]
    rows = {r["grade"]: r for r in fits}
    if (len(fits) != 9 or len(rows) != 9 or sorted(r["mode"] for r in fits) != ["aces"] * 7 + ["xyz"] * 2
            or any(r["steps"] != 500 for r in fits)):
        raise ValueError("Expected nine distinct matched 500-step fits")
    result = {}
    for grade, r in rows.items():
        value = r["losses"]["holdout"]["mix"]
        if not 0. < value < np.inf:
            raise ValueError("Expected finite positive photographic holdout loss")
        result[grade] = value
    return result


def _compare(model, reference, modes):
    scores = _scores(model)
    if {r["grade"]: r["mode"] for r in model["fits"]} != modes:
        raise ValueError("Unmatched grade or mode")
    changes = {k: 100. * (scores[k] / reference[k] - 1.) for k in sorted(reference)}
    mean = fsum(changes.values()) / len(changes)
    worst = max(changes, key=changes.get)
    if not isfinite(mean):
        raise ValueError("Nonfinite comparative loss")
    counts = Counter((item["scope"], item["status"]) for r in model["fits"]
                     for item in r["travel_status"].values())
    reasons = []
    if model["id"] in _REFERENCE:
        reasons.append("Reference")
    else:
        geometry = model["regional"]
        if not geometry["valid"] or np.any(np.asarray(geometry["widths"]) <= _WIDTHS + 1.e-12):
            reasons.append("Regional geometry")
        if mean > _MEAN + 1.e-12:
            reasons.append("Mean > 2%")
        if changes[worst] > _WORST + 1.e-12:
            reasons.append("Worst > 10%")
    return dict(mean=mean, worst=changes[worst], worst_grade=worst, changes=changes,
                grade_hits=counts["grade", "endpoint"], blocked=counts["grade", "blocked"],
                output_hits=counts["output", "endpoint"], near=counts["grade", "near"] + counts["output", "near"],
                eligible=not reasons, reasons=reasons)


def decide(models):
    """Freeze a rounded winner using only the nine paired 256 photographic holdouts."""
    by_id = {m["id"]: m for m in models}
    if len(by_id) != len(models) or not set(_REFERENCE) <= by_id.keys():
        raise ValueError("Expected unique layouts and all three references")
    reference = _scores(by_id["fixed"])
    modes = {r["grade"]: r["mode"] for r in by_id["fixed"]["fits"]}
    comparisons = {k: _compare(m, reference, modes) for k, m in by_id.items()}
    rounded = by_id.keys() - set(_REFERENCE)
    passed = {k for k in rounded if comparisons[k]["eligible"]}

    def pressure(k):
        return comparisons[k]["grade_hits"] + comparisons[k]["blocked"]

    def preference(k):
        row, model = comparisons[k], by_id[k]
        return (row["output_hits"], len(model["fine"]), len(model["refined"]),
                -len(model["special"]), row["mean"], k)

    def closest(k):
        row = comparisons[k]
        excess = max(0., row["mean"] - _MEAN) + max(0., row["worst"] - _WORST)
        return excess, row["mean"], k

    ranking = []
    for hits in sorted(set(map(pressure, passed))):
        group = {k for k in passed if pressure(k) == hits}
        best = min(comparisons[k]["mean"] for k in group)
        close = {k for k in group if comparisons[k]["mean"] <= best + _TIE + 1.e-12}
        ranking.extend(sorted(close, key=preference))
        ranking.extend(sorted(group - close, key=lambda k: (comparisons[k]["mean"], k)))
    return dict(selected=ranking[0] if ranking else None, ranking=ranking + sorted(rounded - passed, key=closest),
                comparisons=comparisons)
