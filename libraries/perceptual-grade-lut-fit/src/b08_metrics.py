"""Matched B08 replay metrics for short and confirmation budgets."""
from functools import partial
from statistics import fmean

import numpy as np

from . import alt_order_run as run, b05_model, b06_report, b08_audit, b08_layout as layout, b08_model as model


def _standardized(design, reset, rows):
    """Measure the same full-strength displacement at reset and every effective crossover."""
    names = [(None, None)]
    levels = [design.saturation]
    if not np.allclose(reset["profile"]["effective_levels"], levels[0], atol=1.e-12, rtol=0.):
        raise ValueError("B08 reset has displaced saturation landmarks")
    for grade, w, fit in rows:
        theta = design.reset.copy()
        if design.crossover:
            theta[-1] = fit["settings"]["tonal_crossover"]
        v = fit["profile"]["effective_levels"]
        if not np.allclose(design.effective_levels(theta), v, atol=1.e-12, rtol=0.):
            raise ValueError(f"B08 crossover disagrees with plotted profile for {grade} / {w}")
        names.append((grade, w))
        levels.append(v)
    peaks = layout.peaks(levels)
    halves = []
    for name, values in zip(b05_model.HALVES, peaks.T, strict=True):
        i = int(values.argmax())
        grade, w = names[i]
        halves.append(dict(name=name, max_curvature=float(values[i]), curvature_grade=grade, curvature_weight=w))
    return dict(halves=halves, max_curvature=float(peaks.max()), reset=peaks[0].tolist())


def _omissions(pairs, budget):
    """Pair identical omitted start IDs. With four starts these retain three trials each."""
    starts, steps = budget
    expected = list(range(starts))

    def holdouts(fit):
        sensitivity = fit["sensitivity"]
        omit = sensitivity["omit"]
        single = omit[::-1] if starts == 2 else sensitivity.get("single", ())
        if (sorted(s["start"] for s in fit["starts"]) != expected
                or any(not 0 <= s["iterations"] <= steps for s in fit["starts"])
                or sorted(s["start"] for s in fit["audit"]["starts"]) != expected
                or len(single) != starts or len(omit) != starts
                or any(s["start"] not in (None, i) for i, s in enumerate(single))
                or any(s["start"] == i or s["start"] not in [None, *expected] for i, s in enumerate(omit))):
            raise ValueError("Unmatched B08 sensitivity starts")
        values = np.array([s["holdout"] for s in (*omit, *single)])
        if not np.isfinite(values).all() or values.min() <= 0.:
            raise ValueError("Invalid B08 sensitivity loss")
        return values[:starts]

    ratios = [holdouts(a) / holdouts(b) for a, b in pairs]
    return [100. * (fmean(column) - 1.) for column in zip(*ratios, strict=True)]


def metrics(code, design, reset, targets, reference, budget):
    """Summarize a frozen B08 candidate and a separately replayed, budget-matched reference."""
    starts, _ = budget
    if starts not in (2, 4) or tuple(budget) != model.budget(starts):
        raise ValueError("Unexpected B08 replay budget")
    if sorted(row["mode"] for row in targets.values()) != ["aces"] * 7 + ["xyz"] * 2:
        raise ValueError("Expected all nine B08 grades")
    rows = [(grade, w, t["orders"][code][w]) for grade, t in targets.items() for w in run.OBJECTIVES]
    pairs = [(fit, targets[grade]["orders"][reference][w]) for grade, w, fit in rows]
    omissions = _omissions(pairs, budget)
    standardized = _standardized(design, reset, rows)
    result = b06_report.metrics(code, design, reset, targets, reference,
                                model=model, domain=layout.Domain, budget=budget,
                                audit_summary=partial(b08_audit.summary, design=design))
    result.update(standardized=standardized, omission_pct=omissions,
                  headroom=float(layout.headroom(design.locations[0])))
    for name, value in zip(layout.NAMES[-2:], design.geometry_values, strict=True):
        result["landmarks"][name] = dict(value=value)
    return result
