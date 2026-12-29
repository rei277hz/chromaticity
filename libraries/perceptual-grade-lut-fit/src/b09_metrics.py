"""Paired raw scores, control counts, old-limit travel and inward costs for B09."""
from collections import Counter
import math
from statistics import median

import numpy as np

from . import a02_validation, alt_order_run as run, b01_report, b03_report, b08_layout, b08_metrics
from . import b09_layout as layout, b09_model, b09_starts, tone
from .a02_highlights import ROUNDTRIP_TOLERANCE


def active(r):
    return r["status"] not in ("inactive", "neutral")


def counts(cells):
    """Count each selected control at most once even when several tests fail."""
    live = [c for c in cells if active(c)]
    return dict(total=len(cells), active=len(live), inactive=sum(c["status"] == "inactive" for c in cells),
                neutral=sum(c["status"] == "neutral" for c in cells),
                near_only=sum(c["near"] and not c["problematic"] for c in live),
                **{k: sum(bool(c[k]) for c in live) for k in
                   ("exact", "blocked", "problematic", "near", "old_limit", "old_exhausted", "repeat")})


def stops(rows):
    by_name, by_scope, issues, crossings, alternates = {}, {}, [], [], []
    for grade, weight, f in rows:
        audit = f["audit"]
        for s in audit["starts"]:
            alternates.extend(r for r in s["controls"].values() if active(r))
        for name, r in audit["controls"].items():
            by_name.setdefault(name, []).append(r)
            by_scope.setdefault(r["scope"], []).append(r)
            if not active(r):
                continue
            if r["problematic"] or r["old_limit"]:
                event = dict(grade=grade, weight=weight, name=name, **{k: r[k] for k in (
                    "scope", "value", "unit", "exact", "blocked", "old_side", "old_exhausted", "travel",
                    "stage_travel", "chart_travel", "chart_rows", "repeat", "inward")})
                if r["problematic"]:
                    issues.append(event)
                if r["old_limit"]:
                    crossings.append(event)
    cells = [r for group in by_name.values() for r in group]
    controls = {k: counts(group) for k, group in by_name.items()}
    for name, group in by_name.items():
        inward = [r["inward"] for r in group if r["problematic"] and r["inward"]]
        costs = [r["holdout_pct"] for r in inward]
        controls[name].update(inward_median=median(costs) if costs else None,
                              inward_max=max(costs, default=None), inward_count=len(costs))
    return dict(**counts(cells), controls=controls, panels={k: counts(v) for k, v in by_scope.items()},
                events=issues, crossings=crossings, starts_exact=sum(r["exact"] for r in alternates),
                affected_pairs=len({(r["grade"], r["weight"]) for r in issues}))


def attempts(fits, budget):
    """Include rejected starts and the reset fallback in the optimizer accounting."""
    results = []
    for i in range(budget[0]):
        starts = [next(s for s in fit["starts"] if s["start"] == i) for fit in fits]
        results.append(dict(id=i, attempts=len(starts), selected=sum(f["start"] == i for f in fits),
                            rejected=sum(not s["feasibility"]["passed"] for s in starts),
                            at_cap=sum(s["iterations"] == budget[1] for s in starts),
                            terminations=dict(Counter(s["stop"] for s in starts))))
    return dict(by_start=results, reset_selected=sum(f["start"] is None for f in fits),
                rejected=sum(s["rejected"] for s in results), at_cap=sum(s["at_cap"] for s in results))


def check_fit(d, mode, f, weight, penalty):
    expected = {*a02_validation.STAGES, "color"}
    node_output = getattr(d, "node_output", False)
    if node_output:
        expected.remove("compression")
    if mode == "aces":
        expected.add("output")
    screens = f["screens"]
    rt = screens["open_roundtrip"]
    tolerance = getattr(d, "inverse_tolerance", ROUNDTRIP_TOLERANCE)
    valid = (all(s["passed"] for s in screens.values()) and f["profile"]["passed"]
             and f["diagnostics"]["passed"])
    if (screens.keys() != expected or valid != f["passed"] or not rt["analytic_outside_tone"]
            or (valid and (not f["profile"]["smooth"] or rt["max_error"] > tolerance))
            or f.get("penalty_weight", 0.) != penalty
            or not math.isclose(f["audit"]["base"]["holdout"], f["holdout"][weight]["loss"],
                                rel_tol=1.e-6, abs_tol=1.e-9)):
        raise ValueError(f"Inconsistent replay for {d.key} / {weight}")
    if node_output and mode == "aces":
        out = screens["output"]
        if (not out.get("forward_only") or out["chart"] != rt["chart"]
                or out["passed"] and not (out["legal"] and out["gradient_finite"] and out["synthetic"] > 0)):
            raise ValueError(f"Inconsistent forward Output check for {d.key} / {weight}")
    if tolerance != ROUNDTRIP_TOLERANCE:
        for name, s in screens.items():
            if name == "output":
                continue
            strict = s["strict"]
            peak = (s["max_error"], s.get("max_inverse_error", 0.))
            if (s["tolerance"] != tolerance or strict["tolerance"] != ROUNDTRIP_TOLERANCE
                    or s["passed"] and not all(x is not None and x <= tolerance for x in peak)
                    or strict["passed"] != (s["passed"] and max(peak) <= ROUNDTRIP_TOLERANCE)):
                raise ValueError(f"Inconsistent inverse verdict for {d.key} / {name}")
        if f["strict_passed"] != (valid and all(s["strict"]["passed"] for k, s in screens.items() if k != "output")):
            raise ValueError(f"Inconsistent strict replay for {d.key} / {weight}")
    if isinstance(d, b09_model.Design):
        for trial in [f, *f["starts"]]:
            if (trial["penalty_cost"] < 0. or (not penalty and trial["penalty_cost"])
                    or not math.isclose(trial["loss"] + trial["penalty_cost"], trial["objective"])):
                raise ValueError("Training objective leaked into raw scores")
    controls = f["audit"]["controls"]
    if controls.keys() != {d.names()[i] for i in np.flatnonzero(d.mask(mode))}:
        raise ValueError("Missing or extra slider audit")
    for r in controls.values():
        if ((node_output or len(f["starts"]) == 4) and active(r) and r["old_limit"] and not r["exact"]
                and not r["constrained"] and r["chart_rows"] != rt["chart"]):
            raise ValueError("Missing full-chart check at a widened limit")
        for key in ("travel", "stage_travel", "chart_travel"):
            values = np.asarray(r[key])
            if values.shape != (2,) or not np.all((values >= -1.e-12) & (values <= 1. + 1.e-12)):
                raise ValueError("Missing independent travel measurement")


def metrics(d, entry, reset, targets, budget):
    code = d.key
    ref = b09_starts.S3
    rows = [(g, w, t["orders"][code][w]) for g, t in targets.items() for w in run.OBJECTIVES]
    fits = [f for _, _, f in rows]
    for g, w, f in rows:
        check_fit(d, targets[g]["mode"], f, w, entry["penalty"])
    audit = stops(rows)
    scores = {k: b01_report._scores(targets, code, ref, k) for k in ("fit", "holdout", "validation")}
    holdout = scores["holdout"]
    pairs = [(f, targets[g]["orders"][ref][w]) for g, w, f in rows]
    peaks = layout.peaks(d)
    fitted = max((f["profile"]["max_curvature"] for f in fits if f["profile"]["passed"]), default=0.)
    floor = float(getattr(d, "source_floor", tone.LOWER[0]))
    domain = layout if isinstance(d, b09_model.Design) else b08_layout
    constants = len(domain.Domain(d, expanded=True).active)
    worst = max((holdout[w][w]["changes_pct"][g], g, w) for g, w, _ in rows)
    return dict(label=entry["label"], effective_design=d.fields(), penalty=entry["penalty"], parent=entry["parent"],
                controls={m: int(d.mask(m).sum()) for m in ("xyz", "aces")}, constants=constants,
                landmarks=b03_report.landmarks(d), placement_limits=domain.boundaries(d, expanded=True),
                headroom=math.log2(d.reset[9] / floor), source_floor=floor, shadow_reset=float(d.reset[9]),
                width=d.saturation[-1] - d.saturation[-2], full_curvatures=peaks.tolist(),
                fitted_curvature=fitted, curvature=max(float(peaks.max()), fitted),
                reset=reset["passed"], reset_checks=reset, passed_fits=sum(f["passed"] for f in fits),
                roundtrip=max((f["screens"]["open_roundtrip"]["max_error"] for f in fits if f["passed"]),
                              default=None),
                pressure=audit["problematic"], near=audit["near_only"], audit=audit,
                attempts=attempts(fits, budget), feasibility=b03_report._feasibility(fits),
                shape=b03_report._shape(fits, d), omission_pct=b08_metrics._omissions(pairs, budget),
                scores=scores, holdout=holdout["joint_change_pct"], photo=holdout["photo"]["photo"]["mean_change_pct"],
                worst=worst[0], worst_grade=worst[1], worst_weight=worst[2],
                validation=scores["validation"]["joint_change_pct"])
