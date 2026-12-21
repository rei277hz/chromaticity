"""Paired driver changes, control overlap and selection for the Warp and Tone study."""
from collections import Counter

import jax
import numpy as np

from . import control_scores as scores, control_sweeps, control_warp_tone as study, full, optimizer
from .control_trials import evaluate


def switched(theta, design, scene, mode, target, weights, halves):
    """Replay each other driver combination using exactly this training winner."""
    results = {}
    for other in study.BATCHES[design.geometry]:
        if other == design:
            continue
        _, coords = evaluate(theta, scene, mode, study, **other.options())
        results[other.key] = {part: optimizer.replay_loss(coords[mask] - target[mask], weights[mask])
                              for part, mask in halves.items()}
    return results


def overlap(settings, design, scene, mode, weights):
    """Project each secondary control onto the 18 Exposure, Density and Hue directions."""
    theta = np.asarray(settings)
    root_mass = np.sqrt(weights[:, None])

    def direction(i):
        tangent = np.zeros_like(theta)
        tangent[i] = 1.
        _, delta = jax.jvp(lambda t: study.render(t, scene, mode=mode, **design.options())[1],
                           (theta,), (tangent,))
        return (root_mass * np.asarray(delta)).ravel()

    anchors = np.arange(full.WARP.start, full.WARP.stop - 1).reshape(6, 5)
    primary = np.column_stack([direction(i) for i in anchors[:, :3].ravel()])
    names = design.names()
    return {names[i]: scores.projected_share(direction(i), primary) for i in anchors[:, 3:].ravel()}


def decision(ranking):
    """Favor direct midpoint edits inside the user-selected quality envelope."""
    best_loss = 100. + ranking[0]["mean_change_pct"]["holdout"]
    for row in ranking:
        loss = 100. + row["mean_change_pct"]["holdout"]
        row["gap_pct"] = scores.change(best_loss, loss)
        row["eligible"] = loss <= 1.01 * best_loss and not row["regressions"]
    for geometry in ("midpoint", "anchor"):
        for row in ranking:
            if row["eligible"] and row["design"].startswith(geometry + "-"):
                return row["design"]
    # Keep the original geometry. Accept a driver change only if all grades pass.
    return next(row["design"] for row in ranking
                if row["design"].startswith("matrix-") and not row["regressions"])


def comparisons(targets):
    """Compare each switch before and after refitting with the same reference."""
    rows = []
    for geometry, (hh, hj, jh, jj) in study.BATCHES.items():
        for before, after in ((hh, jh), (hh, hj), (hh, jj), (hj, jj), (jh, jj)):
            grades = {}
            for name, target in targets.items():
                a = target["designs"][before.key]["winner"]
                b = target["designs"][after.key]["winner"]
                reference = a["holdout"]["loss"]
                grades[name] = {
                    "frozen_pct": scores.change(reference, a["switched"][after.key]["holdout"]),
                    "refit_pct": scores.change(reference, b["holdout"]["loss"]),
                }

            def means(names):
                return {field: float(np.mean([grades[n][field] for n in names]))
                        for field in ("frozen_pct", "refit_pct")}

            rows.append({
                "geometry": geometry, "before": before.key, "after": after.key,
                "per_grade": grades, **means(grades),
                "stocks": {stock: means(names) for stock, names in scores._by_stock(targets).items()},
                "wins": sum(g["refit_pct"] < 0. for g in grades.values()),
            })
    return rows


def interactions(targets):
    """Difference of differences in percentage points of each geometry's HK/HK loss."""
    results = {}
    for geometry, batch in study.BATCHES.items():
        values = {}
        for name, target in targets.items():
            hh, hj, jh, jj = [target["designs"][d.key]["winner"]["holdout"]["loss"] for d in batch]
            values[name] = 100. * ((jj - jh) - (hj - hh)) / hh
        results[geometry] = {"per_grade": values, "mean": float(np.mean(list(values.values())))}
    return results


def summarize(report):
    search = report["search"]
    search["fixed"].pop("tone_hk_influence")
    search["controls"] = {key: group[0].names() for key, group in study.BATCHES.items()}
    search["warp_bounds"] = {
        key: {"lower": lo.tolist(), "upper": hi.tolist()} for key, (lo, hi) in study.BOUNDS.items()
    }
    search["limits"] = {"merged_black_level": [0., float(study.SCALES[0])],
                        "color_follows_contrast": [-1., 1.]}
    targets = report["targets"]
    for row in report["ranking"]:
        entries = [target["designs"][row["design"]] for target in targets.values()]
        row["termination"] = dict(Counter(s["termination"] for e in entries for s in e["starts"]))
        row["boundary_hits"] = dict(Counter(
            name for e in entries for side in (e["winner"]["bounds"] or {}).values() for name in side
        ))
        row["secondary_overlap"] = []
        for index in (0, 1):
            values = [value for e in entries for value in list(e["winner"]["overlap"].values())[index::2]
                      if value is not None]
            row["secondary_overlap"].append(float(np.median(values)) if values else None)
    report["recommended"] = decision(report["ranking"])
    report["driver_changes"] = comparisons(targets)
    report["interaction_pct_points"] = interactions(targets)
    report["hue_sweeps"] = control_sweeps.hue_sweeps()
