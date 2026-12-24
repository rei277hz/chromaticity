"""Independent holdout selection and per-change evidence for the rounded F9 study."""
from dataclasses import replace
from math import isfinite
from statistics import fmean

from . import f9_layout as layout, f9_model as model, f9_round, warp_report as scores


REFERENCE = f9_round.REFERENCE
FINALISTS = 12
EPS = 1.e-12


def work(costs, code):
    views = {}
    for name, (device, paths) in scores.VIEWS.items():
        def measure(scale):
            base = scores._work(costs[REFERENCE], device, paths, scale)
            cost = scores._work(costs[code], device, paths, scale)
            return dict(cost=cost, savings_pct=100. * (base - cost) / base)
        views[name] = dict(**measure(None), sensitivity={s: measure(s) for s in ("half", "double")},
                           setup=sum(costs[code][p]["setup"][device] for p in paths))
    return views


def complexity(d):
    # Only variable joins differ between these models. Count nonidentity
    # signed Black segments. The linear + quadratic curve has one extra.
    return len(layout.independent(d)), 3 if d.black == "current" else 2


def reverts(design):
    for tag in design.ranges:
        yield tag, replace(design, ranges=tuple(t for t in design.ranges if t != tag))
    if design.floor < .1:
        yield "floor", replace(design, floor=.1)


def include_ablations(chosen):
    entries = list(chosen)
    existing = {model.Design.read(item["design"]): item["code"] for item in entries}
    for item in chosen:
        design = model.Design.read(item["design"])
        for _, reverted in reverts(design):
            if reverted not in existing:
                code = f"A{len(entries) - len(chosen) + 1:02d}"
                entries.append(f9_round.candidate(code, "Ablation", reverted, item["placement"]))
                existing[reverted] = code
    return entries


def finalists(entries, targets, costs):
    """Freeze the final portfolio before reading any 512 chart or score."""
    controls = [item for item in entries if item["role"] in ("Reference", "Continuous")]
    ranked = []
    for item in entries:
        code = item["code"]
        h = scores._scores(targets, code, REFERENCE, "holdout")
        metrics = dict(change=h["joint_change_pct"], worst=h["worst_diagonal_grade_pct"],
                       savings=min(v["savings_pct"] for v in work(costs, code).values()))
        ranked.append(dict(item, **metrics))

    def priority(r):
        return r["savings"] < -5. - EPS, r["change"], r["worst"], r["code"]

    ranked.sort(key=priority)
    rounded = [r for r in ranked if r["role"] in ("Grouped", "Nearest")]
    order = f9_round.family_order(rounded, FINALISTS - len(controls))
    by_code = {item["code"]: item for item in entries}
    selected = controls + [by_code[r["code"]] for r in order]
    return include_ablations(selected), [
        {k: r[k] for k in ("code", "change", "worst", "savings")} for r in ranked]


def supported(item, design):
    """Check interior placement first, then grid support only for rounded models."""
    p = item["placement"]
    if not p:
        return ["Missing continuous parent"]
    expanded = p["expanded"]
    parent = replace(design, locations=tuple(p["locations"]), shapes=tuple(p["shapes"]))
    if (p["boundaries"] or layout.boundaries(parent, expanded=expanded)
            or layout.boundaries(design, expanded=expanded)):
        return ["Unresolved search boundary"]
    if (parent.shapes != design.shapes
            or any(x not in values for x, values in zip(design.shapes, layout.SHAPES, strict=True))):
        return ["Unsupported arithmetic shape"]
    if item["role"] == "Continuous":
        return [] if parent == design else ["Mismatched continuous placement"]
    if design != layout.snap(design, expanded=expanded):
        return ["Unsupported rounding"]
    pairs = item["neighbors"]
    if (sorted(r["index"] for r in pairs) != list(layout.independent(design))
            or any(None in layout.neighbors(design, r["index"], expanded=expanded)
                   or any(not isfinite(r[k]) or r[k] <= 0. for k in ("lower", "upper")) for r in pairs)):
        return ["Missing two-sided grid evidence"]
    return []


def guard(part, name):
    reasons = []
    if part["joint_change_pct"] > 1. + EPS:
        reasons.append(f"{name} mean exceeds 1%")
    if part["worst_diagonal_grade_pct"] > 5. + EPS:
        w = max(scores.paired.WEIGHTS, key=lambda w: part[w][w]["worst_change_pct"])
        reasons.append(f"{name} regression exceeds 5% on {part[w][w]['worst_grade']} / {w}")
    return reasons


def _paired(targets, code, reverted, chart):
    return scores._scores(targets, code, reverted, chart)["joint_change_pct"]


def matched_scores(targets, code, chart):
    part = scores._scores(targets, code, REFERENCE, chart)
    part["mean_delta_e_squared"] = fmean(part[w][w]["loss"] for w in scores.paired.WEIGHTS)
    return part


def _row(item, targets, costs, entries):
    code = item["code"]
    design = model.Design.read(item["design"])
    views = work(costs, code)
    constants, branches = complexity(design)
    failures = []
    grid_parent = None
    if item["role"] in ("Grouped", "Nearest", "Continuous"):
        failures.extend(supported(item, design))
    elif item["role"] == "Ablation":
        # Reversions borrow only the parent's measured grid. Their grade
        # controls and numerical screens come from an independent refit.
        for source, parent in entries.items():
            if (parent["role"] in ("Grouped", "Nearest") and parent["placement"] == item["placement"]
                    and any(d == design for _, d in reverts(source)) and not supported(parent, source)):
                grid_parent = parent["code"]
                failures.extend(supported(dict(item, neighbors=parent["neighbors"]), design))
                break
        else:
            failures.append("Missing supported rounded parent")
    elif item["role"] != "Reference":
        raise ValueError("Unrecognized F9 comparison role")
    if design.mask("xyz").sum() > 62 or design.mask("aces").sum() > 66:
        failures.append("Control count exceeds F9-044")
    if design.order != "XTBNSCE":
        failures.append("Unexpected processing order")
    for failure in scores._failures(targets, code):
        stages = ", ".join(failure["stages"])
        failures.append(f'{failure["grade"]} / {failure["training"]} failed {stages}')
    # Keep numerical, structural and placement failures separate from the
    # quality limits. A fallback cannot waive the former.
    safe = not failures
    if item["role"] in ("Reference", "Continuous", "Ablation"):
        failures.append(f'{item["role"]} comparison only')
    for name, view in views.items():
        if view["savings_pct"] < -5. - EPS:
            failures.append(f"{name} exceeds 105% work")
    parts = {p: matched_scores(targets, code, p) for p in ("fit", "holdout", "validation")}
    failures.extend(guard(parts["holdout"], "256"))
    failures.extend(guard(parts["validation"], "512"))
    checks = {}
    if item["role"] != "Ablation":
        for tag, reverted in reverts(design):
            other = entries[reverted]["code"]
            values = {p: _paired(targets, code, other, p) for p in ("holdout", "validation")}
            checks[tag] = dict(code=other, **values)
            if max(values.values()) > -.5 + EPS:
                failures.append(f"{tag} gains less than 0.5% on at least one chart")
    return dict(**{k: item[k] for k in ("code", "role", "grid", "placement", "neighbors")},
                grid_parent=grid_parent, constants=constants, branches=branches, boundaries=layout.boundaries(
                    design, expanded=bool(item["placement"] and item["placement"]["expanded"])),
                ablations=checks, failures=failures, eligible=not failures, safe=safe, views=views,
                mean_savings_pct=fmean(v["savings_pct"] for v in views.values()), **parts)


def _leader(ranking, part, metric="joint_change_pct"):
    pool = (r for r in ranking if r["safe"] and r["role"] in ("Grouped", "Nearest", "Ablation", "Slope"))
    winner = min(pool, key=lambda r: (r[part][metric], r["code"]), default=None)
    return winner["code"] if winner else None


def leaders(ranking, *, metric="joint_change_pct"):
    """Report both rounded minima, including matched controls. Keep 512 descriptive."""
    return {part: _leader(ranking, part, metric) for part in ("holdout", "validation")}


def recommend(ranking):
    def loss(r):
        return 1. + r["holdout"]["joint_change_pct"] / 100.

    def simplicity(r):
        return r["constants"], r["branches"], -r["mean_savings_pct"], loss(r), r["code"]

    passed = [r for r in ranking if r["eligible"]]
    if not passed:
        return dict(best=None, balanced=None, simplest=None, retained=_leader(ranking, "holdout"))
    best = min(passed, key=loss)
    close = [r for r in passed if loss(r) <= 1.01 * loss(best) + EPS]
    balanced = min(close, key=simplicity)["code"]
    return dict(best=best["code"], balanced=balanced, simplest=min(passed, key=simplicity)["code"],
                retained=balanced)


def summarize(entries, targets, costs):
    by_design = {model.Design.read(r["design"]): r for r in entries}
    if (len(by_design) != len(entries) or len(costs) != len(entries)
            or by_design[model.BASELINE]["code"] != REFERENCE or costs.keys() != {r["code"] for r in entries}
            or sorted(t["mode"] for t in targets.values()) != ["aces"] * 7 + ["xyz"] * 2
            or any(t["orders"].keys() != costs.keys() for t in targets.values())):
        raise ValueError("Incomplete F9 comparison")
    ranking = [_row(r, targets, costs, by_design) for r in entries]
    ranking.sort(key=lambda r: (r["holdout"]["joint_change_pct"], r["code"]))
    return dict(reference=REFERENCE, designs={r["code"]: r["design"] for r in entries}, targets=targets,
                costs=costs, ranking=ranking, recommendations=recommend(ranking), leaders=leaders(ranking),
                raw_leaders=leaders(ranking, metric="mean_delta_e_squared"))

