"""Select one-pass Toning models using matched 256 holdouts and four work budgets."""
from math import ceil, isclose
from statistics import fmean

from . import control_toning, warp_report as warp


REFERENCE = "f9-044"
HISTORICAL = "split"
CONTROLS = {"exact": REFERENCE, "integrated": "integrated-f9-044"}
PIXELS = {"preview": 512 * 512, "hd": 1920 * 1080, "4k": 3840 * 2160}
ORDER_PARENTS = 4
FINALISTS = 12
COST_LIMIT = 1.05
SIMPLICITY_MARGIN = 1.03
_EPS = 1.e-12


def _view(row, costs, device, paths, scale=None, *, lookup=False):
    def measure(key):
        trace = costs[key]
        if not lookup:
            return warp._work(trace, device, paths, scale)
        weight = warp.warp_cost.WEIGHTS[device]["lookup"]
        reads = sum(trace[p].get("counts", {}).get("lookup", 0) for p in paths)
        delta = -.5 if scale == "half" else 1.
        return warp._work(trace, device, paths, None) + delta * weight * reads

    work, ref = measure(row["code"]), measure(REFERENCE)
    # The exception requires strictly more than 20% savings in this view.
    limit = 10. if 5 * work < 4 * ref else 5.
    within = work <= COST_LIMIT * ref
    return {"cost": work, "savings_pct": 100. * (ref - work) / ref, "limit_pct": limit,
            "within_budget": within,
            "eligible": within and row["passed"] and row["holdout"]["worst_diagonal_grade_pct"] <= limit + _EPS,
            "robust": within and row["passed"] and row["holdout"]["worst_grade_pct"] <= limit + _EPS}


def evaluate(targets, code, costs):
    """Evaluate a single candidate during the greedy search without using validation data."""
    failures = warp._failures(targets, code)
    row = {"code": code, "passed": not failures, "failures": failures, "views": {},
           "holdout": warp._scores(targets, code, REFERENCE, "holdout")}
    for name, (device, paths) in warp.VIEWS.items():
        row["views"][name] = {
            **_view(row, costs, device, paths),
            "setup": sum(costs[code][path]["setup"][device] for path in paths),
            "sensitivity": {scale: _view(row, costs, device, paths, scale) for scale in ("half", "double")},
            "lookup_sensitivity": {scale: _view(row, costs, device, paths, scale, lookup=True)
                                   for scale in ("half", "double")},
        }
    views = row["views"].values()
    row["eligible"] = all(v["eligible"] for v in views)
    row["mean_savings_pct"] = fmean(v["savings_pct"] for v in views)
    return row


def _joint(row):
    return row["holdout"]["joint_change_pct"]


def _simple(row):
    return row["sliders"], -row["mean_savings_pct"], _joint(row), row["code"]


def _recommend(rows):
    eligible = [r for r in rows if r["eligible"]]
    if not eligible:
        return dict.fromkeys(("best", "balanced", "simplest"))
    best = min(eligible, key=lambda r: (_joint(r), _simple(r)))
    # Apply the margin to the joint loss ratio, not its signed percentage change.
    limit = SIMPLICITY_MARGIN * (100. + _joint(best))
    close = [r for r in eligible if 100. + _joint(r) <= limit + _EPS]
    return {"best": best["code"], "balanced": min(close, key=_simple)["code"],
            "simplest": min(eligible, key=_simple)["code"]}


def _shortlist(rows, designs, count, control):
    """Reserve each family's control and both Hue laws. A fit consumes one slot."""
    if count == 0:
        return {}
    keys = {r["fit_key"] for r in rows}
    if control not in keys or count not in (ORDER_PARENTS, FINALISTS) or len(keys) < count:
        raise ValueError("Expected four order parents or twelve distinct finalists")
    reasons = {}
    selected = set()

    def take(reason, pool, criterion=_joint):
        # An ineligible model can be measured again, but cannot be recommended.
        if len(reasons) == count:
            return
        choices = [r for r in pool if r["fit_key"] not in selected]
        if choices:
            row = min(choices, key=lambda r: (not r["eligible"], not r["passed"], len(r["failures"]),
                                              criterion(r), _joint(r), -r["mean_savings_pct"], r["code"]))
            reasons[row["code"]] = reason if row["eligible"] else "diagnostic " + reason
            selected.add(row["fit_key"])

    def overrun(row):
        views = row["views"].values()
        return max(row["holdout"]["worst_diagonal_grade_pct"] - min(v["limit_pct"] for v in views),
                   -5. - min(v["savings_pct"] for v in views))

    take("reference" if control == REFERENCE else "integrated control",
         [r for r in rows if r["fit_key"] == control], overrun)
    eligible = [r for r in rows if r["eligible"]]
    for hue in ("linear", "rational"):
        take(hue + " Hue", [r for r in eligible if designs[r["code"]]["hue"] == hue])
    for hue in ("linear", "rational"):
        if all(designs[c]["hue"] != hue for c in reasons):
            take(hue + " Hue", [r for r in rows if designs[r["code"]]["hue"] == hue], overrun)

    if count == FINALISTS:
        for role, code in _recommend(rows).items():
            take(role, [r for r in eligible if r["code"] == code])
        take("lowest mean work", eligible, lambda r: -r["mean_savings_pct"])
        take("unreduced order", [r for r in eligible if not designs[r["code"]]["edits"]])
        take("combined edits", [r for r in eligible if len(designs[r["code"]]["edits"]) > 1])
        take("single edit", [r for r in eligible if len(designs[r["code"]]["edits"]) == 1])
    for row in rows:
        if row["eligible"]:
            take("joint loss", [row])

    # If no initial simplification clears the strict guard, preserve useful
    # experiments for the longer solves and label them as diagnostics.
    passing = [r for r in rows if r["passed"] and r["fit_key"] not in selected]
    if count == FINALISTS:
        for edits, label in ((0, "unreduced order"), (1, "single edit"), (2, "combined edits")):
            group = [r for r in passing if min(2, len(designs[r["code"]]["edits"])) == edits]
            take(label, group)
            take(label + " closest to limits", group, overrun)
    take("joint loss", passing)
    for row in sorted(passing, key=lambda r: (overrun(r), _joint(r), r["code"])):
        take("closest to limits", [row])
    # A family whose tables all failed the accuracy check still needs the
    # same full-budget observations. Keep numerical failures diagnostic.
    while len(reasons) < count:
        take("numerical failure", rows, overrun)
    return reasons


def _frontiers(rows):
    frontiers = {}
    for name in warp.VIEWS:
        for scenario, scale in ((None, None), ("sensitivity", "half"), ("sensitivity", "double"),
                                ("lookup_sensitivity", "half"), ("lookup_sensitivity", "double")):
            items = {}
            for row in rows:
                view = row["views"][name]
                items[row["code"]] = view if scale is None else view[scenario][scale]
            points = [(_joint(r), items[r["code"]]["cost"]) for r in rows if items[r["code"]]["eligible"]]
            for row in rows:
                view = items[row["code"]]
                loss, cost = _joint(row), view["cost"]
                view["pareto"] = view["eligible"] and not any(
                    x <= loss and y <= cost and (x < loss or y < cost) for x, y in points)
            if scale is None:
                frontiers[name] = [code for code, item in items.items() if item["pareto"]]
    return frontiers


def _families(designs, targets):
    """Resolve both integrated implementations to their common analytical fit."""
    pairs = {}
    for code, design in designs.items():
        if code == HISTORICAL:
            continue
        family = design.get("tone_family", "exact")
        kind = design.get("implementation", "exact")
        if family == "exact" and kind == "exact":
            continue
        if family != "integrated" or kind not in ("inverse-table", "paired-table"):
            raise ValueError(f"Unknown Tone implementation for {code}")
        screens = [fit["screens"].get("lookup") for t in targets.values() for fit in t["orders"][code].values()]
        if None in screens or not design["table"]["passed"] and all(s["passed"] for s in screens):
            raise ValueError(f"Missing or inconsistent lookup checks for {code}")
        pair = pairs.setdefault(design["fit_key"], {})
        if kind in pair:
            raise ValueError("Duplicate integrated implementation")
        pair[kind] = code
    for pair in pairs.values():
        if pair.keys() != {"inverse-table", "paired-table"}:
            raise ValueError("Both implementations of each integrated fit are required")
        a, b = map(designs.get, pair.values())
        if any(a[key] != b[key] for key in ("locations", "order", "hue", "edits", "controls")):
            raise ValueError("Mismatched integrated design settings")
    return pairs


def _setup(row, design, costs, analytical):
    """Amortize one table build across a frame, including both open directions."""
    table = design.get("table")
    paired = row["implementation"] == "paired-table"
    for name, (device, paths) in warp.VIEWS.items():
        view = row["views"][name]
        if table and (paired or "inverse" in paths):
            view["setup"] += table["setup"][device]
        view["amortized"] = {key: view["cost"] + view["setup"] / n for key, n in PIXELS.items()}
    row["break_even_pixels"] = None
    if paired:
        before, after = costs[analytical]["open"], costs[row["code"]]["open"]
        row["break_even_pixels"] = {}
        for device in ("cpu", "gpu"):
            saved = before[device] - after[device]
            extra = after["setup"][device] + table["setup"][device] - before["setup"][device]
            row["break_even_pixels"][device] = max(1, ceil(extra / saved)) if saved > 0 else None


def _lookup(targets, code, refined):
    records = [fit["lookup"] for t in targets.values() for fit in t["orders"][code].values()]
    summary = {}
    for prefix in (("", "validation_") if refined else ("",)):
        for field, reduce in (("max_delta_e", max), ("mean_delta_e", fmean)):
            name = prefix + field
            values = [r[name] for r in records]
            summary[name] = None if None in values else reduce(values)
    return summary


def summarize(targets, designs, costs, refined=False, *, next_count=None, families=None):
    if REFERENCE not in designs or designs.keys() != costs.keys():
        raise ValueError("Expected F9-044 and a cost trace for every model")
    if (sorted(t["mode"] for t in targets.values()) != ["aces"] * 7 + ["xyz"] * 2
            or any(t["orders"].keys() != designs.keys() for t in targets.values())):
        raise ValueError("Expected all designs on two open and seven display grades")
    for target in targets.values():
        for pair in target["orders"].values():
            if pair.keys() != set(warp.paired.WEIGHTS) or any(("validation" in f) != refined for f in pair.values()):
                raise ValueError("Incomplete or unexpected weighting or validation data")
    pairs = _families(designs, targets)
    if families is None:
        families = tuple(CONTROLS) if pairs else ("exact",)
    if not families or len(set(families)) != len(families) or set(families) - CONTROLS.keys():
        raise ValueError("Invalid Tone families")
    rows = []
    for code, design in designs.items():
        if code == HISTORICAL:
            continue
        row = evaluate(targets, code, costs)
        row["tone_family"] = design.get("tone_family", "exact")
        row["fit_key"] = design.get("fit_key", code)
        row["implementation"] = design.get("implementation", "exact")
        analytical = pairs[row["fit_key"]]["inverse-table"] if row["tone_family"] == "integrated" else None
        _setup(row, design, costs, analytical)
        row["sliders"] = design["controls"]["aces"]
        row["fit"] = warp._scores(targets, code, REFERENCE, "fit")
        row["max_slope_jump"] = max(
            (check["max_slope_jump"] for target in targets.values()
             for fit in target["orders"][code].values() for check in fit["screens"].values()
             if check.get("max_slope_jump") is not None), default=None)
        rows.append(row)
    rows.sort(key=lambda r: (_joint(r), r["code"]))
    reasons, leaders = {}, {}
    for family in families:
        pool = [r for r in rows if r["tone_family"] == family]
        leaders[family] = _recommend(pool)
        count = next_count
        if count is None:
            count = FINALISTS if any(designs[r["code"]]["edits"] for r in pool) else ORDER_PARENTS
        reasons.update(_shortlist(pool, designs, 0 if refined else count, CONTROLS[family]))
    data = {"reference": REFERENCE, "refined": refined, "targets": targets, "designs": designs, "costs": costs,
            "weights": warp.warp_cost.WEIGHTS, "ranking": rows, "pareto": _frontiers(rows),
            "pixels": PIXELS, "family_recommendations": leaders,
            "recommendations": _recommend(rows), "next": list(reasons), "reasons": reasons}
    balanced = data["recommendations"]["balanced"]
    data["tone"] = None
    if balanced is not None:
        chosen = designs[balanced]
        data["tone"] = {"code": balanced, "implementation": chosen.get("implementation", "exact"),
                        "cells": chosen["table"]["cells"] if chosen.get("table") else None}
    # No historical or validation score can change advancement, flags or rank.
    parts = ("fit", "holdout", "validation") if refined else ("fit", "holdout")
    for row in rows:
        code = row["code"]
        if refined:
            row["validation"] = warp._scores(targets, code, REFERENCE, "validation")
        row["historical"] = None
        if HISTORICAL in designs:
            row["historical"] = {p: warp._scores(targets, code, HISTORICAL, p) for p in parts}
        row["approximation"], row["lookup"] = None, None
        if row["tone_family"] == "integrated":
            analytical = pairs[row["fit_key"]]["inverse-table"]
            row["approximation"] = {p: warp._scores(targets, code, analytical, p) for p in parts}
            row["lookup"] = _lookup(targets, code, refined)
    return data


def _status(row):
    issues = []
    if not row["passed"]:
        issues.append("numerical")
    if any(not v["within_budget"] for v in row["views"].values()):
        issues.append("work")
    if any(row["holdout"]["worst_diagonal_grade_pct"] > v["limit_pct"] + _EPS for v in row["views"].values()):
        issues.append("grade")
    return ", ".join(issues) or "eligible"


def _worst(scores):
    w = max(warp.paired.WEIGHTS, key=lambda k: scores[k][k]["worst_change_pct"])
    return scores[w][w]["worst_grade"], w


def _quality(data, part):
    lines = ["| Model | Photo | Uniform | Joint | P→U | U→P | Worst matched grade | Worst |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    for row in data["ranking"]:
        scores = row[part]
        values = [scores[t][s]["mean_change_pct"] for t, s in warp.paired.CELLS]
        values.insert(2, scores["joint_change_pct"])
        detail = " | ".join(f"{x:+.2f}%" for x in values)
        grade, weight = _worst(scores)
        name = f"{grade} {weight}" if row["code"] != REFERENCE else "all tied"
        lines.append(f'| `{row["code"]}` | {detail} | {name} | {scores["worst_diagonal_grade_pct"]:+.2f}% |')
    return lines


def _validation(data):
    lines = ["## Independent 512 chart", "",
             "The 256 holdout determined the ranking, eligibility and recommendations before this replay.",
             "", *_quality(data, "validation"), "",
             "### Largest regional increases on the worst matched grade", "",
             "Each contribution is a change in percentage points of that grade’s total reference error. "
             "The JSON contains the full breakdown by region.", "",
             "| Model | Grade | Weight | Region | Contribution |", "|---|---|---|---|---:|"]
    for row in data["ranking"]:
        code = row["code"]
        if code == REFERENCE:
            continue
        grade, weight = _worst(row["validation"])
        orders = data["targets"][grade]["orders"]
        ref, candidate = orders[REFERENCE][weight], orders[code][weight]
        before, after = ref["validation_regions"], candidate["validation_regions"]
        if before.keys() != after.keys():
            raise ValueError("Validation regions must match across models")
        changes = {k: 100. * (after[k]["contribution"] - v["contribution"]) / ref["validation"][weight]["loss"]
                   for k, v in before.items()}
        if not isclose(sum(changes.values()), row["validation"]["worst_diagonal_grade_pct"], abs_tol=1.e-8):
            raise ValueError("Regional contributions do not sum to the change in matched loss")
        region = max(changes, key=changes.get)
        lines.append(f'| `{code}` | {grade} | {weight} | {region} | {changes[region]:+.2f} |')
    lines += ["", "### Matched mean squared ΔE by grade", "",
              "| Model | Grade | 256 photo | 256 uniform | 512 photo | 512 uniform |", "|---|---|---:|---:|---:|---:|"]
    for row in data["ranking"]:
        code = row["code"]
        for name, target in data["targets"].items():
            fits = target["orders"][code]
            values = " | ".join(f'{fits[w][part][w]["loss"]:.5g}' for part in ("holdout", "validation")
                                for w in warp.paired.WEIGHTS)
            lines.append(f"| `{code}` | {name} | {values} |")
    return lines


def _landmarks(data):
    lines = ["## Shared landmarks", "",
             "Brightness values use J_A except for the Tone peak in nits. Dashes mark inactive settings.",
             "", "| Model | Tone | Toning | Shadow transition | Black fade | Tone peak | Toning peak | Black join | Pivot |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in data["ranking"]:
        code = row["code"]
        d = data["designs"][code]
        a, b, x, y, z, shadow, fade, peak, high, join, pivot = d["locations"]
        edits = set(d["edits"])
        values = [f"{a:.3f}, {b:.3f}",
                  ", ".join(f"{v:.3f}" for v in ((x, z) if "drop-middle" in edits else (x, y, z))),
                  "—" if "comp-slope-zero" in edits else f"{shadow:.3f}",
                  "—" if "drop-black" in edits else f"{fade:.3f}", f"{control_toning.nits(peak):.3f}",
                  "—" if edits.intersection(("tint-white", "tint-extend")) else f"{high:.3f}",
                  "—" if "drop-black" in edits else f"{join:.4f}",
                  "—" if "sat-gain" in edits else f"{pivot:.4f}"]
        lines.append(f'| `{code}` | ' + " | ".join(values) + " |")
    return lines


def _number(value):
    return "—" if value is None else f"{value:.5g}"


def _tables(data):
    integrated = [r for r in data["ranking"] if r["tone_family"] == "integrated"]
    if not integrated:
        return []
    lines = ["## Integrated Tone approximation", "",
             "The inverse-table path evaluates the analytical forward curve. The paired path samples both "
             "directions. Each pair uses one fit. Penalty measures the change in joint squared ΔE against "
             "that fit’s analytical forward evaluation. The ΔE columns compare the two rendered results.", "",
             "| Model | Chart | Penalty | Mean ΔE | Max ΔE |", "|---|---|---:|---:|---:|"]
    for row in integrated:
        if row["implementation"] == "paired-table":
            parts = [("holdout", "")]
            if data["refined"]:
                parts.append(("validation", "validation_"))
            for part, prefix in parts:
                penalty = row["approximation"][part]["joint_change_pct"]
                mean = _number(row["lookup"][prefix + "mean_delta_e"])
                maximum = _number(row["lookup"][prefix + "max_delta_e"])
                lines.append(f'| `{row["code"]}` | {part} | {penalty:+.5g}% | {mean} | {maximum} |')
    lines += ["", "### Table accuracy and setup", "",
              "FP32 and elasticity errors use absolute error divided by max(1, |reference|). "
              "Build work and storage are maxima across the 18 settings. Break-even gives the minimum open forward pixel count "
              "to recover paired table setup against the corresponding analytical forward path. A dash means "
              "the comparison does not apply or per-pixel work does not decrease.", "",
              "| Model | Tested cells | Cells | Bytes | FP32 | Elasticity | Checks | Build CPU / GPU | Break-even CPU / GPU |",
              "|---|---|---:|---:|---:|---:|---|---:|---:|"]
    for row in integrated:
        code = row["code"]
        table = data["designs"][code]["table"]
        setup = table["setup"]
        tested = ", ".join(map(str, table["tested_cells"]))
        status = "passed" if table["passed"] else "failed"
        crossover = row["break_even_pixels"]
        pixels = " / ".join(str(crossover[d] or "—") for d in ("cpu", "gpu")) if crossover else "—"
        lines.append(f'| `{code}` | {tested} | {table["cells"]} | {table["bytes"]} | {_number(table["fp32_error"])} | '
                     f'{_number(table["elasticity_error"])} | {status} | {setup["cpu"]:g} / {setup["gpu"]:g} | {pixels} |')
    lines += ["", "### Lookup work", "",
              "| Model | Path | Scalar reads | Packed fetches | Dependent reads |", "|---|---|---:|---:|---:|"]
    for row in integrated:
        code = row["code"]
        table = data["designs"][code]["table"]
        for path in ("display", "open", "inverse"):
            lines.append(f'| `{code}` | {path} | {table["reads"][path]} | {table["packed_fetches"][path]} | '
                         f'{table["dependent_reads"][path]} |')
    lines += ["", "### Quintic reference", "",
              "Compare the forward remap alone, excluding Shadow Contrast and Follow. The quintic error "
              "is the maximum across the 18 settings. The last column gives the paired table’s remap work.", "",
              "| Fit | Quintic cells | Bytes | FP32 | Quintic CPU / GPU | Checks | Paired CPU / GPU |",
              "|---|---:|---:|---:|---:|---|---:|"]
    for row in integrated:
        if row["implementation"] == "paired-table":
            q = data["designs"][row["code"]]["table"]["quintic"]
            trace = data["designs"][row["code"]]["table"].get("remap", {}).get("forward")
            work = f'{trace["cpu"]:g} / {trace["gpu"]:g}' if trace else "—"
            lines.append(f'| `{row["fit_key"]}` | {q["cells"]} | {q["bytes"]} | {_number(q["forward"])} | '
                         f'{q["cpu"]:g} / {q["gpu"]:g} | {"passed" if q["passed"] else "failed"} | {work} |')
    return lines + [""]


def _work(data):
    lines = ["## Forward and inverse work per pixel", "",
             "Each pair shows CPU / GPU estimates. Preview uses 512×512, HD uses 1920×1080 and 4K uses "
             "3840×2160. Frame averages include one setup per view. Only the pixel work enters the budget.", "",
             "| Model | Open forward | Open inverse | View | Setup | Preview | HD | 4K |",
             "|---|---:|---:|---|---:|---:|---:|---:|"]
    for row in data["ranking"]:
        code = row["code"]
        paths = data["costs"][code]
        passes = " | ".join(f'{paths[p]["cpu"]:g} / {paths[p]["gpu"]:g}' for p in ("open", "inverse"))
        for name in warp.PATHS:
            cpu, gpu = (row["views"][d + "_" + name] for d in ("cpu", "gpu"))
            frames = " | ".join(f'{cpu["amortized"][k]:.2f} / {gpu["amortized"][k]:.2f}' for k in PIXELS)
            lines.append(f'| `{code}` | {passes} | {name} | {cpu["setup"]:g} / {gpu["setup"]:g} | {frames} |')
    lines += ["", "## Sensitivity to operation weights", "",
             "Each cell counts eligible models after scaling all non-unit weights or just the lookup weight. "
             "The final column shows the models on the quality versus work frontier at default weights.", "",
             "| View | Half | Default | Double | Lookup half | Lookup double | Frontier |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for view, codes in data["pareto"].items():
        views = [r["views"][view] for r in data["ranking"]]
        counts = [sum((v if scale is None else v["sensitivity"][scale])["eligible"] for v in views)
                  for scale in ("half", None, "double")]
        counts.extend(sum(v["lookup_sensitivity"][s]["eligible"] for v in views) for s in ("half", "double"))
        names = ", ".join(f"`{c}`" for c in codes) or "none"
        lines.append(f"| {view} | " + " | ".join(map(str, counts)) + f" | {names} |")
    if data["refined"]:
        lines.extend(["", "## Work by stage", "",
                      "Setup work can be shared across pixels. ACES is outside the measured Grade.", ""])
        for row in data["ranking"]:
            code = row["code"]
            lines += [f"<details><summary>{code}</summary>", "",
                      "| Pass | Stage | Operations | CPU | GPU | CPU setup | GPU setup |",
                      "|---|---|---:|---:|---:|---:|---:|"]
            for path in ("display", "open", "inverse"):
                trace = data["costs"][code][path]
                for name, stage in [*trace["stages"].items(), ("Total", trace)]:
                    lines.append(f'| {path} | {name} | {stage["operations"]} | {stage["cpu"]:g} | {stage["gpu"]:g} | '
                                 f'{stage["setup"]["cpu"]:g} | {stage["setup"]["gpu"]:g} |')
            lines += ["", "</details>", ""]
    return lines


def markdown(data):
    rows = data["ranking"]
    lines = [
        "# Tone implementations with one-pass Toning", "",
        "Percentages compare mean squared modCAM16 UCS ΔE with F9-044 for each grade at matching training "
        "and scoring weights. Lower is better. Joint gives the nine grades equal weight and averages the "
        "photo-weighted and uniform changes. P→U and U→P measure performance under a different weighting.", "",
        "Eligibility requires numerical success and no more than 5% additional work in each of the four "
        "CPU and GPU estimates. Worst matched holdout regression may reach 5%, or 10% for a view saving "
        "strictly more than 20%. The estimates count weighted operations per pixel. Open sums forward and inverse.", "",
        "## Choices on the 256 holdout", "",
        "The balanced choice minimizes display sliders within 3% of the best eligible joint loss ratio. "
        "The simplest choice minimizes sliders among all eligible models. Ties favor lower mean relative "
        "work across the four views, then lower loss.", "",
    ]
    for role, code in data["recommendations"].items():
        lines.append(f'- {role.title()} — ' + (f"`{code}`" if code else "no eligible model"))
    tone = data["tone"]
    if tone:
        cells = f' with {tone["cells"]} cells' if tone["cells"] is not None else ""
        lines.append(f'- Balanced Tone — {tone["implementation"]}{cells}')
    if "integrated" in data["family_recommendations"]:
        lines += ["", "| Family | Best | Balanced | Simplest |", "|---|---|---|---|"]
        for name, leaders in data["family_recommendations"].items():
            values = " | ".join(f"`{k}`" if k else "none eligible" for k in leaders.values())
            lines.append(f"| {name} | {values} |")
    lines += ["", "## Models in joint holdout order", "",
              "X combines Density and Hue. D and H apply them separately. T is Tone with Follow, B is "
              "Black Level, N is Toning, S is Saturation, C is Compression and E is Exposure. Order labels "
              "describe the parent before any listed removals. Hue jump is the largest absolute change "
              "in angular speed across an editable knot over all fits.", "",
              "| Model | Tone | Order | Hue | XYZ / display | Joint | Worst | Hue jump | Display CPU / GPU | Open CPU / GPU | Eligibility |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        code, h, views = row["code"], row["holdout"], row["views"]
        d = data["designs"][code]
        jump = row["max_slope_jump"]
        measure = "—" if jump is None else f"{jump:.3f}"
        work = " | ".join(f'{views["cpu_" + p]["cost"]:g} / {views["gpu_" + p]["cost"]:g}' for p in warp.PATHS)
        lines.append(f'| `{code}` | {row["implementation"]} | `{d["order"]}` | {d["hue"]} | '
                     f'{d["controls"]["xyz"]} / {row["sliders"]} | '
                     f'{_joint(row):+.2f}% | {h["worst_diagonal_grade_pct"]:+.2f}% | {measure} | {work} | {_status(row)} |')
    if data["next"]:
        lines += ["", "## Next round", "", "Diagnostic selections missed at least one requirement. "
                  "Only a subsequent eligible fit can qualify for a recommendation.", ""]
        lines.extend(f'- `{code}` ({data["reasons"][code]})' for code in data["next"])
    if data["refined"]:
        lines += ["", *_validation(data)]
    lines += ["", "## 256 holdout", "", *_quality(data, "holdout"), "", "## 256 training", "", *_quality(data, "fit")]
    if HISTORICAL in data["designs"]:
        historical = data["costs"][HISTORICAL]["inverse"]["stages"]["T"]
        lines += ["", "## Comparison with the earlier `split` model", "",
                  f"The historical iterative Tone inverse alone costs an estimated {historical['cpu']:,} CPU "
                  f"and {historical['gpu']:,} GPU units. This model has no effect on selection.", "",
                  "| Model | Chart | Joint | Worst matched |", "|---|---|---:|---:|"]
        for row in rows:
            for part in (("holdout", "validation") if data["refined"] else ("holdout",)):
                h = row["historical"][part]
                lines.append(f'| `{row["code"]}` | {part} | {h["joint_change_pct"]:+.2f}% | '
                             f'{h["worst_diagonal_grade_pct"]:+.2f}% |')
    lines += ["", *_tables(data), *_landmarks(data), "", *warp.paired._failure_table(data), "", *_work(data)]
    return "\n".join(lines) + "\n"
